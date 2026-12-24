"""Chunked Linear + Single-Pass Fused Triton Online-Softmax Cross-Entropy LEGO brick.

Avoids materializing the full ``[N, V]`` logits tensor (saving 16-25 GB VRAM at ``T=131K, V=32K``)
and eliminates separate FP32 logits allocation + extra HBM passes while matching ``F.cross_entropy``
numerics and keeping ``lm_head`` weights/API/tied-embedding semantics 100% unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import resolve_backend

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _ce_fwd_bwd_inplace_single_pass_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        inv_n_ptr,
        stride_m,
        V: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        y = tl.load(targets_ptr + row)
        row_ptr = logits_ptr + row.to(tl.int64) * stride_m
        offs = tl.arange(0, BLOCK_V)
        mask = offs < V

        if y == IGNORE_INDEX:
            tl.store(losses_ptr + row, 0.0)
            if COMPUTE_GRAD:
                z = tl.zeros((BLOCK_V,), dtype=tl.bfloat16 if OUT_BF16 else tl.float32)
                tl.store(row_ptr + offs, z, mask=mask)
            return

        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        ex = tl.exp(x - m)
        s = tl.sum(ex, axis=0)
        lse = m + tl.log(s)
        x_y = tl.load(row_ptr + y).to(tl.float32)
        inv_n = tl.load(inv_n_ptr)
        tl.store(losses_ptr + row, (lse - x_y) * inv_n)

        if COMPUTE_GRAD:
            p = ex / s
            g = tl.where(offs == y, p - 1.0, p) * inv_n
            tl.store(row_ptr + offs, g.to(tl.bfloat16) if OUT_BF16 else g, mask=mask)

    @triton.jit
    def _ce_fwd_bwd_inplace_loop_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        inv_n_ptr,
        stride_m,
        V: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        y = tl.load(targets_ptr + row)
        row_ptr = logits_ptr + row.to(tl.int64) * stride_m
        offs_base = tl.arange(0, BLOCK_V)

        if y == IGNORE_INDEX:
            tl.store(losses_ptr + row, 0.0)
            if COMPUTE_GRAD:
                z = tl.zeros((BLOCK_V,), dtype=tl.bfloat16 if OUT_BF16 else tl.float32)
                for v0 in range(0, V, BLOCK_V):
                    offs = v0 + offs_base
                    tl.store(row_ptr + offs, z, mask=offs < V)
            return

        m = -float("inf")
        l = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + offs_base
            x = tl.load(row_ptr + offs, mask=offs < V, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(x, axis=0))
            l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new

        lse = m + tl.log(l)
        x_y = tl.load(row_ptr + y).to(tl.float32)
        inv_n = tl.load(inv_n_ptr)
        tl.store(losses_ptr + row, (lse - x_y) * inv_n)

        if COMPUTE_GRAD:
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + offs_base
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.exp(x - lse)
                g = tl.where(offs == y, p - 1.0, p) * inv_n
                tl.store(row_ptr + offs, g.to(tl.bfloat16) if OUT_BF16 else g, mask=mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _default_chunk_size(n: int, v: int) -> int:
    # Target ~1 GB BF16 logits buffer per chunk (~512M elements), aligned to 256 for Tensor Core efficiency.
    target = max(256, ((512 * 1024 * 1024) // max(v, 1) // 256) * 256)
    return min(n, max(target, 256))


def _ce_inplace_triton(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    inv_n: torch.Tensor,
    ignore_index: int,
    compute_grad: bool,
) -> torch.Tensor:
    c, v = logits_c.shape
    losses = torch.empty((c,), dtype=torch.float32, device=logits_c.device)
    out_bf16 = logits_c.dtype == torch.bfloat16
    if v <= 8192:
        block_v = triton.next_power_of_2(v)
        _ce_fwd_bwd_inplace_single_pass_kernel[(c,)](
            logits_c, targets_c, losses, inv_n, logits_c.stride(0),
            V=v, IGNORE_INDEX=ignore_index, COMPUTE_GRAD=compute_grad, OUT_BF16=out_bf16,
            BLOCK_V=block_v, num_warps=8,
        )
    else:
        _ce_fwd_bwd_inplace_loop_kernel[(c,)](
            logits_c, targets_c, losses, inv_n, logits_c.stride(0),
            V=v, IGNORE_INDEX=ignore_index, COMPUTE_GRAD=compute_grad, OUT_BF16=out_bf16,
            BLOCK_V=4096, num_warps=8,
        )
    return losses.sum()


@torch.library.custom_op("minimind::fused_linear_ce_fwd", mutates_args=())
def _fused_linear_ce_fwd(
    h_2d: torch.Tensor,
    weight: torch.Tensor,
    targets_1d: torch.Tensor,
    ignore_index: int,
    chunk_size: int,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, h_dim = h_2d.shape
    v = weight.shape[0]
    dev = h_2d.device
    comp_dtype = torch.bfloat16 if h_2d.dtype == torch.bfloat16 else torch.float32

    h_c = h_2d.to(comp_dtype).contiguous()
    w_c = weight.to(comp_dtype).contiguous()
    t_i64 = targets_1d.to(torch.int64).contiguous()

    # Zero-sync valid token denominator (handles all-ignored edge case cleanly with 0.0).
    valid_cnt = (t_i64 != ignore_index).sum()
    inv_n = torch.where(
        valid_cnt > 0,
        1.0 / valid_cnt.clamp(min=1).to(torch.float32),
        torch.zeros((), dtype=torch.float32, device=dev),
    )

    c_step = min(chunk_size, n) if chunk_size > 0 else _default_chunk_size(n, v)
    loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
    dh = torch.empty((n, h_dim), dtype=comp_dtype, device=dev) if need_grad else h_c.new_empty((0, h_dim))
    dw = torch.empty((v, h_dim), dtype=comp_dtype, device=dev) if need_grad else weight.new_empty((0, h_dim), dtype=comp_dtype)

    # Reuse a single chunk logits buffer across iterations (zero allocator churn) and fuse dw accumulation into cuBLAS addmm.
    logits_buf = torch.empty((c_step, v), dtype=comp_dtype, device=dev)

    for s in range(0, n, c_step):
        e = min(s + c_step, n)
        m = e - s
        logits_c = logits_buf[:m]
        torch.mm(h_c[s:e], w_c.t(), out=logits_c)
        loss_acc = loss_acc + _ce_inplace_triton(logits_c, t_i64[s:e], inv_n, ignore_index, need_grad)
        if need_grad:
            torch.mm(logits_c, w_c, out=dh[s:e])
            if s == 0:
                torch.mm(logits_c.t(), h_c[s:e], out=dw)
            else:
                torch.addmm(dw, logits_c.t(), h_c[s:e], out=dw)

    return loss_acc, dh.to(h_2d.dtype), dw.to(weight.dtype)


@_fused_linear_ce_fwd.register_fake
def _(h_2d, weight, targets_1d, ignore_index, chunk_size, need_grad):
    loss = h_2d.new_empty((), dtype=torch.float32)
    dh = torch.empty_like(h_2d) if need_grad else h_2d.new_empty((0, h_2d.shape[1]))
    dw = torch.empty_like(weight) if need_grad else weight.new_empty((0, weight.shape[1]))
    return loss, dh, dw


def _setup_ctx(ctx, inputs, output):
    _h_2d, _weight, _targets_1d, _ignore_index, _chunk_size, need_grad = inputs
    _loss, dh, dw = output
    ctx.need_grad = need_grad
    ctx.save_for_backward(dh, dw)


def _backward(ctx, grad_loss, _gdh, _gdw):
    if not ctx.need_grad:
        return None, None, None, None, None, None
    dh, dw = ctx.saved_tensors
    return dh * grad_loss.to(dh.dtype), dw * grad_loss.to(dw.dtype), None, None, None, None


_fused_linear_ce_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def _torch_chunked_linear_ce(
    h_2d: torch.Tensor,
    weight: torch.Tensor,
    targets_1d: torch.Tensor,
    ignore_index: int,
    chunk_size: int,
) -> torch.Tensor:
    n = h_2d.shape[0]
    v = weight.shape[0]
    c_step = min(chunk_size, n) if chunk_size > 0 else _default_chunk_size(n, v)
    valid_cnt = (targets_1d != ignore_index).sum()
    denom = valid_cnt.clamp(min=1).to(torch.float32)
    loss_sum = h_2d.new_zeros((), dtype=torch.float32)
    for s in range(0, n, c_step):
        e = min(s + c_step, n)
        logits_c = F.linear(h_2d[s:e], weight)
        loss_sum = loss_sum + F.cross_entropy(logits_c, targets_1d[s:e], ignore_index=ignore_index, reduction="sum").to(torch.float32)
    return torch.where(valid_cnt > 0, loss_sum / denom, loss_sum.new_zeros(()))


def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 0,
    backend: str | None = None,
) -> torch.Tensor:
    """Compute ``cross_entropy(hidden_states @ weight.T, targets)`` without materializing full ``[N, V]`` logits."""
    mode = resolve_backend(backend, "ce")
    h_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    t_1d = targets.reshape(-1)
    if mode == "eager":
        return F.cross_entropy(F.linear(h_2d, weight), t_1d, ignore_index=ignore_index)
    comp_dtype = _compute_dtype(h_2d)
    if (
        mode in ("auto", "cudnn")
        and _HAS_TRITON
        and h_2d.is_cuda
        and comp_dtype in (torch.bfloat16, torch.float32)
        and h_2d.shape[0] > 0
    ):
        need_grad = torch.is_grad_enabled() and (h_2d.requires_grad or weight.requires_grad)
        loss, _, _ = _fused_linear_ce_fwd(h_2d.to(comp_dtype), weight, t_1d, ignore_index, chunk_size, need_grad)
        return loss
    return _torch_chunked_linear_ce(h_2d, weight, t_1d, ignore_index, chunk_size)
