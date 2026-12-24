"""MoE Grouped-GEMM + SwiGLU LEGO brick: ``cudnn`` / ``cudnn_mxfp8`` (CuTeDSL SM100+) / ``torch`` / ``eager``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._cudnn_loader import ensure_cudnn_loaded, is_cudnn_cutedsl_available
from .config import resolve_backend
from .moe_mxfp8 import _cudnn_mxfp8_moe_swiglu_fwd, can_use_cudnn_mxfp8

_ALIGN = 256
_MIN_CUDNN_ROUTED_ROWS = 256

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather_padded_kernel(
        src_ptr, idx_ptr, out_ptr, m_cap, H: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < m_cap
        toks = tl.load(idx_ptr + rows, mask=rmask, other=-1).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        hmask = offs < H
        valid = rmask & (toks >= 0)
        vals = tl.load(src_ptr + toks[:, None] * H + offs[None, :], mask=valid[:, None] & hmask[None, :], other=0.0)
        tl.store(out_ptr + rows[:, None].to(tl.int64) * H + offs[None, :], vals, mask=rmask[:, None] & hmask[None, :])

    @triton.jit
    def _reduce_k_kernel(
        src_ptr, inv_ptr, out_ptr, t_rows, H: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        pid = tl.program_id(0)
        toks = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        tmask = toks < t_rows
        offs = tl.arange(0, BLOCK_H)
        hmask = offs < H
        acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
        base = inv_ptr + toks.to(tl.int64) * K
        for j in tl.static_range(K):
            r = tl.load(base + j, mask=tmask, other=0).to(tl.int64)
            acc += tl.load(
                src_ptr + r[:, None] * H + offs[None, :], mask=tmask[:, None] & hmask[None, :], other=0.0
            ).to(tl.float32)
        tl.store(out_ptr + toks[:, None].to(tl.int64) * H + offs[None, :], acc.to(tl.bfloat16), mask=tmask[:, None] & hmask[None, :])

    @triton.jit
    def _build_routing_tables_kernel(
        order_ptr,
        sorted_exp_ptr,
        raw_starts_ptr,
        pad_starts_ptr,
        src_tok_ptr,
        inv_dst_ptr,
        m_real,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        mask = i < m_real
        ord_i = tl.load(order_ptr + i, mask=mask, other=0)
        exp_i = tl.load(sorted_exp_ptr + i, mask=mask, other=0).to(tl.int32)
        rs = tl.load(raw_starts_ptr + exp_i, mask=mask, other=0)
        ps = tl.load(pad_starts_ptr + exp_i, mask=mask, other=0)
        dst = i - rs + ps
        tl.store(src_tok_ptr + dst, (ord_i // K).to(tl.int32), mask=mask)
        tl.store(inv_dst_ptr + ord_i, dst.to(tl.int32), mask=mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _gather_padded(src: torch.Tensor, src_tok: torch.Tensor) -> torch.Tensor:
    """Coalesced multi-row gather ``out[r] = src[src_tok[r]]`` (zeros on ``src_tok[r] < 0``)."""
    m_cap = src_tok.shape[0]
    h = src.shape[1]
    out = torch.empty((m_cap, h), dtype=torch.bfloat16, device=src.device)
    if _HAS_TRITON and h <= 4096:
        block_m = 16 if h <= 1024 else (8 if h <= 2048 else 4)
        _gather_padded_kernel[(triton.cdiv(m_cap, block_m),)](
            src, src_tok, out, m_cap, H=h, BLOCK_M=block_m, BLOCK_H=triton.next_power_of_2(h), num_warps=8
        )
        return out
    valid = src_tok >= 0
    return torch.where(valid.unsqueeze(1), src[src_tok.clamp(min=0).to(torch.int64)], out.new_zeros(()))


def _reduce_k(pad_buf: torch.Tensor, inv_dst: torch.Tensor) -> torch.Tensor:
    """Zero-atomic, deterministic tiled k-way sum ``out[t] = sum_j pad_buf[inv_dst[t, j]]``."""
    t, k = inv_dst.shape
    h = pad_buf.shape[1]
    if _HAS_TRITON and h <= 4096:
        out = torch.empty((t, h), dtype=torch.bfloat16, device=pad_buf.device)
        block_m = 4 if h <= 1024 else (2 if h <= 2048 else 1)
        _reduce_k_kernel[(triton.cdiv(t, block_m),)](
            pad_buf, inv_dst, out, t, H=h, K=k, BLOCK_M=block_m, BLOCK_H=triton.next_power_of_2(h), num_warps=4
        )
        return out
    return pad_buf[inv_dst.to(torch.int64)].float().sum(dim=1).to(torch.bfloat16)


@torch.library.custom_op("minimind::moe_build_tables", mutates_args=())
def _moe_build_tables(
    order: torch.Tensor,
    sorted_experts: torch.Tensor,
    orig_starts: torch.Tensor,
    pad_starts: torch.Tensor,
    m_cap: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = order.shape[0]
    src_tok = torch.full((m_cap,), -1, dtype=torch.int32, device=order.device)
    inv_dst = torch.empty((m,), dtype=torch.int32, device=order.device)
    if _HAS_TRITON:
        _build_routing_tables_kernel[(triton.cdiv(m, 1024),)](
            order, sorted_experts, orig_starts, pad_starts, src_tok, inv_dst, m, K=k, BLOCK=1024, num_warps=8
        )
    else:
        exp_i64 = sorted_experts.to(torch.int64)
        dst_row = pad_starts[exp_i64] + torch.arange(m, dtype=torch.int32, device=order.device) - orig_starts[exp_i64]
        src_tok.scatter_(0, dst_row.to(torch.int64), (order // k).to(torch.int32))
        inv_dst.scatter_(0, order, dst_row)
    return src_tok, inv_dst


@_moe_build_tables.register_fake
def _(order, sorted_experts, orig_starts, pad_starts, m_cap, k):
    return (
        order.new_empty((m_cap,), dtype=torch.int32),
        order.new_empty((order.shape[0],), dtype=torch.int32),
    )


@dataclass
class _MoECudnnPlans:
    fc1: object
    fc2: object
    dglu: object
    dgrad1: object
    wgrad2: object
    wgrad1: object
    alpha: torch.Tensor
    beta: torch.Tensor
    ws_dglu: torch.Tensor


_PLAN_CACHE: dict[tuple[int, int, int, int], _MoECudnnPlans] = {}
_ONES_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _is_silu(act_fn: Callable) -> bool:
    return act_fn is F.silu or isinstance(act_fn, nn.SiLU) or type(act_fn).__name__ == "SiLUActivation"


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _can_use_cudnn(
    x_flat: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable,
    routed_rows: int,
) -> bool:
    if not (
        x_flat.is_cuda
        and _compute_dtype(x_flat) == torch.bfloat16
        and _is_silu(act_fn)
        and routed_rows >= _MIN_CUDNN_ROUTED_ROWS
        and is_cudnn_cutedsl_available()
    ):
        return False
    e, two_i, h = gate_up_proj.shape
    if two_i % 2 != 0:
        return False
    inter = two_i // 2
    return down_proj.shape == (e, h, inter) and inter % 128 == 0 and h % 16 == 0 and e >= 1


def _get_ones_prob(device: torch.device, m_cap: int) -> torch.Tensor:
    key = (device.index, m_cap)
    buf = _ONES_CACHE.get(key)
    if buf is None:
        buf = torch.ones((m_cap,), dtype=torch.float32, device=device)
        _ONES_CACHE[key] = buf
    return buf


def _get_moe_plans(device: torch.device, e: int, h: int, inter: int) -> _MoECudnnPlans:
    key = (device.index, e, h, inter)
    plans = _PLAN_CACHE.get(key)
    if plans is not None:
        return plans

    ensure_cudnn_loaded()
    from cudnn.gemm.cutedsl.grouped.dglu._bf16_api import GroupedGemmDgluBf16API
    from cudnn.gemm.cutedsl.grouped.glu._bf16_api import GroupedGemmGluBf16API
    from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import GroupedGemmBf16API
    from cudnn.gemm.cutedsl.grouped.wgrad._bf16_api import GroupedGemmWgradBf16API

    with torch.cuda.device(device):
        # Compile once on a tiny representative 256-aligned sample; runtime M is dynamic across steps.
        m_sample = e * _ALIGN
        s_offs = torch.arange(_ALIGN, m_sample + 1, _ALIGN, dtype=torch.int32, device=device)
        alpha = torch.ones((e,), dtype=torch.float32, device=device)
        beta = torch.ones((e,), dtype=torch.float32, device=device)
        s_prob = torch.ones((m_sample,), dtype=torch.float32, device=device)
        s_dprob = torch.zeros((m_sample,), dtype=torch.float32, device=device)
        s_a = torch.empty((m_sample, h), dtype=torch.bfloat16, device=device)
        s_c = torch.empty((m_sample, 2 * inter), dtype=torch.bfloat16, device=device)
        s_dc = torch.empty((m_sample, 2 * inter), dtype=torch.bfloat16, device=device)
        s_d = torch.empty((m_sample, inter), dtype=torch.bfloat16, device=device)
        s_y = torch.empty((m_sample, h), dtype=torch.bfloat16, device=device)
        s_w1 = torch.empty((e, 2 * inter, h), dtype=torch.bfloat16, device=device)
        s_w2 = torch.empty((e, h, inter), dtype=torch.bfloat16, device=device)
        s_dw1 = torch.empty((e, 2 * inter, h), dtype=torch.bfloat16, device=device)
        s_dw2 = torch.empty((e, h, inter), dtype=torch.bfloat16, device=device)

        fc1 = GroupedGemmGluBf16API(
            s_a, s_c, s_d, s_offs, alpha, sample_b=s_w1, sample_prob=s_prob,
            generate_c=True, act_func="swiglu", b_major="k", glu_layout="gate_then_up",
        )
        fc1.check_support()
        fc1.compile()

        fc2 = GroupedGemmBf16API(
            s_d, s_y, s_y, s_offs, alpha, sample_b=s_w2, sample_prob=s_prob,
            generate_c=False, b_major="k",
        )
        fc2.check_support()
        fc2.compile()

        dglu = GroupedGemmDgluBf16API(
            s_y, s_c, s_dc, s_offs, alpha, beta, s_prob, s_dprob, sample_b=s_w2,
            act_func="dswiglu", b_major="n", glu_layout="gate_then_up",
        )
        dglu.check_support()
        dglu.compile()
        ws_dglu = torch.empty(max(dglu.scratch_workspace_bytes(), 1), dtype=torch.uint8, device=device)

        dgrad1 = GroupedGemmBf16API(
            s_c, s_a, s_a, s_offs, alpha, sample_b=s_w1, sample_prob=s_prob,
            generate_c=False, b_major="n",
        )
        dgrad1.check_support()
        dgrad1.compile()

        wgrad2 = GroupedGemmWgradBf16API(s_y.t(), s_d, None, None, s_offs, sample_wgrad=s_dw2)
        wgrad2.check_support()
        wgrad2.compile()

        wgrad1 = GroupedGemmWgradBf16API(s_c.t(), s_a, None, None, s_offs, sample_wgrad=s_dw1)
        wgrad1.check_support()
        wgrad1.compile()

        plans = _MoECudnnPlans(
            fc1=fc1, fc2=fc2, dglu=dglu, dgrad1=dgrad1, wgrad2=wgrad2, wgrad1=wgrad1,
            alpha=alpha, beta=beta, ws_dglu=ws_dglu,
        )
    _PLAN_CACHE[key] = plans
    return plans


def _cu_stream(device: torch.device):
    from cuda.bindings import driver as cuda

    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


@torch.library.custom_op("minimind::cudnn_moe_swiglu_fwd", mutates_args=())
def _cudnn_moe_swiglu_fwd(
    x_bf16: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    src_tok: torch.Tensor,
    inv_dst: torch.Tensor,
    padded_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e, two_i, h = w1.shape
    inter = two_i // 2
    m_cap = src_tok.shape[0]
    plans = _get_moe_plans(x_bf16.device, e, h, inter)
    stream = _cu_stream(x_bf16.device)

    x_c = x_bf16.contiguous()
    w1_bf16 = w1.to(torch.bfloat16).contiguous()
    w2_bf16 = w2.to(torch.bfloat16).contiguous()
    offs_i32 = padded_offsets.to(torch.int32).contiguous()

    # Zero-atomic coalesced gather directly into 256-aligned layout (no temp sorted_x or zeros(m_cap, H)).
    a_pad = _gather_padded(x_c, src_tok)
    prob_pad = torch.zeros((m_cap,), dtype=torch.float32, device=x_bf16.device)
    prob_pad.scatter_(0, inv_dst.reshape(-1).to(torch.int64), topk_weight.reshape(-1).to(torch.float32))

    c_buf = torch.empty((m_cap, two_i), dtype=torch.bfloat16, device=x_bf16.device)
    d_buf = torch.empty((m_cap, inter), dtype=torch.bfloat16, device=x_bf16.device)
    y_pad = torch.empty((m_cap, h), dtype=torch.bfloat16, device=x_bf16.device)
    ones_p = _get_ones_prob(x_bf16.device, m_cap)

    plans.fc1.execute(a_pad, c_buf, d_buf, offs_i32, plans.alpha, b_tensor=w1_bf16, prob_tensor=prob_pad, current_stream=stream)
    plans.fc2.execute(d_buf, y_pad, y_pad, offs_i32, plans.alpha, b_tensor=w2_bf16, prob_tensor=ones_p, current_stream=stream)
    y = _reduce_k(y_pad, inv_dst)
    return y, a_pad, c_buf, d_buf, prob_pad


@_cudnn_moe_swiglu_fwd.register_fake
def _(x_bf16, w1, w2, topk_weight, src_tok, inv_dst, padded_offsets):
    m_cap = src_tok.shape[0]
    h = x_bf16.shape[1]
    two_i = w1.shape[1]
    return (
        torch.empty_like(x_bf16),
        x_bf16.new_empty((m_cap, h), dtype=torch.bfloat16),
        x_bf16.new_empty((m_cap, two_i), dtype=torch.bfloat16),
        x_bf16.new_empty((m_cap, two_i // 2), dtype=torch.bfloat16),
        x_bf16.new_empty((m_cap,), dtype=torch.float32),
    )


@torch.library.custom_op("minimind::cudnn_moe_swiglu_bwd", mutates_args=())
def _cudnn_moe_swiglu_bwd(
    dy: torch.Tensor,
    a_pad: torch.Tensor,
    c_buf: torch.Tensor,
    d_buf: torch.Tensor,
    prob_pad: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    src_tok: torch.Tensor,
    inv_dst: torch.Tensor,
    padded_offsets: torch.Tensor,
    topk_w_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e, two_i, h = w1.shape
    inter = two_i // 2
    m_cap = src_tok.shape[0]
    plans = _get_moe_plans(dy.device, e, h, inter)
    stream = _cu_stream(dy.device)

    dy_pad = _gather_padded(dy.to(torch.bfloat16).contiguous(), src_tok)
    w1_bf16 = w1.to(torch.bfloat16).contiguous()
    w2_bf16 = w2.to(torch.bfloat16).contiguous()
    offs_i32 = padded_offsets.to(torch.int32).contiguous()
    ones_p = _get_ones_prob(dy.device, m_cap)

    dc_buf = torch.empty((m_cap, two_i), dtype=torch.bfloat16, device=dy.device)
    dprob_pad = torch.zeros((m_cap,), dtype=torch.float32, device=dy.device)
    da_pad = torch.empty((m_cap, h), dtype=torch.bfloat16, device=dy.device)
    dw2 = torch.empty((e, h, inter), dtype=torch.bfloat16, device=dy.device)
    dw1 = torch.empty((e, two_i, h), dtype=torch.bfloat16, device=dy.device)

    plans.dglu.execute(
        dy_pad, c_buf, dc_buf, offs_i32, plans.alpha, plans.beta, prob_pad, dprob_pad,
        b_tensor=w2_bf16, workspace=plans.ws_dglu, current_stream=stream,
    )
    plans.dgrad1.execute(dc_buf, da_pad, da_pad, offs_i32, plans.alpha, b_tensor=w1_bf16, prob_tensor=ones_p, current_stream=stream)
    plans.wgrad2.execute(dy_pad.t(), d_buf, None, None, offs_i32, wgrad_tensor=dw2, current_stream=stream)
    plans.wgrad1.execute(dc_buf.t(), a_pad, None, None, offs_i32, wgrad_tensor=dw1, current_stream=stream)

    dx = _reduce_k(da_pad, inv_dst)
    dtopk_w = dprob_pad[inv_dst.to(torch.int64)].to(topk_w_dtype)
    return dx.to(dy.dtype), dw1.to(w1.dtype), dw2.to(w2.dtype), dtopk_w


@_cudnn_moe_swiglu_bwd.register_fake
def _(dy, a_pad, c_buf, d_buf, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets, topk_w_dtype):
    return (
        torch.empty_like(dy),
        torch.empty_like(w1),
        torch.empty_like(w2),
        dy.new_empty(inv_dst.shape, dtype=topk_w_dtype),
    )


def _setup_ctx(ctx, inputs, output):
    _x_bf16, w1, w2, topk_weight, src_tok, inv_dst, padded_offsets = inputs
    _y, a_pad, c_buf, d_buf, prob_pad = output
    ctx.save_for_backward(a_pad, c_buf, d_buf, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets)
    ctx.topk_w_dtype = topk_weight.dtype


def _backward(ctx, grad_y, _ga, _gc, _gd, _gp):
    a_pad, c_buf, d_buf, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets = ctx.saved_tensors
    dx, dw1, dw2, dtopk_w = _cudnn_moe_swiglu_bwd(
        grad_y, a_pad, c_buf, d_buf, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets, ctx.topk_w_dtype
    )
    return dx, dw1, dw2, dtopk_w, None, None, None


_cudnn_moe_swiglu_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def _expert_counts_scatter(flat_expert: torch.Tensor, num_experts: int) -> torch.Tensor:
    counts = torch.zeros(num_experts, dtype=torch.int32, device=flat_expert.device)
    counts.scatter_add_(0, flat_expert, torch.ones_like(flat_expert, dtype=torch.int32))
    return counts


def _eager_moe_dispatch(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = topk_idx.shape[1]
    flat_expert = topk_idx.reshape(-1)
    order = torch.argsort(flat_expert)
    token_idx = order // k
    counts = torch.bincount(flat_expert, minlength=num_experts).to(torch.int32)
    offs = counts.cumsum(0, dtype=torch.int32)
    sorted_x = x_flat[token_idx]
    gate_up = F.grouped_mm(sorted_x, gate_up_proj.transpose(1, 2).to(sorted_x.dtype), offs=offs)
    gate, up = gate_up.chunk(2, dim=-1)
    hidden = act_fn(gate) * up
    expert_out = F.grouped_mm(hidden, down_proj.transpose(1, 2).to(hidden.dtype), offs=offs)
    y = torch.zeros_like(x_flat)
    y.index_add_(0, token_idx, (expert_out * topk_weight.reshape(-1, 1)[order].to(expert_out.dtype)).to(y.dtype))
    return y, counts


def _torch_moe_dispatch(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Explicit autocast guard: F.grouped_mm is not registered in PyTorch CUDA autocast.
    x_in = x_flat.to(_compute_dtype(x_flat))
    k = topk_idx.shape[1]
    flat_expert = topk_idx.reshape(-1)
    order = torch.argsort(flat_expert)
    token_idx = order // k
    counts = _expert_counts_scatter(flat_expert, num_experts)
    offs = counts.cumsum(0, dtype=torch.int32)
    sorted_x = x_in[token_idx]
    gate_up = F.grouped_mm(sorted_x, gate_up_proj.transpose(1, 2).to(sorted_x.dtype), offs=offs)
    gate, up = gate_up.chunk(2, dim=-1)
    hidden = act_fn(gate) * up
    expert_out = F.grouped_mm(hidden, down_proj.transpose(1, 2).to(hidden.dtype), offs=offs)
    y = torch.zeros_like(x_in)
    y.index_add_(0, token_idx, (expert_out * topk_weight.reshape(-1, 1)[order].to(expert_out.dtype)).to(y.dtype))
    return y.to(x_flat.dtype), counts


def _build_padded_routing(
    topk_idx: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, k = topk_idx.shape
    m = t * k
    # Static worst-case capacity aligned to 256 so zero GPU->CPU sync is ever needed.
    m_cap = ((m + num_experts * (_ALIGN - 1) + (_ALIGN - 1)) // _ALIGN) * _ALIGN

    flat_expert = topk_idx.reshape(-1)
    # Narrow radix-sort key cuts CUB argsort passes (~2.4x faster for E <= 256).
    sort_key = flat_expert.to(torch.uint8) if num_experts <= 256 else flat_expert.to(torch.int32)
    order = torch.argsort(sort_key)
    counts = _expert_counts_scatter(flat_expert, num_experts)

    orig_offsets = counts.cumsum(0, dtype=torch.int32)
    orig_starts = orig_offsets - counts
    padded_counts = ((counts + (_ALIGN - 1)) // _ALIGN) * _ALIGN
    padded_offsets = padded_counts.cumsum(0, dtype=torch.int32)
    pad_starts = padded_offsets - padded_counts

    sorted_experts = sort_key[order]
    src_tok, inv_dst_flat = _moe_build_tables(order, sorted_experts, orig_starts, pad_starts, m_cap, k)
    return src_tok, inv_dst_flat.view(t, k), padded_offsets, counts


def _cudnn_moe_dispatch(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_tok, inv_dst, padded_offsets, counts = _build_padded_routing(topk_idx, num_experts)
    y, _, _, _, _ = _cudnn_moe_swiglu_fwd(
        x_flat.to(torch.bfloat16), gate_up_proj, down_proj, topk_weight, src_tok, inv_dst, padded_offsets
    )
    return y.to(x_flat.dtype), counts


def _cudnn_mxfp8_moe_dispatch(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_tok, inv_dst, padded_offsets, counts = _build_padded_routing(topk_idx, num_experts)
    y = _cudnn_mxfp8_moe_swiglu_fwd(
        x_flat.to(torch.bfloat16), gate_up_proj, down_proj, topk_weight, src_tok, inv_dst, padded_offsets
    )[0]
    return y.to(x_flat.dtype), counts


def moe_dispatch_mlp(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable,
    num_experts: int,
    *,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch tokens through expert SwiGLU MLP with swappable backend (``auto`` / ``cudnn`` / ``cudnn_mxfp8`` / ``torch`` / ``eager``)."""
    mode = resolve_backend(backend, "moe")
    if mode == "eager":
        return _eager_moe_dispatch(x_flat, topk_idx, topk_weight, gate_up_proj, down_proj, act_fn, num_experts)
    if mode == "cudnn_mxfp8":
        if can_use_cudnn_mxfp8(x_flat, gate_up_proj, down_proj, act_fn, topk_idx.numel(), _compute_dtype(x_flat), _is_silu):
            return _cudnn_mxfp8_moe_dispatch(x_flat, topk_idx, topk_weight, gate_up_proj, down_proj, num_experts)
        return _torch_moe_dispatch(x_flat, topk_idx, topk_weight, gate_up_proj, down_proj, act_fn, num_experts)
    if mode in ("auto", "cudnn") and _can_use_cudnn(x_flat, gate_up_proj, down_proj, act_fn, topk_idx.numel()):
        return _cudnn_moe_dispatch(x_flat, topk_idx, topk_weight, gate_up_proj, down_proj, num_experts)
    return _torch_moe_dispatch(x_flat, topk_idx, topk_weight, gate_up_proj, down_proj, act_fn, num_experts)
