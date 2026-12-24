"""Fused QK-RMSNorm + RoPE LEGO brick: ``cudnn`` (CuTeDSL SM100+) / ``torch`` / ``eager``."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._cudnn_loader import ensure_cudnn_loaded, is_cudnn_cutedsl_available
from .config import resolve_backend
from .linear_mxfp8 import linear_op

_MIN_CUDNN_TOKENS = 64
_SUPPORTED_HEAD_DIMS = frozenset((16, 32, 64, 128, 256))
_FWD_CACHE: dict[tuple, object] = {}
_BWD_CACHE: dict[tuple, object] = {}
_V_SCRATCH_CACHE: dict[tuple, torch.Tensor] = {}
# Single-entry per-device cache: reuses the expanded [B*S, D] BF16 RoPE table across all layers
# sharing the exact same (cos, sin) objects within a forward pass (zero false hits by identity).
_ROPE_EXP_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, int, int, int, torch.dtype, torch.Tensor, torch.Tensor]] = {}


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1) if cos.ndim == 2 else cos.unsqueeze(2)
    sin_u = sin.unsqueeze(1) if sin.ndim == 2 else sin.unsqueeze(2)
    q_out = (q * cos_u + _rotate_half(q) * sin_u).to(q.dtype)
    k_out = (k * cos_u + _rotate_half(k) * sin_u).to(k.dtype)
    return q_out, k_out


def _can_use_cudnn(q: torch.Tensor, k: torch.Tensor) -> bool:
    if not (
        q.is_cuda
        and k.is_cuda
        and q.ndim == 4
        and k.ndim == 4
        and q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and is_cudnn_cutedsl_available()
    ):
        return False
    b, s, _hq, d = q.shape
    return (
        k.shape[0] == b
        and k.shape[1] == s
        and k.shape[3] == d
        and d in _SUPPORTED_HEAD_DIMS
        and (b * s) >= _MIN_CUDNN_TOKENS
    )


def _get_fwd_recipe(
    device_idx: int, dtype: torch.dtype, h_q: int, h_kv: int, d: int, eps: float, dynamic_stride: bool = False
):
    key = (device_idx, dtype, h_q, h_kv, d, eps, dynamic_stride)
    rec = _FWD_CACHE.get(key)
    if rec is None:
        ensure_cudnn_loaded()
        from cudnn.gated_attention_block.kernels.qk_norm_rope import compile_qk_norm_rope

        with torch.cuda.device(device_idx):
            rec = compile_qk_norm_rope(
                dtype=dtype,
                h_q=h_q,
                h_kv=h_kv,
                d=d,
                rope_dim=d,
                eps=eps,
                want_rstd=True,
                dynamic_token_stride=dynamic_stride,
                rows_per_group=1,
            )
        _FWD_CACHE[key] = rec
    return rec


def _get_bwd_recipe(device_idx: int, dtype: torch.dtype, h_q: int, h_kv: int, d: int, eps: float):
    key = (device_idx, dtype, h_q, h_kv, d, eps)
    rec = _BWD_CACHE.get(key)
    if rec is None:
        ensure_cudnn_loaded()
        from cudnn.gated_attention_block.kernels.qk_norm_rope_bwd import compile_qk_norm_rope_bwd

        with torch.cuda.device(device_idx):
            rec = compile_qk_norm_rope_bwd(
                dtype=dtype,
                h_q=h_q,
                h_kv=h_kv,
                d=d,
                rope_dim=d,
                eps=eps,
                apply_norm=True,
                want_dw=True,
                has_seq_lens=False,
            )
        _BWD_CACHE[key] = rec
    return rec


def _get_v_scratch(device: torch.device, t: int, h_kv: int, d: int, dtype: torch.dtype) -> torch.Tensor:
    # qk_norm_rope_bwd expects a V-class copy pair (dv -> out_v); aliasing one cached scratch
    # avoids per-call allocation and is race-free (each thread copies its own element).
    key = (device.index, t, h_kv, d, dtype)
    buf = _V_SCRATCH_CACHE.get(key)
    if buf is None:
        buf = torch.empty((t, h_kv, d), dtype=dtype, device=device)
        _V_SCRATCH_CACHE[key] = buf
    return buf


def _expand_rope_table_pair(
    cos: torch.Tensor, sin: torch.Tensor, b: int, s: int, d: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = cos.device.index
    hit = _ROPE_EXP_CACHE.get(dev_idx)
    if (
        hit is not None
        and hit[0] is cos
        and hit[1] is sin
        and hit[2] == cos._version
        and hit[3] == sin._version
        and hit[4] == b
        and hit[5] == dtype
    ):
        return hit[6], hit[7]

    def _exp(tab: torch.Tensor) -> torch.Tensor:
        if tab.ndim == 2 and tab.shape[0] == b * s and tab.shape[1] == d:
            return tab.to(dtype).contiguous()
        if tab.ndim == 2 and tab.shape[0] == s and tab.shape[1] == d:
            return tab.to(dtype).unsqueeze(0).expand(b, s, d).reshape(b * s, d).contiguous()
        return tab.to(dtype).reshape(b * s, d).contiguous()

    cos_t, sin_t = _exp(cos), _exp(sin)
    _ROPE_EXP_CACHE[dev_idx] = (cos, sin, cos._version, sin._version, b, dtype, cos_t, sin_t)
    return cos_t, sin_t


@torch.library.custom_op("minimind::cudnn_qk_norm_rope_fwd", mutates_args=())
def _cudnn_qk_norm_rope_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.gated_attention_block.kernels.qk_norm_rope import run_qk_norm_rope

    b, s, h_q, d = q.shape
    h_kv = k.shape[2]
    t = b * s
    cos_t, sin_t = _expand_rope_table_pair(cos, sin, b, s, d, q.dtype)
    q3 = q.reshape(t, h_q, d).contiguous()
    k3 = k.reshape(t, h_kv, d).contiguous()
    wq = q_weight.to(q.dtype).contiguous()
    wk = k_weight.to(k.dtype).contiguous()
    q_out = torch.empty_like(q3)
    k_out = torch.empty_like(k3)
    rstd_q = torch.empty((t, h_q), dtype=torch.float32, device=q.device)
    rstd_k = torch.empty((t, h_kv), dtype=torch.float32, device=k.device)

    rec = _get_fwd_recipe(q.device.index, q.dtype, h_q, h_kv, d, eps)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    run_qk_norm_rope(rec, q3, k3, q_out, k_out, wq, wk, cos_t, sin_t, rstd_q, rstd_k, stream=stream)
    return q_out.view(b, s, h_q, d), k_out.view(b, s, h_kv, d), rstd_q, rstd_k


@_cudnn_qk_norm_rope_fwd.register_fake
def _(q, k, q_weight, k_weight, cos, sin, eps):
    b, s, h_q, _d = q.shape
    h_kv = k.shape[2]
    t = b * s
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        q.new_empty((t, h_q), dtype=torch.float32),
        k.new_empty((t, h_kv), dtype=torch.float32),
    )


@torch.library.custom_op("minimind::cudnn_qk_norm_rope_bwd", mutates_args=())
def _cudnn_qk_norm_rope_bwd(
    dq: torch.Tensor,
    dk: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.gated_attention_block.kernels.qk_norm_rope_bwd import (
        n_ctas_for,
        run_dw_norm_reduce,
        run_qk_norm_rope_bwd,
    )

    b, s, h_q, d = q.shape
    h_kv = k.shape[2]
    t = b * s
    cos_t, sin_t = _expand_rope_table_pair(cos, sin, b, s, d, q.dtype)
    dq3 = dq.reshape(t, h_q, d).contiguous()
    dk3 = dk.reshape(t, h_kv, d).contiguous()
    q3 = q.reshape(t, h_q, d).contiguous()
    k3 = k.reshape(t, h_kv, d).contiguous()
    wq = q_weight.to(q.dtype).contiguous()
    wk = k_weight.to(k.dtype).contiguous()

    rec = _get_bwd_recipe(q.device.index, q.dtype, h_q, h_kv, d, eps)
    ncq, nck, _ = n_ctas_for(rec, t)
    out_q = torch.empty_like(dq3)
    out_k = torch.empty_like(dk3)
    v_scratch = _get_v_scratch(q.device, t, h_kv, d, q.dtype)
    dwp_q = torch.empty((ncq, d), dtype=torch.float32, device=q.device)
    dwp_k = torch.empty((nck, d), dtype=torch.float32, device=k.device)
    dw_q = torch.empty((d,), dtype=torch.float32, device=q.device)
    dw_k = torch.empty((d,), dtype=torch.float32, device=k.device)

    stream = torch.cuda.current_stream(q.device).cuda_stream
    run_qk_norm_rope_bwd(
        rec,
        dq3,
        dk3,
        v_scratch,
        q3,
        k3,
        rstd_q,
        rstd_k,
        wq,
        wk,
        cos_t,
        sin_t,
        out_q,
        out_k,
        v_scratch,
        dwp_q,
        dwp_k,
        stream=stream,
    )
    run_dw_norm_reduce(rec, dwp_q, dwp_k, dw_q, dw_k, stream=stream, t=t)
    return out_q.view(b, s, h_q, d), out_k.view(b, s, h_kv, d), dw_q.to(q_weight.dtype), dw_k.to(k_weight.dtype)


@_cudnn_qk_norm_rope_bwd.register_fake
def _(dq, dk, q, k, rstd_q, rstd_k, q_weight, k_weight, cos_t, sin_t, eps):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(q_weight), torch.empty_like(k_weight)


def _setup_ctx(ctx, inputs, output):
    q, k, q_weight, k_weight, cos_t, sin_t, eps = inputs
    _q_out, _k_out, rstd_q, rstd_k = output
    ctx.save_for_backward(q, k, rstd_q, rstd_k, q_weight, k_weight, cos_t, sin_t)
    ctx.eps = eps


def _backward(ctx, grad_q, grad_k, _grad_rq, _grad_rk):
    q, k, rstd_q, rstd_k, q_weight, k_weight, cos_t, sin_t = ctx.saved_tensors
    dq, dk, dwq, dwk = _cudnn_qk_norm_rope_bwd(
        grad_q, grad_k, q, k, rstd_q, rstd_k, q_weight, k_weight, cos_t, sin_t, ctx.eps
    )
    return dq, dk, dwq, dwk, None, None, None


_cudnn_qk_norm_rope_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def _eager_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps):
    qf, kf = q.float(), k.float()
    qn = (q_weight * (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps))).type_as(q)
    kn = (k_weight * (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps))).type_as(k)
    return _apply_rope(qn, kn, cos, sin)


def _torch_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps):
    d = q.shape[-1]
    qn = F.rms_norm(q, (d,), q_weight.to(q.dtype), eps)
    kn = F.rms_norm(k, (d,), k_weight.to(k.dtype), eps)
    return _apply_rope(qn, kn, cos.to(q.dtype), sin.to(q.dtype))


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RoPE with swappable backend (``auto`` / ``cudnn`` / ``torch`` / ``eager``)."""
    mode = resolve_backend(backend, "qk_rope")
    if mode == "eager":
        return _eager_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps)
    if mode in ("auto", "cudnn") and _can_use_cudnn(q, k):
        q_out, k_out, _, _ = _cudnn_qk_norm_rope_fwd(q, k, q_weight, k_weight, cos, sin, eps)
        return q_out, k_out
    return _torch_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps)


@torch.library.custom_op("minimind::cudnn_qkv_norm_rope_fwd", mutates_args=())
def _cudnn_qkv_norm_rope_fwd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    h_q: int,
    h_kv: int,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.gated_attention_block.kernels.qk_norm_rope import run_qk_norm_rope

    b, s, tot_dim = qkv.shape
    t = b * s
    q_dim, kv_dim = h_q * d, h_kv * d
    cos_t, sin_t = _expand_rope_table_pair(cos, sin, b, s, d, qkv.dtype)
    qkv2 = qkv.reshape(t, tot_dim).contiguous()
    # Dynamic-stride kernel reads Q/K directly out of packed QKV with zero intermediate copy.
    q_in = qkv2[:, :q_dim].view(t, h_q, d)
    k_in = qkv2[:, q_dim : q_dim + kv_dim].view(t, h_kv, d)
    v_out = qkv2[:, q_dim + kv_dim :].contiguous().view(b, s, h_kv, d)
    wq = q_weight.to(qkv.dtype).contiguous()
    wk = k_weight.to(qkv.dtype).contiguous()
    q_out = torch.empty((t, h_q, d), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((t, h_kv, d), dtype=qkv.dtype, device=qkv.device)
    rstd_q = torch.empty((t, h_q), dtype=torch.float32, device=qkv.device)
    rstd_k = torch.empty((t, h_kv), dtype=torch.float32, device=qkv.device)

    rec = _get_fwd_recipe(qkv.device.index, qkv.dtype, h_q, h_kv, d, eps, dynamic_stride=True)
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    run_qk_norm_rope(rec, q_in, k_in, q_out, k_out, wq, wk, cos_t, sin_t, rstd_q, rstd_k, stream=stream)
    return q_out.view(b, s, h_q, d), k_out.view(b, s, h_kv, d), v_out, rstd_q, rstd_k


@_cudnn_qkv_norm_rope_fwd.register_fake
def _(qkv, q_weight, k_weight, cos, sin, eps, h_q, h_kv, d):
    b, s, _ = qkv.shape
    t = b * s
    return (
        qkv.new_empty((b, s, h_q, d)),
        qkv.new_empty((b, s, h_kv, d)),
        qkv.new_empty((b, s, h_kv, d)),
        qkv.new_empty((t, h_q), dtype=torch.float32),
        qkv.new_empty((t, h_kv), dtype=torch.float32),
    )


@torch.library.custom_op("minimind::cudnn_qkv_norm_rope_bwd", mutates_args=())
def _cudnn_qkv_norm_rope_bwd(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    h_q: int,
    h_kv: int,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.gated_attention_block.kernels.qk_norm_rope_bwd import (
        n_ctas_for,
        run_dw_norm_reduce,
        run_qk_norm_rope_bwd,
    )

    b, s, tot_dim = qkv.shape
    t = b * s
    q_dim, kv_dim = h_q * d, h_kv * d
    cos_t, sin_t = _expand_rope_table_pair(cos, sin, b, s, d, qkv.dtype)
    qkv2 = qkv.reshape(t, tot_dim).contiguous()
    q_in = qkv2[:, :q_dim].view(t, h_q, d)
    k_in = qkv2[:, q_dim : q_dim + kv_dim].view(t, h_kv, d)
    dq3 = dq.reshape(t, h_q, d).contiguous()
    dk3 = dk.reshape(t, h_kv, d).contiguous()
    dv3 = dv.reshape(t, h_kv, d).contiguous()
    wq = q_weight.to(qkv.dtype).contiguous()
    wk = k_weight.to(qkv.dtype).contiguous()

    rec = _get_bwd_recipe(qkv.device.index, qkv.dtype, h_q, h_kv, d, eps)
    ncq, nck, _ = n_ctas_for(rec, t)
    # Single fused kernel writes dQ, dK, and dV directly into contiguous dQKV for 1 fused backward GEMM.
    dqkv = torch.empty((t, tot_dim), dtype=qkv.dtype, device=qkv.device)
    dwp_q = torch.empty((ncq, d), dtype=torch.float32, device=qkv.device)
    dwp_k = torch.empty((nck, d), dtype=torch.float32, device=qkv.device)
    dw_q = torch.empty((d,), dtype=torch.float32, device=qkv.device)
    dw_k = torch.empty((d,), dtype=torch.float32, device=qkv.device)

    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    run_qk_norm_rope_bwd(
        rec,
        dq3,
        dk3,
        dv3,
        q_in,
        k_in,
        rstd_q,
        rstd_k,
        wq,
        wk,
        cos_t,
        sin_t,
        dqkv[:, :q_dim].view(t, h_q, d),
        dqkv[:, q_dim : q_dim + kv_dim].view(t, h_kv, d),
        dqkv[:, q_dim + kv_dim :].view(t, h_kv, d),
        dwp_q,
        dwp_k,
        stream=stream,
    )
    run_dw_norm_reduce(rec, dwp_q, dwp_k, dw_q, dw_k, stream=stream, t=t)
    return dqkv.view(b, s, tot_dim), dw_q.to(q_weight.dtype), dw_k.to(k_weight.dtype)


@_cudnn_qkv_norm_rope_bwd.register_fake
def _(dq, dk, dv, qkv, rstd_q, rstd_k, q_weight, k_weight, cos, sin, eps, h_q, h_kv, d):
    return torch.empty_like(qkv), torch.empty_like(q_weight), torch.empty_like(k_weight)


def _qkv_setup_ctx(ctx, inputs, output):
    qkv, q_weight, k_weight, cos, sin, eps, h_q, h_kv, d = inputs
    _qo, _ko, _vo, rstd_q, rstd_k = output
    ctx.save_for_backward(qkv, rstd_q, rstd_k, q_weight, k_weight, cos, sin)
    ctx.meta = (eps, h_q, h_kv, d)


def _qkv_backward(ctx, grad_q, grad_k, grad_v, _grad_rq, _grad_rk):
    qkv, rstd_q, rstd_k, q_weight, k_weight, cos, sin = ctx.saved_tensors
    eps, h_q, h_kv, d = ctx.meta
    dqkv, dwq, dwk = _cudnn_qkv_norm_rope_bwd(
        grad_q, grad_k, grad_v, qkv, rstd_q, rstd_k, q_weight, k_weight, cos, sin, eps, h_q, h_kv, d
    )
    return dqkv, dwq, dwk, None, None, None, None, None, None


_cudnn_qkv_norm_rope_fwd.register_autograd(_qkv_backward, setup_context=_qkv_setup_ctx)


def qkv_proj_qk_norm_rope(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV linear + QK-RMSNorm + RoPE keeping separate ``q/k/v_proj`` parameters intact."""
    mode = resolve_backend(backend, "qk_rope")
    b, s, _ = x.shape
    if mode == "eager":
        q = F.linear(x, q_weight).view(b, s, n_heads, head_dim)
        k = F.linear(x, k_weight).view(b, s, n_kv_heads, head_dim)
        v = F.linear(x, v_weight).view(b, s, n_kv_heads, head_dim)
        q, k = _eager_qk_norm_rope(q, k, q_norm_weight, k_norm_weight, cos, sin, eps)
        return q, k, v

    qkv = linear_op(x, torch.cat((q_weight, k_weight, v_weight), dim=0))
    if (
        mode in ("auto", "cudnn")
        and qkv.is_cuda
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and head_dim in _SUPPORTED_HEAD_DIMS
        and (b * s) >= _MIN_CUDNN_TOKENS
        and is_cudnn_cutedsl_available()
    ):
        q, k, v, _, _ = _cudnn_qkv_norm_rope_fwd(
            qkv, q_norm_weight, k_norm_weight, cos, sin, eps, n_heads, n_kv_heads, head_dim
        )
        return q, k, v

    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim
    q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q = q.view(b, s, n_heads, head_dim)
    k = k.view(b, s, n_kv_heads, head_dim)
    v = v.view(b, s, n_kv_heads, head_dim)
    q, k = _torch_qk_norm_rope(q, k, q_norm_weight, k_norm_weight, cos, sin, eps)
    return q, k, v
