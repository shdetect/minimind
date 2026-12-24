"""SM100+/SM107 FP8 SDPA (D=128) brick backed by ``cudnn_frontend`` CuTeDSL kernels.

Uses ``SdpaFwdDslSm100(pertensor_fp8=True, o=bf16)`` (which computes ``amax_o`` inside the
forward kernel for free) + ``SdpaBwdDslSm100D128Fp8``, paired with fast single-kernel
Triton ``atomic_max`` + FP8 cast quantization. Saves FP8 ``(q, k, v, o)`` for backward
(halving SDPA activation VRAM), zero host sync, and zero Dynamo graph breaks.
"""

from __future__ import annotations

import math
import threading

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ._cudnn_loader import ensure_cudnn_loaded, is_cudnn_cutedsl_available
from .config import resolve_backend

_PLAN_LOCK = threading.Lock()
_FWD_CACHE: dict[tuple, tuple] = {}
_BWD_CACHE: dict[tuple, object] = {}
_CONST_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_WS_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_consts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    c = _CONST_CACHE.get(idx)
    if c is None:
        scale_s = torch.full((1, 1, 1, 1), 448.0, dtype=torch.float32, device=device)
        descale_s = torch.full((1, 1, 1, 1), 1.0 / 448.0, dtype=torch.float32, device=device)
        one = torch.ones((1, 1, 1, 1), dtype=torch.float32, device=device)
        c = (scale_s, descale_s, one)
        _CONST_CACHE[idx] = c
    return c


def _get_workspace(device: torch.device, tag: str, nbytes: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need = max(nbytes, 16)
    key = (idx, tag)
    buf = _WS_CACHE.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.uint8, device=device)
        _WS_CACHE[key] = buf
    return buf


@triton.jit
def _amax_atomic_kernel(X_ptr, Out_u32_ptr, N, BLOCK: tl.constexpr, NUM_BLOCKS: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = pid * BLOCK
    stride = NUM_BLOCKS * BLOCK
    while base < N:
        off = base + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + off, mask=off < N, other=0.0).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(x))
        base += stride
    bmax = tl.max(acc, axis=0)
    tl.atomic_max(Out_u32_ptr, bmax.to(tl.uint32, bitcast=True))


@triton.jit
def _cast_fp8_from_amax_kernel(
    X_ptr, Y_ptr, Amax_ptr, Desc_ptr, N, MAX_FP8: tl.constexpr, IS_U32: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    if IS_U32:
        amax = tl.load(Amax_ptr).to(tl.float32, bitcast=True)
    else:
        amax = tl.load(Amax_ptr)
    amax = tl.maximum(amax, 1e-12)
    inv_s = MAX_FP8 / amax
    if pid == 0:
        tl.store(Desc_ptr, amax * (1.0 / MAX_FP8))
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + offs, (x * inv_s).to(tl.float8e4nv), mask=mask)


def _quant_pertensor_fp8(x_bshd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = x_bshd.numel()
    amax_u32 = torch.zeros((1,), device=x_bshd.device, dtype=torch.int32)
    desc = torch.empty((1, 1, 1, 1), device=x_bshd.device, dtype=torch.float32)
    out = torch.empty_like(x_bshd, dtype=torch.float8_e4m3fn)
    _amax_atomic_kernel[(512,)](x_bshd, amax_u32, n, BLOCK=4096, NUM_BLOCKS=512, num_warps=8)
    _cast_fp8_from_amax_kernel[(triton.cdiv(n, 4096),)](
        x_bshd, out, amax_u32, desc, n, MAX_FP8=448.0, IS_U32=True, BLOCK=4096, num_warps=8
    )
    return out, desc


def _cast_pertensor_fp8_from_f32_amax(x_bshd: torch.Tensor, amax_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = x_bshd.numel()
    desc = torch.empty((1, 1, 1, 1), device=x_bshd.device, dtype=torch.float32)
    out = torch.empty_like(x_bshd, dtype=torch.float8_e4m3fn)
    # 440.0 headroom avoids saturation from the <=0.5% FP32->BF16 rounding delta in kernel amax_o.
    _cast_fp8_from_amax_kernel[(triton.cdiv(n, 4096),)](
        x_bshd, out, amax_f32, desc, n, MAX_FP8=440.0, IS_U32=False, BLOCK=4096, num_warps=8
    )
    return out, desc


def _get_fwd_plan(q_f8: torch.Tensor, k_f8: torch.Tensor, v_f8: torch.Tensor, o_bf: torch.Tensor, lse: torch.Tensor, scale: float):
    b, h_q, s, d = q_f8.shape
    h_kv = k_f8.shape[1]
    dev = q_f8.device.index if q_f8.device.index is not None else torch.cuda.current_device()
    key = (dev, b, h_q, h_kv, s, d)
    plan = _FWD_CACHE.get(key)
    if plan is not None:
        return plan
    with _PLAN_LOCK:
        plan = _FWD_CACHE.get(key)
        if plan is not None:
            return plan
        ensure_cudnn_loaded()
        from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

        api = SdpaFwdDslSm100(
            sample_q=q_f8,
            sample_k=k_f8,
            sample_v=v_f8,
            sample_o=o_bf,
            sample_lse=lse,
            is_causal=True,
            scale_softmax=scale,
            pertensor_fp8=True,
        )
        if not api.check_support():
            raise RuntimeError(f"SdpaFwdDslSm100 FP8 unsupported for shape {key}")
        api.compile()
        plan = (api, api._dense_spec, api.scratch_workspace_bytes())
        _FWD_CACHE[key] = plan
        return plan


def _get_bwd_plan(
    q_f8: torch.Tensor,
    k_f8: torch.Tensor,
    v_f8: torch.Tensor,
    o_f8: torch.Tensor,
    do_f8: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
):
    b, h_q, s, d = q_f8.shape
    h_kv = k_f8.shape[1]
    dev = q_f8.device.index if q_f8.device.index is not None else torch.cuda.current_device()
    key = (dev, b, h_q, h_kv, s, d)
    plan = _BWD_CACHE.get(key)
    if plan is not None:
        return plan
    with _PLAN_LOCK:
        plan = _BWD_CACHE.get(key)
        if plan is not None:
            return plan
        ensure_cudnn_loaded()
        from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8

        api = SdpaBwdDslSm100D128Fp8(
            sample_q=q_f8,
            sample_k=k_f8,
            sample_v=v_f8,
            sample_o=o_f8,
            sample_do=do_f8,
            sample_stats=lse,
            sample_dq=dq,
            sample_dk=dk,
            sample_dv=dv,
            is_causal=True,
            scale_softmax=scale,
        )
        if not api.check_support():
            raise RuntimeError(f"SdpaBwdDslSm100D128Fp8 unsupported for shape {key}")
        api.compile()
        plan = (api, api.scratch_workspace_bytes())
        _BWD_CACHE[key] = plan
        return plan


def _can_use_fp8_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float, is_causal: bool) -> bool:
    if not (q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16):
        return False
    if not is_causal or dropout_p != 0.0:
        return False
    if q.ndim != 4:
        return False
    _b, h_q, s_q, d = q.shape
    _bk, h_kv, s_kv, dk = k.shape
    return (
        d == 128
        and dk == 128
        and v.shape[-1] == 128
        and s_q == s_kv
        and s_q >= 128
        and (s_q % 128 == 0)
        and (h_q % h_kv == 0)
        and is_cudnn_cutedsl_available()
    )


@torch.library.custom_op("minimind::cudnn_fp8_sdpa_fwd", mutates_args=())
def _cudnn_fp8_sdpa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    save_for_bwd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    ensure_cudnn_loaded()
    from cuda.bindings import driver as cuda
    from cudnn.sdpa.fwd.prepared import _with_scale, bind_dense, facts_of_tensor

    # Input q, k, v are [B, H, S, D]; Attention.forward passes bshd.transpose(1, 2) so this is zero-copy.
    q_bshd = q.transpose(1, 2).contiguous()
    k_bshd = k.transpose(1, 2).contiguous()
    v_bshd = v.transpose(1, 2).contiguous()
    b, s, h_q, d = q_bshd.shape
    scale = d**-0.5

    qf_bshd, dq_s = _quant_pertensor_fp8(q_bshd)
    kf_bshd, dk_s = _quant_pertensor_fp8(k_bshd)
    vf_bshd, dv_s = _quant_pertensor_fp8(v_bshd)
    q_f8 = qf_bshd.transpose(1, 2)
    k_f8 = kf_bshd.transpose(1, 2)
    v_f8 = vf_bshd.transpose(1, 2)

    o_bf_bshd = torch.empty((b, s, h_q, d), device=q.device, dtype=torch.bfloat16)
    o_bf = o_bf_bshd.transpose(1, 2)
    lse = torch.empty((b, h_q, s, 1), device=q.device, dtype=torch.float32)

    _api, spec, ws_bytes = _get_fwd_plan(q_f8, k_f8, v_f8, o_bf, lse, scale)
    ws = _get_workspace(q.device, "fwd", ws_bytes)
    scale_s, descale_s, one = _get_consts(q.device)
    amax_o = torch.zeros((1, 1, 1, 1), dtype=torch.float32, device=q.device)

    stream_int = int(torch.cuda.current_stream(q.device).cuda_stream)
    facts = {
        "q": facts_of_tensor(q_f8),
        "k": facts_of_tensor(k_f8),
        "v": facts_of_tensor(v_f8),
        "o": facts_of_tensor(o_bf),
        "lse": facts_of_tensor(lse),
    }
    frame = bind_dense(spec, facts, cuda.CUstream(stream_int), stream_int)
    ix = spec.index
    frame[ix["descale_q_ptr"]] = dq_s.data_ptr()
    frame[ix["descale_k_ptr"]] = dk_s.data_ptr()
    frame[ix["descale_v_ptr"]] = dv_s.data_ptr()
    frame[ix["scale_s_ptr"]] = scale_s.data_ptr()
    frame[ix["descale_s_ptr"]] = descale_s.data_ptr()
    frame[ix["scale_o_ptr"]] = one.data_ptr()
    frame[ix["amax_o_ptr"]] = amax_o.data_ptr()
    frame[ix["o_desc_ptr"]] = ws.data_ptr()
    spec.fn(*_with_scale(spec, frame, scale * math.log2(math.e)))

    if save_for_bwd:
        # Reuse kernel-computed amax_o (zero extra reduction pass) to save FP8 O for backward.
        of_bshd, do_s = _cast_pertensor_fp8_from_f32_amax(o_bf_bshd, amax_o)
    else:
        of_bshd = torch.empty((1,), device=q.device, dtype=torch.float8_e4m3fn)
        do_s = one

    return (
        o_bf,
        lse,
        qf_bshd.view(torch.uint8),
        kf_bshd.view(torch.uint8),
        vf_bshd.view(torch.uint8),
        of_bshd.view(torch.uint8),
        dq_s,
        dk_s,
        dv_s,
        do_s,
    )


@_cudnn_fp8_sdpa_fwd.register_fake
def _(q, k, v, save_for_bwd):
    b, h_q, s, d = q.shape
    h_kv = k.shape[1]
    o_bf = q.new_empty((b, s, h_q, d)).transpose(1, 2)
    lse = q.new_empty((b, h_q, s, 1), dtype=torch.float32)
    qf = q.new_empty((b, s, h_q, d), dtype=torch.uint8)
    kf = k.new_empty((b, s, h_kv, d), dtype=torch.uint8)
    vf = v.new_empty((b, s, h_kv, d), dtype=torch.uint8)
    of = q.new_empty((b, s, h_q, d), dtype=torch.uint8) if save_for_bwd else q.new_empty((1,), dtype=torch.uint8)
    s1 = q.new_empty((1, 1, 1, 1), dtype=torch.float32)
    return o_bf, lse, qf, kf, vf, of, s1, s1.clone(), s1.clone(), s1.clone()


@torch.library.custom_op("minimind::cudnn_fp8_sdpa_bwd", mutates_args=())
def _cudnn_fp8_sdpa_bwd(
    grad_o: torch.Tensor,
    lse: torch.Tensor,
    qf_bshd_u8: torch.Tensor,
    kf_bshd_u8: torch.Tensor,
    vf_bshd_u8: torch.Tensor,
    of_bshd_u8: torch.Tensor,
    dq_s: torch.Tensor,
    dk_s: torch.Tensor,
    dv_s: torch.Tensor,
    do_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    do_bshd = grad_o.transpose(1, 2).contiguous()
    dof_bshd, ddo_s = _quant_pertensor_fp8(do_bshd)

    q_f8 = qf_bshd_u8.view(torch.float8_e4m3fn).transpose(1, 2)
    k_f8 = kf_bshd_u8.view(torch.float8_e4m3fn).transpose(1, 2)
    v_f8 = vf_bshd_u8.view(torch.float8_e4m3fn).transpose(1, 2)
    o_f8 = of_bshd_u8.view(torch.float8_e4m3fn).transpose(1, 2)
    do_f8 = dof_bshd.transpose(1, 2)

    b, h_q, s, d = q_f8.shape
    h_kv = k_f8.shape[1]
    scale = d**-0.5

    dq = torch.empty((b, s, h_q, d), device=grad_o.device, dtype=torch.bfloat16).transpose(1, 2)
    dk = torch.empty((b, s, h_kv, d), device=grad_o.device, dtype=torch.bfloat16).transpose(1, 2)
    dv = torch.empty((b, s, h_kv, d), device=grad_o.device, dtype=torch.bfloat16).transpose(1, 2)

    bwd_api, ws_bytes = _get_bwd_plan(q_f8, k_f8, v_f8, o_f8, do_f8, lse, dq, dk, dv, scale)
    ws = _get_workspace(grad_o.device, "bwd", ws_bytes)
    scale_s, descale_s, one = _get_consts(grad_o.device)
    # Scale-invariant dP dynamic scaling: |dP| = |dO @ V^T| tracks amax(dO)*amax(V), avoiding E4M3 underflow on small CE grads.
    descale_dp = (ddo_s * dv_s * 112.0).clamp(min=1e-30)
    scale_dp = 1.0 / descale_dp

    bwd_api.execute(
        q_tensor=q_f8,
        k_tensor=k_f8,
        v_tensor=v_f8,
        o_tensor=o_f8,
        do_tensor=do_f8,
        stats_tensor=lse,
        dq_tensor=dq,
        dk_tensor=dk,
        dv_tensor=dv,
        scale_softmax=scale,
        workspace=ws,
        descale_q=dq_s,
        descale_k=dk_s,
        descale_v=dv_s,
        descale_o=do_s,
        descale_dO=ddo_s,
        descale_s=descale_s,
        scale_s=scale_s,
        descale_dP=descale_dp,
        scale_dP=scale_dp,
        scale_dQ=one,
        scale_dK=one,
        scale_dV=one,
    )
    return dq, dk, dv


@_cudnn_fp8_sdpa_bwd.register_fake
def _(grad_o, lse, qf_bshd_u8, kf_bshd_u8, vf_bshd_u8, of_bshd_u8, dq_s, dk_s, dv_s, do_s):
    b, s, h_q, d = qf_bshd_u8.shape
    h_kv = kf_bshd_u8.shape[2]
    return (
        grad_o.new_empty((b, s, h_q, d)).transpose(1, 2),
        grad_o.new_empty((b, s, h_kv, d)).transpose(1, 2),
        grad_o.new_empty((b, s, h_kv, d)).transpose(1, 2),
    )


def _setup_ctx(ctx, inputs, output):
    _o_bf, lse, qf, kf, vf, of, dq_s, dk_s, dv_s, do_s = output
    ctx.save_for_backward(lse, qf, kf, vf, of, dq_s, dk_s, dv_s, do_s)


def _backward(ctx, grad_o, *_unused):
    lse, qf, kf, vf, of, dq_s, dk_s, dv_s, do_s = ctx.saved_tensors
    dq, dk, dv = _cudnn_fp8_sdpa_bwd(grad_o, lse, qf, kf, vf, of, dq_s, dk_s, dv_s, do_s)
    return dq, dk, dv, None


_cudnn_fp8_sdpa_fwd.register_autograd(_backward, setup_context=_setup_ctx)


_FLEX_BLOCK_MASK_FN = None
_FLEX_ATTN_FN = None


def _get_flex_ops():
    global _FLEX_BLOCK_MASK_FN, _FLEX_ATTN_FN
    if _FLEX_ATTN_FN is None:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        def _make_bm(doc_ids: torch.Tensor):
            def doc_causal(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

            return create_block_mask(
                doc_causal,
                B=doc_ids.shape[0],
                H=None,
                Q_LEN=doc_ids.shape[1],
                KV_LEN=doc_ids.shape[1],
                device=doc_ids.device,
            )

        _FLEX_BLOCK_MASK_FN = torch.compile(_make_bm)
        _FLEX_ATTN_FN = (flex_attention, torch.compile(flex_attention))
    return _FLEX_BLOCK_MASK_FN, _FLEX_ATTN_FN


def build_doc_causal_mask(doc_ids: torch.Tensor, *, use_flex: bool = True):
    """Build an intra-document causal mask (CUDA ``BlockMask`` via FlexAttention, or 4D bool fallback)."""
    if use_flex and doc_ids.is_cuda:
        try:
            make_bm, _ = _get_flex_ops()
            return make_bm(doc_ids)
        except Exception:
            pass
    s = doc_ids.shape[1]
    idx = torch.arange(s, device=doc_ids.device)
    causal = (idx[:, None] >= idx[None, :]).unsqueeze(0)
    return (causal & (doc_ids[:, :, None] == doc_ids[:, None, :])).unsqueeze(1)


def sdpa_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    is_causal: bool = True,
    enable_gqa: bool = False,
    backend: str | None = None,
    block_mask=None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with pluggable SM100+ ``cudnn_fp8`` (D=128) and FlexAttention doc-mask."""
    if block_mask is not None:
        # shortcut: cudnn_fp8 SDPA does not yet wire varlen THD cu_seqlens; upgrade when adding FP8 varlen SDPA.
        _, (raw_flex, compiled_flex) = _get_flex_ops()
        flex_fn = raw_flex if torch.compiler.is_compiling() else compiled_flex
        return flex_fn(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)
    if attn_mask is not None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False, enable_gqa=enable_gqa
        )
    mode = resolve_backend(backend, "sdpa")
    if mode == "cudnn_fp8" and _can_use_fp8_sdpa(q, k, v, dropout_p, is_causal):
        save = bool(torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))
        out = _cudnn_fp8_sdpa_fwd(q, k, v, save)[0]
        return out
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=is_causal, enable_gqa=enable_gqa
    )
