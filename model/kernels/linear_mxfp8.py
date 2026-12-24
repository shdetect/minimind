"""MXFP8 (E4M3FN + UE8M0 1x32 block-scaled) Linear brick for SM100+ (Blackwell/Rubin).

Uses a fused 64x128 Triton dual-direction quantizer producing ``SWIZZLE_32_4_4`` MMA scales
directly into ``torch.nn.functional.scaled_mm(BlockWise1x32)``. Saves FP8 column-quantized
activations for backward (cutting saved activation VRAM in half) with zero host sync and
zero Dynamo graph breaks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .config import resolve_backend

_HAS_MXFP8_SCALED_MM: bool | None = None


def _is_mxfp8_linear_available(x: torch.Tensor, w: torch.Tensor) -> bool:
    global _HAS_MXFP8_SCALED_MM
    if not (x.is_cuda and w.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16):
        return False
    if _HAS_MXFP8_SCALED_MM is None:
        try:
            major, _ = torch.cuda.get_device_capability(x.device)
            _HAS_MXFP8_SCALED_MM = (
                major >= 10
                and hasattr(F, "scaled_mm")
                and hasattr(F, "ScalingType")
                and hasattr(F, "SwizzleType")
            )
        except Exception:
            _HAS_MXFP8_SCALED_MM = False
    if not _HAS_MXFP8_SCALED_MM:
        return False
    k = x.shape[-1]
    m = x.numel() // k
    n = w.shape[0]
    return m >= 128 and (m % 32 == 0) and k >= 128 and (k % 128 == 0) and n >= 128 and (n % 128 == 0)


@triton.jit
def _mxfp8_quant_64x128_kernel(
    X_ptr,
    Qr_ptr,
    Sr_ptr,
    Qc_ptr,
    Sc_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_qrm,
    stride_qrk,
    stride_qck,
    stride_qcm,
    sr_n_kblocks,
    sc_n_mblocks,
    DO_ROW: tl.constexpr,
    DO_COL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * 64 + tl.arange(0, 64)
    rk = pid_k * 128 + tl.arange(0, 128)
    mask_m = rm < M
    mask_k = rk < K
    x = tl.load(
        X_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
        mask=mask_m[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)

    if DO_ROW:
        x_r = tl.reshape(x, (64, 4, 32))
        amax_r = tl.max(tl.abs(x_r), axis=2)
        raw_r = amax_r * (1.0 / 448.0)
        bits_r = raw_r.to(tl.uint32, bitcast=True)
        exp_r = tl.where(raw_r > 0.0, (bits_r + 0x7FFFFF) >> 23, 0)
        exp_r = tl.minimum(exp_r, 254).to(tl.uint8)
        inv_r = tl.where(exp_r > 0, ((254 - exp_r.to(tl.uint32)) << 23).to(tl.float32, bitcast=True), 0.0)
        qr = tl.reshape((x_r * inv_r[:, :, None]).to(tl.float8e4nv), (64, 128))
        tl.store(
            Qr_ptr + rm[:, None] * stride_qrm + rk[None, :] * stride_qrk,
            qr,
            mask=mask_m[:, None] & mask_k[None, :],
        )
        r_idx = rm[:, None]
        sr_off = (
            ((r_idx >> 7) * sr_n_kblocks + pid_k) * 512
            + (r_idx & 31) * 16
            + ((r_idx >> 5) & 3) * 4
            + tl.arange(0, 4)[None, :]
        )
        tl.store(Sr_ptr + sr_off, exp_r, mask=mask_m[:, None])

    if DO_COL:
        xt = tl.trans(x)
        x_c = tl.reshape(xt, (128, 2, 32))
        amax_c = tl.max(tl.abs(x_c), axis=2)
        raw_c = amax_c * (1.0 / 448.0)
        bits_c = raw_c.to(tl.uint32, bitcast=True)
        exp_c = tl.where(raw_c > 0.0, (bits_c + 0x7FFFFF) >> 23, 0)
        exp_c = tl.minimum(exp_c, 254).to(tl.uint8)
        inv_c = tl.where(exp_c > 0, ((254 - exp_c.to(tl.uint32)) << 23).to(tl.float32, bitcast=True), 0.0)
        qc = tl.reshape((x_c * inv_c[:, :, None]).to(tl.float8e4nv), (128, 64))
        tl.store(
            Qc_ptr + rk[:, None] * stride_qck + rm[None, :] * stride_qcm,
            qc,
            mask=mask_k[:, None] & mask_m[None, :],
        )
        k_local = tl.arange(0, 128)[:, None]
        m_blk = (pid_m * 2 + tl.arange(0, 2))[None, :]
        sc_off = (
            (pid_k * sc_n_mblocks + (m_blk >> 2)) * 512
            + (k_local & 31) * 16
            + ((k_local >> 5) & 3) * 4
            + (m_blk & 3)
        )
        tl.store(Sc_ptr + sc_off, exp_c, mask=mask_k[:, None] & (m_blk < (M // 32)))


def _quant_mxfp8_2d(
    x: torch.Tensor, *, do_row: bool, do_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    sr_m = ((m + 127) // 128) * 128
    sr_k = ((k // 32 + 3) // 4) * 4
    sc_k = ((k + 127) // 128) * 128
    sc_m = ((m // 32 + 3) // 4) * 4

    alloc_sr = torch.empty if (m % 128 == 0) else torch.zeros
    alloc_sc = torch.empty if (m % 128 == 0) else torch.zeros

    if do_row:
        qr = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
        sr = alloc_sr((sr_m * sr_k,), device=x.device, dtype=torch.uint8)
    else:
        qr = torch.empty((1, 1), device=x.device, dtype=torch.float8_e4m3fn)
        sr = torch.empty((1,), device=x.device, dtype=torch.uint8)

    if do_col:
        qc = torch.empty((k, m), device=x.device, dtype=torch.float8_e4m3fn)
        sc = alloc_sc((sc_k * sc_m,), device=x.device, dtype=torch.uint8)
    else:
        qc = torch.empty((1, 1), device=x.device, dtype=torch.float8_e4m3fn)
        sc = torch.empty((1,), device=x.device, dtype=torch.uint8)

    grid = (triton.cdiv(m, 64), triton.cdiv(k, 128))
    _mxfp8_quant_64x128_kernel[grid](
        x,
        qr,
        sr,
        qc,
        sc,
        m,
        k,
        x.stride(0),
        x.stride(1),
        qr.stride(0),
        qr.stride(1),
        qc.stride(0),
        qc.stride(1),
        sr_k // 4,
        sc_m // 4,
        DO_ROW=do_row,
        DO_COL=do_col,
        num_warps=4,
    )
    return qr, sr, qc, sc


def _scaled_mm_mxfp8(a_f8: torch.Tensor, b_f8_t: torch.Tensor, sa_u8: torch.Tensor, sb_u8: torch.Tensor) -> torch.Tensor:
    return F.scaled_mm(
        a_f8,
        b_f8_t,
        sa_u8.view(torch.float8_e8m0fnu),
        F.ScalingType.BlockWise1x32,
        sb_u8.view(torch.float8_e8m0fnu),
        F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )


@torch.library.custom_op("minimind::mxfp8_linear_fwd", mutates_args=())
def _mxfp8_linear_fwd(
    x2: torch.Tensor,
    w: torch.Tensor,
    save_x_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2c = x2.contiguous()
    w2 = w.contiguous()
    xr, sxr, xc, sxc = _quant_mxfp8_2d(x2c, do_row=True, do_col=save_x_col)
    wr, swr, _, _ = _quant_mxfp8_2d(w2, do_row=True, do_col=False)
    y = _scaled_mm_mxfp8(xr, wr.t(), sxr, swr)
    return y, xc.view(torch.uint8), sxc


@_mxfp8_linear_fwd.register_fake
def _(x2, w, save_x_col):
    m, k = x2.shape
    y = x2.new_empty((m, w.shape[0]))
    if save_x_col:
        sc_k = ((k + 127) // 128) * 128
        sc_m = ((m // 32 + 3) // 4) * 4
        return y, x2.new_empty((k, m), dtype=torch.uint8), x2.new_empty((sc_k * sc_m,), dtype=torch.uint8)
    return y, x2.new_empty((1, 1), dtype=torch.uint8), x2.new_empty((1,), dtype=torch.uint8)


@torch.library.custom_op("minimind::mxfp8_linear_bwd", mutates_args=())
def _mxfp8_linear_bwd(
    dy2: torch.Tensor,
    w: torch.Tensor,
    xc_u8: torch.Tensor,
    sxc_u8: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy2c = dy2.contiguous()
    dyr, sdyr, dyc, sdyc = _quant_mxfp8_2d(dy2c, do_row=need_dx, do_col=need_dw)
    if need_dx:
        _, _, wc, swc = _quant_mxfp8_2d(w.contiguous(), do_row=False, do_col=True)
        dx = _scaled_mm_mxfp8(dyr, wc.t(), sdyr, swc)
    else:
        dx = dy2.new_empty((0,))
    if need_dw:
        xc = xc_u8.view(torch.float8_e4m3fn)
        dw = _scaled_mm_mxfp8(dyc, xc.t(), sdyc, sxc_u8)
    else:
        dw = w.new_empty((0,))
    return dx, dw


@_mxfp8_linear_bwd.register_fake
def _(dy2, w, xc_u8, sxc_u8, need_dx, need_dw):
    dx = dy2.new_empty((dy2.shape[0], w.shape[1])) if need_dx else dy2.new_empty((0,))
    dw = w.new_empty(w.shape) if need_dw else w.new_empty((0,))
    return dx, dw


def _setup_ctx(ctx, inputs, output):
    x2, w, save_x_col = inputs
    _y, xc_u8, sxc_u8 = output
    ctx.save_for_backward(w, xc_u8, sxc_u8)
    ctx.need_dx = bool(x2.requires_grad)
    ctx.need_dw = bool(w.requires_grad) and bool(save_x_col)


def _backward(ctx, grad_y, _grad_xc, _grad_sxc):
    w, xc_u8, sxc_u8 = ctx.saved_tensors
    dx, dw = _mxfp8_linear_bwd(grad_y, w, xc_u8, sxc_u8, ctx.need_dx, ctx.need_dw)
    return (dx if ctx.need_dx else None), (dw if ctx.need_dw else None), None


_mxfp8_linear_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def linear_op(x: torch.Tensor, weight: torch.Tensor, *, backend: str | None = None) -> torch.Tensor:
    """Linear projection ``x @ weight.T`` with pluggable ``cudnn_mxfp8`` backend."""
    mode = resolve_backend(backend, "linear")
    if mode == "cudnn_mxfp8" and _is_mxfp8_linear_available(x, weight):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        save_x_col = bool(torch.is_grad_enabled() and weight.requires_grad)
        y2, _, _ = _mxfp8_linear_fwd(x2, weight, save_x_col)
        return y2.view(*orig_shape[:-1], weight.shape[0])
    return F.linear(x, weight)
