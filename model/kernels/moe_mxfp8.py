"""Rubin SM100+ MXFP8 block-scaled 6-kernel MoE SwiGLU LEGO brick (``cudnn_mxfp8``).

Quantizes BF16 activations/gradients (fused with zero-atomic 256-aligned gather) and weights into
E4M3FN + E8M0FNU (`sf_vec_size=32`, ``F8_128x4`` MMA-swizzled scales), then runs all 6 grouped GEMMs
on FP8 Tensor Cores (`fc1+swiglu+prob+quant`, `fc2`, `dglu+dprob+quant`, `dgrad1`, `wgrad2`, `wgrad1`).
BF16/FP32 checkpoint layout and public API stay identical to ``cudnn`` / ``torch`` / ``eager``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ._cudnn_loader import ensure_cudnn_loaded, is_cudnn_cutedsl_available

_ALIGN = 256
_SF_VEC = 32
_MIN_CUDNN_ROUTED_ROWS = 256
# Compile wgrad on >=4096 rows/expert so cudnn selects DenseRubinKernel (1.9x faster on large M, also safe on empty/small M).
_WGRAD_COMPILE_PER_EXPERT = 4096

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _e8m0_from_amax(amax):
        scaled = amax * (1.0 / 448.0)
        bits = scaled.to(tl.uint32, bitcast=True)
        exp_raw = ((bits + 0x7FFFFF) >> 23) & 0xFF
        exp_clamped = tl.minimum(tl.maximum(exp_raw, 1), 253)
        exp_u8 = tl.where(amax > 0.0, exp_clamped, 127).to(tl.uint8)
        inv_scale = ((254 - exp_u8.to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
        return exp_u8, inv_scale

    @triton.jit
    def _gather_mxfp8_dual_kernel(
        src_ptr,
        src_tok_ptr,
        offs_ptr,
        out_row_ptr,
        out_col_ptr,
        sf_row_ptr,
        sf_col_ptr,
        H: tl.constexpr,
        E: tl.constexpr,
    ):
        # 32x128 tiles match both row-block (32 cols) and col-block (32 rows) without transpose or register spill.
        pid_m32 = tl.program_id(0)
        pid_h = tl.program_id(1)
        r0 = pid_m32 * 32
        h0 = pid_h * 128

        start_e = 0
        end_e = 0
        found = False
        for e in tl.static_range(E):
            off_e = tl.load(offs_ptr + e)
            is_hit = (not found) & (r0 < off_e)
            end_e = tl.where(is_hit, off_e, end_e)
            found = found | is_hit
            start_e = tl.where(found, start_e, off_e)
        if not found:
            return

        rm = tl.arange(0, 32)
        rh = tl.arange(0, 128)
        toks = tl.load(src_tok_ptr + r0 + rm).to(tl.int64)
        valid = toks >= 0
        vals = tl.load(
            src_ptr + toks[:, None] * H + (h0 + rh)[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        vals_r = vals.reshape(32, 4, 32)
        row_amax = tl.max(tl.abs(vals_r), axis=2)
        exp_r, inv_r = _e8m0_from_amax(row_amax)
        q_row = (vals_r * inv_r[:, :, None]).to(tl.float8e4nv).reshape(32, 128)
        row_ptrs = (r0 + rm)[:, None].to(tl.int64) * H + (h0 + rh)[None, :]
        tl.store(out_row_ptr + row_ptrs, q_row)

        pid_m128 = pid_m32 // 4
        s = pid_m32 % 4
        sfr_base = (pid_m128.to(tl.int64) * (H // 128) + pid_h) * 512
        tl.store(sf_row_ptr + sfr_base + rm[:, None] * 16 + s * 4 + tl.arange(0, 4)[None, :], exp_r)

        col_amax = tl.max(tl.abs(vals), axis=0)
        exp_c, inv_c = _e8m0_from_amax(col_amax)
        tl.store(out_col_ptr + row_ptrs, (vals * inv_c[None, :]).to(tl.float8e4nv))

        # Per-expert discrete F8_128x4 col-SF layout (matches discrete_col_sfd=True & GroupedGemmWgradBlockScaledAPI).
        tokens_e = (end_e - start_e).to(tl.int64)
        m128_loc = (r0 - start_e).to(tl.int64) // 128
        sfc_base = (H * start_e.to(tl.int64) // 32) + (pid_h.to(tl.int64) * (tokens_e // 128) + m128_loc) * 512
        tl.store(sf_col_ptr + sfc_base + (rh % 32) * 16 + (rh // 32) * 4 + s, exp_c)

    @triton.jit
    def _quantize_weight_mxfp8_kernel(
        w_ptr,
        out_ptr,
        sf_ptr,
        D0: tl.constexpr,
        D1: tl.constexpr,
        AXIS: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_0 = tl.program_id(1)
        pid_1 = tl.program_id(2)
        r0 = pid_0 * 32
        c0 = pid_1 * 128
        rr = tl.arange(0, 32)
        cc = tl.arange(0, 128)
        e_off = pid_e.to(tl.int64) * (D0 * D1)
        ptrs = e_off + (r0 + rr)[:, None].to(tl.int64) * D1 + (c0 + cc)[None, :]
        vals = tl.load(w_ptr + ptrs).to(tl.float32)

        m128 = pid_0 // 4
        s = pid_0 % 4
        if AXIS == 2:
            v = vals.reshape(32, 4, 32)
            exp_u8, inv = _e8m0_from_amax(tl.max(tl.abs(v), axis=2))
            tl.store(out_ptr + ptrs, (v * inv[:, :, None]).to(tl.float8e4nv).reshape(32, 128))
            sf_base = pid_e.to(tl.int64) * (D0 * D1 // 32) + (m128.to(tl.int64) * (D1 // 128) + pid_1) * 512
            tl.store(sf_ptr + sf_base + rr[:, None] * 16 + s * 4 + tl.arange(0, 4)[None, :], exp_u8)
        else:
            exp_u8, inv = _e8m0_from_amax(tl.max(tl.abs(vals), axis=0))
            tl.store(out_ptr + ptrs, (vals * inv[None, :]).to(tl.float8e4nv))
            sf_base = pid_e.to(tl.int64) * (D0 * D1 // 32) + (pid_1.to(tl.int64) * (D0 // 128) + m128) * 512
            tl.store(sf_ptr + sf_base + (cc % 32) * 16 + (cc // 32) * 4 + s, exp_u8)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _gather_mxfp8_dual(
    src_bf16: torch.Tensor,
    src_tok: torch.Tensor,
    padded_offsets: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m_cap = src_tok.shape[0]
    h = src_bf16.shape[1]
    dev = src_bf16.device
    out_row = torch.empty((m_cap, h), dtype=torch.float8_e4m3fn, device=dev)
    out_col = torch.empty((m_cap, h), dtype=torch.float8_e4m3fn, device=dev)
    sf_row = torch.empty((m_cap * h // _SF_VEC,), dtype=torch.uint8, device=dev)
    sf_col = torch.empty((h * m_cap // _SF_VEC,), dtype=torch.uint8, device=dev)
    _gather_mxfp8_dual_kernel[(m_cap // 32, h // 128)](
        src_bf16, src_tok, padded_offsets, out_row, out_col, sf_row, sf_col, H=h, E=num_experts, num_warps=2
    )
    return out_row, out_col, sf_row.view(torch.float8_e8m0fnu), sf_col.view(torch.float8_e8m0fnu)


def _quantize_weight_mxfp8(w_bf16: torch.Tensor, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    e, d0, d1 = w_bf16.shape
    out = torch.empty((e, d0, d1), dtype=torch.float8_e4m3fn, device=w_bf16.device)
    sf = torch.empty((e * d0 * d1 // _SF_VEC,), dtype=torch.uint8, device=w_bf16.device)
    _quantize_weight_mxfp8_kernel[(e, d0 // 32, d1 // 128)](
        w_bf16, out, sf, D0=d0, D1=d1, AXIS=axis, num_warps=2
    )
    return out, sf.view(torch.float8_e8m0fnu)


@dataclass
class _MoEMxfp8Plans:
    fc1: object
    fc2: object
    dglu: object
    dgrad1: object
    wgrad2: object
    wgrad1: object
    alpha: torch.Tensor
    beta: torch.Tensor
    norm_const: torch.Tensor
    ws_dglu: torch.Tensor


_MXFP8_PLAN_CACHE: dict[tuple[int, int, int, int], _MoEMxfp8Plans] = {}


def can_use_cudnn_mxfp8(
    x_flat: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    act_fn: Callable,
    routed_rows: int,
    compute_dtype: torch.dtype,
    is_silu: Callable[[Callable], bool],
) -> bool:
    if not (
        _HAS_TRITON
        and x_flat.is_cuda
        and compute_dtype == torch.bfloat16
        and is_silu(act_fn)
        and routed_rows >= _MIN_CUDNN_ROUTED_ROWS
        and is_cudnn_cutedsl_available()
    ):
        return False
    e, two_i, h = gate_up_proj.shape
    if two_i % 2 != 0:
        return False
    inter = two_i // 2
    return down_proj.shape == (e, h, inter) and inter % 128 == 0 and h % 128 == 0 and e >= 1


def _get_mxfp8_plans(device: torch.device, e: int, h: int, inter: int) -> _MoEMxfp8Plans:
    key = (device.index, e, h, inter)
    plans = _MXFP8_PLAN_CACHE.get(key)
    if plans is not None:
        return plans

    ensure_cudnn_loaded()
    from cudnn.gemm.cutedsl.grouped.dglu._blockscaled_api import GroupedGemmDgluBlockScaledAPI
    from cudnn.gemm.cutedsl.grouped.glu._blockscaled_api import GroupedGemmGluBlockScaledAPI
    from cudnn.gemm.cutedsl.grouped.quant.api import GroupedGemmQuantSm100
    from cudnn.gemm.cutedsl.grouped.wgrad._blockscaled_api import GroupedGemmWgradBlockScaledAPI

    with torch.cuda.device(device):
        m_s = e * _ALIGN
        s_offs = torch.arange(_ALIGN, m_s + 1, _ALIGN, dtype=torch.int32, device=device)
        alpha = torch.ones((e,), dtype=torch.float32, device=device)
        beta = torch.ones((e,), dtype=torch.float32, device=device)
        norm_const = torch.ones((1,), dtype=torch.float32, device=device)
        s_prob = torch.ones((m_s,), dtype=torch.float32, device=device)
        s_dprob = torch.zeros((m_s,), dtype=torch.float32, device=device)

        s_a = torch.empty((m_s, h), dtype=torch.float8_e4m3fn, device=device)
        s_sfa_r = torch.empty((m_s * h // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_c = torch.empty((m_s, 2 * inter), dtype=torch.bfloat16, device=device)
        s_dc_r = torch.empty((m_s, 2 * inter), dtype=torch.float8_e4m3fn, device=device)
        s_dc_c = torch.empty((m_s, 2 * inter), dtype=torch.float8_e4m3fn, device=device)
        s_sfdc_r = torch.empty((m_s * 2 * inter // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_sfdc_c = torch.empty((2 * inter * m_s // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_d_r = torch.empty((m_s, inter), dtype=torch.float8_e4m3fn, device=device)
        s_d_c = torch.empty((m_s, inter), dtype=torch.float8_e4m3fn, device=device)
        s_sfd_r = torch.empty((m_s * inter // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_sfd_c = torch.empty((inter * m_s // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_y = torch.empty((m_s, h), dtype=torch.bfloat16, device=device)
        s_w1 = torch.empty((e, 2 * inter, h), dtype=torch.float8_e4m3fn, device=device)
        s_sfw1 = torch.empty((e * 2 * inter * h // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_w2 = torch.empty((e, h, inter), dtype=torch.float8_e4m3fn, device=device)
        s_sfw2 = torch.empty((e * h * inter // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        s_dw1 = torch.empty((e, 2 * inter, h), dtype=torch.bfloat16, device=device)
        s_dw2 = torch.empty((e, h, inter), dtype=torch.bfloat16, device=device)

        fc1 = GroupedGemmGluBlockScaledAPI(
            s_a, s_c, s_d_r, s_sfa_r, s_offs, alpha, s_d_c,
            sample_b=s_w1, sample_sfb=s_sfw1,
            sample_sfd_row=s_sfd_r, sample_sfd_col=s_sfd_c,
            sample_norm_const=norm_const, sample_prob=s_prob,
            sf_vec_size=_SF_VEC, discrete_col_sfd=True, use_dynamic_sched=True,
            act_func="swiglu", b_major="k", glu_layout="gate_then_up",
        )
        fc1.check_support()
        fc1.compile()

        fc2 = GroupedGemmQuantSm100(
            s_d_r, s_sfd_r, s_offs, alpha, s_y,
            sample_b=s_w2, sample_sfb=s_sfw2,
            sf_vec_size=_SF_VEC, b_major="k", use_dynamic_sched=True,
        )
        fc2.check_support()
        fc2.compile()

        dglu = GroupedGemmDgluBlockScaledAPI(
            s_a, s_c, s_dc_r, s_dc_c, s_sfa_r, s_offs, alpha, beta, s_prob, s_dprob,
            sample_b=s_w2, sample_sfb=s_sfw2,
            sample_sfd_row=s_sfdc_r, sample_sfd_col=s_sfdc_c,
            sample_norm_const=norm_const,
            sf_vec_size=_SF_VEC, discrete_col_sfd=True, use_dynamic_sched=True,
            act_func="dswiglu", b_major="n", glu_layout="gate_then_up",
        )
        dglu.check_support()
        dglu.compile()
        ws_dglu = torch.empty(max(dglu.scratch_workspace_bytes(), 128), dtype=torch.uint8, device=device)

        dgrad1 = GroupedGemmQuantSm100(
            s_dc_r, s_sfdc_r, s_offs, alpha, s_y,
            sample_b=s_w1, sample_sfb=s_sfw1,
            sf_vec_size=_SF_VEC, b_major="n", use_dynamic_sched=True,
        )
        dgrad1.check_support()
        dgrad1.compile()

        mw = e * _WGRAD_COMPILE_PER_EXPERT
        w_offs = torch.arange(_WGRAD_COMPILE_PER_EXPERT, mw + 1, _WGRAD_COMPILE_PER_EXPERT, dtype=torch.int32, device=device)
        sw_dy = torch.empty((mw, h), dtype=torch.float8_e4m3fn, device=device)
        sw_sfdy = torch.empty((h * mw // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        sw_d = torch.empty((mw, inter), dtype=torch.float8_e4m3fn, device=device)
        sw_sfd = torch.empty((inter * mw // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        wgrad2 = GroupedGemmWgradBlockScaledAPI(sw_dy.t(), sw_d, sw_sfdy, sw_sfd, w_offs, sample_wgrad=s_dw2, sf_vec_size=_SF_VEC)
        wgrad2.check_support()
        wgrad2.compile()
        del sw_d, sw_sfd

        sw_dc = torch.empty((mw, 2 * inter), dtype=torch.float8_e4m3fn, device=device)
        sw_sfdc = torch.empty((2 * inter * mw // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=device)
        wgrad1 = GroupedGemmWgradBlockScaledAPI(sw_dc.t(), sw_dy, sw_sfdc, sw_sfdy, w_offs, sample_wgrad=s_dw1, sf_vec_size=_SF_VEC)
        wgrad1.check_support()
        wgrad1.compile()
        del sw_dy, sw_sfdy, sw_dc, sw_sfdc

        plans = _MoEMxfp8Plans(
            fc1=fc1, fc2=fc2, dglu=dglu, dgrad1=dgrad1, wgrad2=wgrad2, wgrad1=wgrad1,
            alpha=alpha, beta=beta, norm_const=norm_const, ws_dglu=ws_dglu,
        )
    _MXFP8_PLAN_CACHE[key] = plans
    return plans


@torch.library.custom_op("minimind::cudnn_mxfp8_moe_swiglu_fwd", mutates_args=())
def _cudnn_mxfp8_moe_swiglu_fwd(
    x_bf16: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    src_tok: torch.Tensor,
    inv_dst: torch.Tensor,
    padded_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .moe_grouped import _cu_stream, _reduce_k

    e, two_i, h = w1.shape
    inter = two_i // 2
    m_cap = src_tok.shape[0]
    dev = x_bf16.device
    plans = _get_mxfp8_plans(dev, e, h, inter)
    stream = _cu_stream(dev)

    x_c = x_bf16.contiguous()
    w1_bf16 = w1.to(torch.bfloat16).contiguous()
    w2_bf16 = w2.to(torch.bfloat16).contiguous()
    offs_i32 = padded_offsets.to(torch.int32).contiguous()

    a_row, a_col, sfa_row, sfa_col = _gather_mxfp8_dual(x_c, src_tok, offs_i32, e)
    w1_k, sfw1_k = _quantize_weight_mxfp8(w1_bf16, axis=2)
    w2_k, sfw2_k = _quantize_weight_mxfp8(w2_bf16, axis=2)

    prob_pad = torch.zeros((m_cap,), dtype=torch.float32, device=dev)
    prob_pad.scatter_(0, inv_dst.reshape(-1).to(torch.int64), topk_weight.reshape(-1).to(torch.float32))

    c_buf = torch.empty((m_cap, two_i), dtype=torch.bfloat16, device=dev)
    d_row = torch.empty((m_cap, inter), dtype=torch.float8_e4m3fn, device=dev)
    d_col = torch.empty((m_cap, inter), dtype=torch.float8_e4m3fn, device=dev)
    sfd_row = torch.empty((m_cap * inter // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=dev)
    sfd_col = torch.empty((inter * m_cap // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=dev)
    y_pad = torch.empty((m_cap, h), dtype=torch.bfloat16, device=dev)

    plans.fc1.execute(
        a_row, c_buf, d_row, sfa_row, offs_i32, plans.alpha,
        b_tensor=w1_k, sfb_tensor=sfw1_k, d_col_tensor=d_col,
        sfd_row_tensor=sfd_row, sfd_col_tensor=sfd_col,
        norm_const_tensor=plans.norm_const, prob_tensor=prob_pad,
        current_stream=stream,
    )
    plans.fc2.execute(
        d_row, sfd_row, offs_i32, plans.alpha, y_pad,
        b_tensor=w2_k, sfb_tensor=sfw2_k,
        current_stream=stream,
    )
    y = _reduce_k(y_pad, inv_dst)
    # Expose saved FP8/E8M0 buffers as uint8 views across autograd/Dynamo boundaries (zero-copy).
    return (
        y,
        a_col.view(torch.uint8),
        sfa_col.view(torch.uint8),
        c_buf,
        d_col.view(torch.uint8),
        sfd_col.view(torch.uint8),
        prob_pad,
    )


@_cudnn_mxfp8_moe_swiglu_fwd.register_fake
def _(x_bf16, w1, w2, topk_weight, src_tok, inv_dst, padded_offsets):
    m_cap = src_tok.shape[0]
    h = x_bf16.shape[1]
    two_i = w1.shape[1]
    inter = two_i // 2
    return (
        torch.empty_like(x_bf16),
        x_bf16.new_empty((m_cap, h), dtype=torch.uint8),
        x_bf16.new_empty((h * m_cap // _SF_VEC,), dtype=torch.uint8),
        x_bf16.new_empty((m_cap, two_i), dtype=torch.bfloat16),
        x_bf16.new_empty((m_cap, inter), dtype=torch.uint8),
        x_bf16.new_empty((inter * m_cap // _SF_VEC,), dtype=torch.uint8),
        x_bf16.new_empty((m_cap,), dtype=torch.float32),
    )


@torch.library.custom_op("minimind::cudnn_mxfp8_moe_swiglu_bwd", mutates_args=())
def _cudnn_mxfp8_moe_swiglu_bwd(
    dy: torch.Tensor,
    a_col_u8: torch.Tensor,
    sfa_col_u8: torch.Tensor,
    c_buf: torch.Tensor,
    d_col_u8: torch.Tensor,
    sfd_col_u8: torch.Tensor,
    prob_pad: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    src_tok: torch.Tensor,
    inv_dst: torch.Tensor,
    padded_offsets: torch.Tensor,
    topk_w_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .moe_grouped import _cu_stream, _reduce_k

    e, two_i, h = w1.shape
    inter = two_i // 2
    m_cap = src_tok.shape[0]
    dev = dy.device
    plans = _get_mxfp8_plans(dev, e, h, inter)
    stream = _cu_stream(dev)

    offs_i32 = padded_offsets.to(torch.int32).contiguous()
    dy_row, dy_col, sfdy_row, sfdy_col = _gather_mxfp8_dual(dy.to(torch.bfloat16).contiguous(), src_tok, offs_i32, e)
    w2_n, sfw2_n = _quantize_weight_mxfp8(w2.to(torch.bfloat16).contiguous(), axis=1)
    w1_n, sfw1_n = _quantize_weight_mxfp8(w1.to(torch.bfloat16).contiguous(), axis=1)

    dc_row = torch.empty((m_cap, two_i), dtype=torch.float8_e4m3fn, device=dev)
    dc_col = torch.empty((m_cap, two_i), dtype=torch.float8_e4m3fn, device=dev)
    sfdc_row = torch.empty((m_cap * two_i // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=dev)
    sfdc_col = torch.empty((two_i * m_cap // _SF_VEC,), dtype=torch.float8_e8m0fnu, device=dev)
    dprob_pad = torch.zeros((m_cap,), dtype=torch.float32, device=dev)
    da_pad = torch.empty((m_cap, h), dtype=torch.bfloat16, device=dev)
    dw2 = torch.empty((e, h, inter), dtype=torch.bfloat16, device=dev)
    dw1 = torch.empty((e, two_i, h), dtype=torch.bfloat16, device=dev)

    plans.dglu.execute(
        dy_row, c_buf, dc_row, dc_col, sfdy_row, offs_i32, plans.alpha, plans.beta, prob_pad, dprob_pad,
        b_tensor=w2_n, sfb_tensor=sfw2_n,
        sfd_row_tensor=sfdc_row, sfd_col_tensor=sfdc_col,
        norm_const_tensor=plans.norm_const, workspace=plans.ws_dglu,
        current_stream=stream,
    )
    plans.dgrad1.execute(
        dc_row, sfdc_row, offs_i32, plans.alpha, da_pad,
        b_tensor=w1_n, sfb_tensor=sfw1_n,
        current_stream=stream,
    )
    plans.wgrad2.execute(
        dy_col.t(), d_col_u8.view(torch.float8_e4m3fn), sfdy_col, sfd_col_u8.view(torch.float8_e8m0fnu), offs_i32,
        wgrad_tensor=dw2, current_stream=stream,
    )
    plans.wgrad1.execute(
        dc_col.t(), a_col_u8.view(torch.float8_e4m3fn), sfdc_col, sfa_col_u8.view(torch.float8_e8m0fnu), offs_i32,
        wgrad_tensor=dw1, current_stream=stream,
    )

    dx = _reduce_k(da_pad, inv_dst)
    dtopk_w = dprob_pad[inv_dst.to(torch.int64)].to(topk_w_dtype)
    return dx.to(dy.dtype), dw1.to(w1.dtype), dw2.to(w2.dtype), dtopk_w


@_cudnn_mxfp8_moe_swiglu_bwd.register_fake
def _(dy, a_col_u8, sfa_col_u8, c_buf, d_col_u8, sfd_col_u8, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets, topk_w_dtype):
    return (
        torch.empty_like(dy),
        torch.empty_like(w1),
        torch.empty_like(w2),
        dy.new_empty(inv_dst.shape, dtype=topk_w_dtype),
    )


def _setup_ctx(ctx, inputs, output):
    _x_bf16, w1, w2, topk_weight, src_tok, inv_dst, padded_offsets = inputs
    _y, a_col_u8, sfa_col_u8, c_buf, d_col_u8, sfd_col_u8, prob_pad = output
    ctx.save_for_backward(a_col_u8, sfa_col_u8, c_buf, d_col_u8, sfd_col_u8, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets)
    ctx.topk_w_dtype = topk_weight.dtype


def _backward(ctx, grad_y, *_unused):
    a_col_u8, sfa_col_u8, c_buf, d_col_u8, sfd_col_u8, prob_pad, w1, w2, src_tok, inv_dst, padded_offsets = ctx.saved_tensors
    dx, dw1, dw2, dtopk_w = _cudnn_mxfp8_moe_swiglu_bwd(
        grad_y, a_col_u8, sfa_col_u8, c_buf, d_col_u8, sfd_col_u8, prob_pad,
        w1, w2, src_tok, inv_dst, padded_offsets, ctx.topk_w_dtype,
    )
    return dx, dw1, dw2, dtopk_w, None, None, None


_cudnn_mxfp8_moe_swiglu_fwd.register_autograd(_backward, setup_context=_setup_ctx)
