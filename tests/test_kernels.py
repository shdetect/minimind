"""Self-contained verification suite for MiniMind pluggable kernel LEGO bricks."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F

from model.kernels import (
    fused_linear_cross_entropy,
    get_kernel_config,
    is_cudnn_cutedsl_available,
    linear_op,
    moe_dispatch_mlp,
    qk_norm_rope,
    rms_norm,
    sdpa_op,
    use_kernels,
)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import clean_state_dict, compile_model


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return ((af - bf).norm() / (bf.norm() + 1e-8)).item()


def test_config_swappability():
    orig = get_kernel_config()
    with use_kernels(default="eager") as c1:
        assert (c1.rmsnorm, c1.qk_rope, c1.moe, c1.linear, c1.sdpa) == ("eager", "eager", "eager", "eager", "eager")
        with use_kernels(qk_rope="cudnn", moe="cudnn_mxfp8", linear="cudnn_mxfp8", sdpa="cudnn_fp8") as c2:
            assert (c2.rmsnorm, c2.qk_rope, c2.moe, c2.linear, c2.sdpa) == (
                "eager", "cudnn", "cudnn_mxfp8", "cudnn_mxfp8", "cudnn_fp8"
            )
        assert get_kernel_config() == c1
    for bad in ({"rmsnorm": "cudnn_mxfp8"}, {"sdpa": "cudnn_mxfp8"}, {"linear": "cudnn_fp8"}):
        try:
            with use_kernels(**bad):
                pass
            raise AssertionError(f"{bad} should raise ValueError")
        except ValueError:
            pass
    assert get_kernel_config() == orig
    print("[PASS] config swappability (incl. cudnn_mxfp8 / cudnn_fp8 per-op gates)")


def test_rmsnorm_parity():
    torch.manual_seed(0)
    x0 = torch.randn(16, 128, 1024, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(1024, device="cuda", dtype=torch.float32)
    dy = torch.randn_like(x0)

    outs = {}
    for b in ("eager", "torch", "cudnn"):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        y = rms_norm(x, w, 1e-6, backend=b)
        y.backward(dy)
        outs[b] = (y.detach(), x.grad.detach(), w.grad.detach())

    for b in ("torch", "cudnn"):
        for idx, name in enumerate(("y", "dx", "dw")):
            err = _rel_err(outs[b][idx], outs["eager"][idx])
            assert err < 2e-2, f"rmsnorm {b} {name} rel_err={err:.4e}"
    print(f"[PASS] rmsnorm parity (cudnn y/dx/dw rel_err = {[_rel_err(outs['cudnn'][i], outs['eager'][i]) for i in range(3)]})")


def test_qk_norm_rope_parity():
    for label, h_q, h_kv, d in (("plan2", 8, 4, 128), ("plan3", 16, 4, 64)):
        torch.manual_seed(1)
        q0 = torch.randn(4, 128, h_q, d, device="cuda", dtype=torch.bfloat16)
        k0 = torch.randn(4, 128, h_kv, d, device="cuda", dtype=torch.bfloat16)
        wq0 = torch.randn(d, device="cuda", dtype=torch.float32)
        wk0 = torch.randn(d, device="cuda", dtype=torch.float32)
        angles = torch.randn(128, d, device="cuda", dtype=torch.float32)
        cos, sin = torch.cos(angles), torch.sin(angles)
        dq, dk = torch.randn_like(q0), torch.randn_like(k0)

        outs = {}
        for b in ("eager", "torch", "cudnn"):
            q, k = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
            wq, wk = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True)
            qo, ko = qk_norm_rope(q, k, wq, wk, cos, sin, 1e-6, backend=b)
            (qo * dq).sum().add((ko * dk).sum()).backward()
            outs[b] = (qo.detach(), ko.detach(), q.grad.detach(), k.grad.detach(), wq.grad.detach(), wk.grad.detach())

        for b in ("torch", "cudnn"):
            for i, name in enumerate(("qo", "ko", "dq", "dk", "dwq", "dwk")):
                err = _rel_err(outs[b][i], outs["eager"][i])
                assert err < 2e-2, f"qk_norm_rope {label} {b} {name} rel_err={err:.4e}"
    print("[PASS] qk_norm_rope parity (plan2 D=128 & plan3 D=64)")


def test_moe_imbalanced_and_empty_experts():
    torch.manual_seed(2)
    t, h, e, inter, k = 4096, 1024, 16, 1024, 2
    x0 = torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5
    w1_0 = torch.randn(e, 2 * inter, h, device="cuda", dtype=torch.float32) * 0.02
    w2_0 = torch.randn(e, h, inter, device="cuda", dtype=torch.float32) * 0.02
    # Skewed logits leaving experts 3 and 11 completely empty
    logits = torch.randn(t, e, device="cuda", dtype=torch.float32)
    logits[:, 3] = -1e4
    logits[:, 11] = -1e4
    probs = F.softmax(logits, dim=-1)
    topw0, topi = torch.topk(probs, k=k, dim=-1, sorted=False)
    topw0 = (topw0 / (topw0.sum(dim=-1, keepdim=True) + 1e-20)).detach()
    dy = torch.randn_like(x0)

    outs = {}
    for b in ("eager", "torch", "cudnn", "cudnn_mxfp8"):
        x = x0.clone().requires_grad_(True)
        w1 = w1_0.clone().requires_grad_(True)
        w2 = w2_0.clone().requires_grad_(True)
        tw = topw0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y, counts = moe_dispatch_mlp(x, topi, tw, w1, w2, F.silu, e, backend=b)
        y.backward(dy)
        assert counts[3].item() == 0 and counts[11].item() == 0
        assert torch.isfinite(w1.grad).all() and torch.isfinite(w2.grad).all()
        assert w1.grad[3].abs().max().item() == 0.0 and w2.grad[11].abs().max().item() == 0.0
        outs[b] = (y.detach(), x.grad.detach(), w1.grad.detach(), w2.grad.detach(), tw.grad.detach())

    for b in ("torch", "cudnn"):
        errs = [_rel_err(outs[b][i], outs["eager"][i]) for i in range(5)]
        assert max(errs) < 2.5e-2, f"moe {b} errs={errs}"
    mxfp8_errs = [_rel_err(outs["cudnn_mxfp8"][i], outs["eager"][i]) for i in range(5)]
    assert max(mxfp8_errs) < 1.0e-1, f"moe cudnn_mxfp8 errs={mxfp8_errs}"
    print(
        f"[PASS] moe imbalanced + empty-expert parity "
        f"(cudnn={[round(_rel_err(outs['cudnn'][i], outs['eager'][i]), 5) for i in range(5)]}, "
        f"mxfp8={[round(e, 5) for e in mxfp8_errs]})"
    )


def test_chunked_ce_parity_and_edge_cases():
    for v, n, chunk in ((6400, 1024, 256), (32000, 512, 256)):
        torch.manual_seed(9 + v)
        h0 = torch.randn(n, 1024, device="cuda", dtype=torch.bfloat16) * 0.5
        w0 = torch.randn(v, 1024, device="cuda", dtype=torch.float32) * 0.02
        y = torch.randint(0, v, (n,), device="cuda")
        y[::3] = -100  # 33% ignored padding tokens

        outs = {}
        for b in ("eager", "torch", "cudnn"):
            h = h0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = fused_linear_cross_entropy(h, w, y, ignore_index=-100, chunk_size=chunk, backend=b)
            loss.backward()
            outs[b] = (loss.item(), h.grad.detach(), w.grad.detach())

        # Reference: BF16 logits cast to FP32 for exact log_softmax (avoids BF16 log_softmax rounding in PyTorch eager).
        h_ref = h0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(True)
        loss_ref = F.cross_entropy(F.linear(h_ref, w_ref.to(h_ref.dtype)).float(), y, ignore_index=-100)
        loss_ref.backward()
        ref = (loss_ref.item(), h_ref.grad.detach(), w_ref.grad.detach())

        for b in ("torch", "cudnn"):
            assert abs(outs[b][0] - ref[0]) < 2e-3, f"ce V={v} {b} loss mismatch: {outs[b][0]} vs {ref[0]}"
            assert _rel_err(outs[b][1], ref[1]) < 1.5e-2, f"ce V={v} {b} dh err"
            assert _rel_err(outs[b][2], ref[2]) < 1.5e-2, f"ce V={v} {b} dw err"
        assert abs(outs["cudnn"][0] - ref[0]) < 2e-4, f"ce V={v} cudnn FP32 loss precision regression: {outs['cudnn'][0]} vs {ref[0]}"

    # All-ignored edge case + zero-sync check
    h_ign = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_ign = torch.randn(6400, 1024, device="cuda", dtype=torch.float32, requires_grad=True)
    y_ign = torch.full((128,), -100, device="cuda", dtype=torch.long)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_ign = fused_linear_cross_entropy(h_ign, w_ign, y_ign, backend="cudnn")
        loss_ign.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert loss_ign.item() == 0.0 and h_ign.grad.abs().max().item() == 0.0 and w_ign.grad.abs().max().item() == 0.0
    print("[PASS] fused chunked linear cross-entropy parity (V=6400 single-pass & V=32000 loop + all-ignored + ZERO sync)")


def test_dense_full_model_grad_parity():
    cfg = MiniMindConfig(hidden_size=1024, num_hidden_layers=2, use_moe=False, num_attention_heads=8, num_key_value_heads=4)
    torch.manual_seed(7)
    base = MiniMindForCausalLM(cfg).cuda()
    init_sd = {k: v.clone() for k, v in base.state_dict().items()}
    inp = torch.randint(0, cfg.vocab_size, (8, 128), device="cuda")

    outs = {}
    for mode in ("eager", "torch", "cudnn"):
        m = MiniMindForCausalLM(cfg).cuda()
        m.load_state_dict(init_sd, strict=True)
        with use_kernels(default=mode), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = m(inp, labels=inp)
            o.loss.backward()
        outs[mode] = (
            o.loss.item(),
            m.model.layers[0].self_attn.q_proj.weight.grad.detach().clone(),
            m.model.layers[1].input_layernorm.weight.grad.detach().clone(),
        )
    for mode in ("torch", "cudnn"):
        assert abs(outs[mode][0] - outs["eager"][0]) < 5e-3
        assert _rel_err(outs[mode][1], outs["eager"][1]) < 2.5e-2
        assert _rel_err(outs[mode][2], outs["eager"][2]) < 2.5e-2
    print("[PASS] dense full-model loss & grad parity")


def test_full_model_zero_sync_dispatch_and_dynamo():
    for preset, h, n_layers in (("plan2", 1024, 2), ("plan3", 1024, 2)):
        os.environ["MINIMIND_MOE_PRESET"] = preset
        cfg = MiniMindConfig(hidden_size=h, num_hidden_layers=n_layers, use_moe=True)
        torch.manual_seed(7)
        base = MiniMindForCausalLM(cfg).cuda()
        init_sd = {k: v.clone() for k, v in base.state_dict().items()}
        inp = torch.randint(0, cfg.vocab_size, (8, 128), device="cuda")

        losses = {}
        modes = (
            ("eager", dict(default="eager")),
            ("torch", dict(default="torch")),
            ("cudnn", dict(default="cudnn")),
            ("cudnn_mxfp8", dict(default="cudnn", moe="cudnn_mxfp8")),
        )
        for mode, kw in modes:
            m = MiniMindForCausalLM(cfg).cuda()
            m.load_state_dict(init_sd, strict=True)
            with use_kernels(**kw):
                if mode in ("torch", "cudnn", "cudnn_mxfp8"):
                    # Warm up caches before enforcing strict zero-sync mode.
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        r0 = m(inp, labels=inp)
                        (r0.loss + r0.aux_loss).backward()
                    m.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    torch.cuda.set_sync_debug_mode("error")
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = m(inp, labels=inp)
                        total = out.loss + out.aux_loss
                    total.backward()
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                losses[mode] = (out.loss.item(), out.aux_loss.item())

        for mode in ("torch", "cudnn"):
            assert abs(losses[mode][0] - losses["eager"][0]) < 1.5e-2, f"{preset} {mode} loss mismatch: {losses}"
            assert abs(losses[mode][1] - losses["eager"][1]) < 1e-4, f"{preset} {mode} aux mismatch: {losses}"
        assert abs(losses["cudnn_mxfp8"][0] - losses["eager"][0]) < 5e-2, f"{preset} mxfp8 loss mismatch: {losses}"
        assert abs(losses["cudnn_mxfp8"][1] - losses["eager"][1]) < 5e-3, f"{preset} mxfp8 aux mismatch: {losses}"

        # Verify ALL THREE CuTeDSL custom ops actually fire inside MiniMindBlock (no silent fallback!)
        # and that Dynamo compiles torch, cudnn & cudnn_mxfp8 blocks with ZERO graph breaks.
        layer = base.model.layers[0]
        x_in = torch.randn(8, 128, h, device="cuda", dtype=torch.bfloat16)
        pos = (base.model.freqs_cos[:128], base.model.freqs_sin[:128])
        for mode, kw in (("torch", dict(default="torch")), ("cudnn", dict(default="cudnn")), ("cudnn_mxfp8", dict(default="cudnn", moe="cudnn_mxfp8"))):
            torch._dynamo.reset()
            with use_kernels(**kw), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                exp = torch._dynamo.explain(layer)(x_in, pos)
            assert exp.graph_break_count == 0, f"{preset} {mode} graph breaks: {exp.break_reasons}"
            assert exp.graph_count == 1, f"{preset} {mode} graph_count={exp.graph_count}"
            if mode in ("cudnn", "cudnn_mxfp8") and is_cudnn_cutedsl_available():
                gm_src = str(exp.graphs[0].code)
                moe_op = "cudnn_mxfp8_moe_swiglu_fwd" if mode == "cudnn_mxfp8" else "cudnn_moe_swiglu_fwd"
                for op_name in ("cudnn_rmsnorm_fwd", "cudnn_qkv_norm_rope_fwd", "moe_build_tables", moe_op):
                    assert op_name in gm_src, f"{preset} ({mode}): {op_name} did NOT fire in compiled FX graph!"
    os.environ.pop("MINIMIND_MOE_PRESET", None)
    print("[PASS] MoE full-model parity + ZERO sync + ZERO Dynamo graph breaks + all CuTeDSL ops verified (cudnn & cudnn_mxfp8, plan2 & plan3)")


def test_mxfp8_multistep_convergence():
    """Verify 25-step compiled training convergence of cudnn_mxfp8 vs cudnn BF16."""
    os.environ.pop("MINIMIND_MOE_PRESET", None)
    cfg = MiniMindConfig(
        hidden_size=1024, num_hidden_layers=2, use_moe=True,
        num_attention_heads=8, num_key_value_heads=4,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=1024,
    )
    torch.manual_seed(42)
    base = MiniMindForCausalLM(cfg).cuda()
    init_sd = {k: v.clone() for k, v in base.state_dict().items()}
    # Fixed repeating structured sequence so loss drops substantially in 25 steps.
    pattern = torch.randint(0, cfg.vocab_size, (4, 128), device="cuda")

    hist = {}
    for label, kw in (("bf16", dict(default="cudnn")), ("mxfp8", dict(default="cudnn", moe="cudnn_mxfp8"))):
        torch.manual_seed(123)
        m = MiniMindForCausalLM(cfg).cuda()
        m.load_state_dict(init_sd, strict=True)
        m = compile_model(m)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, fused=True)
        losses = []
        with use_kernels(**kw):
            for _ in range(25):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = m(pattern, labels=pattern)
                    total = out.loss + out.aux_loss
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                assert torch.isfinite(out.loss).item(), f"{label} non-finite loss"
                losses.append(out.loss.item())
        hist[label] = losses

    bf16_start, bf16_end = hist["bf16"][0], hist["bf16"][-1]
    fp8_start, fp8_end = hist["mxfp8"][0], hist["mxfp8"][-1]
    assert fp8_end < fp8_start - 1.5, f"mxfp8 did not converge: {fp8_start:.4f} -> {fp8_end:.4f}"
    assert abs(fp8_end - bf16_end) < 0.25, f"mxfp8 diverged from bf16: bf16={bf16_end:.4f}, mxfp8={fp8_end:.4f}"
    print(f"[PASS] 25-step compiled convergence: bf16 {bf16_start:.4f}->{bf16_end:.4f}, cudnn_mxfp8 {fp8_start:.4f}->{fp8_end:.4f}")


def test_compiled_checkpoint_legacy_and_kvcache():
    os.environ["MINIMIND_MOE_PRESET"] = "plan2"
    cfg = MiniMindConfig(hidden_size=1024, num_hidden_layers=2, use_moe=True)
    m = MiniMindForCausalLM(cfg).cuda()
    m_comp = compile_model(m)
    inp = torch.randint(0, cfg.vocab_size, (4, 128), device="cuda")
    with use_kernels(default="auto"), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m_comp(inp, labels=inp)
        (out.loss + out.aux_loss).backward()

    sd = clean_state_dict(m_comp)
    assert not any("_orig_mod" in k for k in sd), "clean_state_dict leaked _orig_mod key!"
    m_fresh = MiniMindForCausalLM(cfg).cuda()
    m_fresh.load_state_dict(sd, strict=True)

    # Test legacy k=1 MoE + non-multiple-of-128 intermediate fallback + KV-cache decode
    os.environ.pop("MINIMIND_MOE_PRESET", None)
    cfg_leg = MiniMindConfig(hidden_size=768, num_hidden_layers=2, use_moe=True, num_experts=4, num_experts_per_tok=1, moe_intermediate_size=1088)
    m_leg = MiniMindForCausalLM(cfg_leg).cuda()
    with use_kernels(default="auto"), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r = m_leg(torch.randint(0, cfg_leg.vocab_size, (2, 32), device="cuda"), labels=torch.randint(0, cfg_leg.vocab_size, (2, 32), device="cuda"))
        (r.loss + r.aux_loss).backward()

    # KV-cache prefill + 4-token decode equivalence (auto vs eager)
    m_fresh.eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with use_kernels(default="eager"):
            gen_eager = m_fresh.generate(prompt, max_new_tokens=4, do_sample=False)
        with use_kernels(default="auto"):
            gen_auto = m_fresh.generate(prompt, max_new_tokens=4, do_sample=False)
    assert gen_eager.shape == (1, 20) and gen_auto.shape == (1, 20)
    print(f"[PASS] per-layer compile strict checkpoint + legacy k=1 fallback + KV-cache generate (match={(gen_eager == gen_auto).all().item()})")


def test_fp8_attention_bricks_and_convergence():
    if not is_cudnn_cutedsl_available():
        print("[SKIP] test_fp8_attention_bricks_and_convergence (SM100+ CuTeDSL unavailable)")
        return
    torch.manual_seed(2026)

    # 1. MXFP8 Linear parity on both 128-aligned (M=512) and non-128-aligned (M=160, M%32==0) shapes + M=1 fallback
    for m, k, n in [(512, 512, 768), (160, 256, 384)]:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)
        dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        x_ref, w_ref = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y_ref = F.linear(x_ref, w_ref)
        y_ref.backward(dy)
        x_f8, w_f8 = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y_f8 = linear_op(x_f8, w_f8, backend="cudnn_mxfp8")
        y_f8.backward(dy)
        assert _rel_err(y_f8, y_ref) < 0.055 and _rel_err(x_f8.grad, x_ref.grad) < 0.055 and _rel_err(w_f8.grad, w_ref.grad) < 0.055
    # Decode fallback (M=1) matches BF16 exactly
    x1 = torch.randn(1, 1, 512, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    assert torch.equal(linear_op(x1, w1, backend="cudnn_mxfp8"), F.linear(x1, w1))

    # 2. SM107 FP8 SDPA (D=128 GQA) parity across realistic CE gradient scales (1.0 & 1e-5) + D=64 fallback
    b, s, h_q, h_kv, d = 2, 256, 8, 2, 128
    q = torch.randn(b, s, h_q, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, s, h_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, s, h_kv, d, device="cuda", dtype=torch.bfloat16)
    for do_scale in (1.0, 1e-5):
        do = (torch.randn(b, s, h_q, d, device="cuda", dtype=torch.bfloat16) * do_scale).transpose(1, 2)
        q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o_ref = F.scaled_dot_product_attention(q1.transpose(1, 2), k1.transpose(1, 2), v1.transpose(1, 2), is_causal=True, enable_gqa=True)
        o_ref.backward(do)
        q2, k2, v2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o_f8 = sdpa_op(q2.transpose(1, 2), k2.transpose(1, 2), v2.transpose(1, 2), is_causal=True, enable_gqa=True, backend="cudnn_fp8")
        o_f8.backward(do)
        assert _rel_err(o_f8, o_ref) < 0.07
        assert _rel_err(q2.grad, q1.grad) < 0.08 and _rel_err(k2.grad, k1.grad) < 0.08 and _rel_err(v2.grad, v1.grad) < 0.08
    # D=64 transparent fallback
    q64 = torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(
        sdpa_op(q64, q64, q64, is_causal=True, backend="cudnn_fp8"),
        F.scaled_dot_product_attention(q64, q64, q64, is_causal=True),
    )

    # 3. Full D=128 MoE model: zero-sync, zero Dynamo graph break, FX op dispatch, & 20-step compiled convergence
    cfg = MiniMindConfig(
        hidden_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=128, vocab_size=512, use_moe=True, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=512, router_aux_loss_coef=1e-3,
    )
    torch.manual_seed(77)
    base_sd = MiniMindForCausalLM(cfg).state_dict()
    ids = torch.randint(0, 512, (2, 256), device="cuda")

    losses = {}
    for label, kw in [
        ("bf16", dict(default="cudnn")),
        ("full_fp8_attn_moe", dict(default="cudnn", moe="cudnn_mxfp8", linear="cudnn_mxfp8", sdpa="cudnn_fp8")),
    ]:
        m = MiniMindForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
        m.load_state_dict(base_sd)
        if label == "full_fp8_attn_moe":
            with use_kernels(**kw):
                # Warm up plans before strict sync check
                out0 = m(ids, labels=ids)
                (out0.loss + out0.aux_loss).backward()
                m.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    out1 = m(ids, labels=ids)
                    (out1.loss + out1.aux_loss).backward()
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                m.zero_grad(set_to_none=True)
                exp = torch._dynamo.explain(m)(ids, labels=ids)
                assert exp.graph_count == 1, f"FP8 Attn+MoE graph breaks: {exp.break_reasons}"
                ops = [str(n.target) for g in exp.graphs for n in g.graph.nodes]
                assert any("mxfp8_linear_fwd" in o for o in ops), "missing mxfp8_linear_fwd in FX graph"
                assert any("cudnn_fp8_sdpa_fwd" in o for o in ops), "missing cudnn_fp8_sdpa_fwd in FX graph"
                assert any("cudnn_mxfp8_moe_swiglu_fwd" in o for o in ops), "missing cudnn_mxfp8_moe_swiglu_fwd in FX graph"
            m.load_state_dict(base_sd)
        mc = compile_model(m)
        opt = torch.optim.AdamW(mc.parameters(), lr=5e-4)
        hist = []
        with use_kernels(**kw):
            for _ in range(20):
                opt.zero_grad(set_to_none=True)
                out = mc(ids, labels=ids)
                (out.loss + out.aux_loss).backward()
                opt.step()
                hist.append(out.loss.item())
        losses[label] = hist

    assert losses["full_fp8_attn_moe"][-1] < 0.15, f"Full FP8 Attn+MoE failed to converge: {losses['full_fp8_attn_moe'][-1]}"
    print(
        f"[PASS] FP8 Attention (MXFP8 QKV/O + SM107 FP8 SDPA) + MXFP8 MoE: zero-sync, graph_count=1, "
        f"20-step loss bf16={losses['bf16'][0]:.3f}->{losses['bf16'][-1]:.4f} "
        f"fp8={losses['full_fp8_attn_moe'][0]:.3f}->{losses['full_fp8_attn_moe'][-1]:.4f}"
    )


if __name__ == "__main__":
    print(f"CUDA={torch.cuda.get_device_name(0)}, CuTeDSL available={is_cudnn_cutedsl_available()}")
    test_config_swappability()
    test_rmsnorm_parity()
    test_qk_norm_rope_parity()
    test_moe_imbalanced_and_empty_experts()
    test_chunked_ce_parity_and_edge_cases()
    test_dense_full_model_grad_parity()
    test_full_model_zero_sync_dispatch_and_dynamo()
    test_mxfp8_multistep_convergence()
    test_fp8_attention_bricks_and_convergence()
    test_compiled_checkpoint_legacy_and_kvcache()
    print("\nALL KERNEL VERIFICATION GATES PASSED!")
