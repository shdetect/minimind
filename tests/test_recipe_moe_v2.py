"""Automated gates for Training Recipe fixes + MoE V2 (Shared Expert, Aux-Loss-Free, MTP, Intra-Doc Mask)."""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F

from dataset.lm_dataset import PackedPretrainDataset
from model.kernels import is_cudnn_cutedsl_available, use_kernels
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
from trainer.trainer_utils import (
    build_optimizer,
    clean_state_dict,
    compile_model,
    get_lr,
    update_moe_router_bias,
)


def _make_cfg(**overrides) -> MiniMindConfig:
    base = dict(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        use_moe=True,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        dropout=0.0,
    )
    base.update(overrides)
    return MiniMindConfig(**base)


def test_optimizer_param_groups():
    for tie in (True, False):
        cfg = _make_cfg(tie_word_embeddings=tie, num_shared_experts=1, aux_loss_free=True, num_mtp_layers=1)
        model = MiniMindForCausalLM(cfg)
        opt = build_optimizer(model, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=False)
        assert len(opt.param_groups) == 2
        decay_set = {id(p) for p in opt.param_groups[0]["params"]}
        nodecay_set = {id(p) for p in opt.param_groups[1]["params"]}
        assert opt.param_groups[0]["weight_decay"] == 0.1
        assert opt.param_groups[1]["weight_decay"] == 0.0
        assert opt.param_groups[0]["betas"] == (0.9, 0.95)
        assert decay_set.isdisjoint(nodecay_set)
        all_req = {id(p) for p in model.parameters() if p.requires_grad}
        assert decay_set | nodecay_set == all_req
        for name, p in model.named_parameters():
            if p.ndim < 2 or name.endswith(("embed_tokens.weight", "lm_head.weight")):
                assert id(p) in nodecay_set, f"{name} should NOT receive weight decay"
            else:
                assert id(p) in decay_set, f"{name} SHOULD receive weight decay"
    print("[PASS] test_optimizer_param_groups")


def test_lr_schedules():
    # Legacy cosine backward compatibility (exact match)
    for step in (1, 10, 50, 100):
        lr_new = get_lr(step, 100, 5e-4, warmup_ratio=0.0)
        angle = math.pi * step / 100
        lr_old = 5e-4 * (0.1 + 0.45 * (1 + math.cos(angle)))
        assert abs(lr_new - lr_old) < 1e-12
    # WSD: linear warmup -> flat plateau -> cosine decay to 0.0
    lr = 1e-3
    assert abs(get_lr(1, 100, lr, warmup_ratio=0.05, schedule="wsd", decay_ratio=0.15) - lr * 0.2) < 1e-12
    assert abs(get_lr(5, 100, lr, warmup_ratio=0.05, schedule="wsd", decay_ratio=0.15) - lr) < 1e-12
    for step in (6, 40, 85):
        assert abs(get_lr(step, 100, lr, warmup_ratio=0.05, schedule="wsd", decay_ratio=0.15) - lr) < 1e-12
    mid_decay = get_lr(92, 100, lr, warmup_ratio=0.05, schedule="wsd", decay_ratio=0.15)
    assert 0.0 < mid_decay < lr
    assert abs(get_lr(100, 100, lr, warmup_ratio=0.05, schedule="wsd", decay_ratio=0.15) - 0.0) < 1e-12
    # Edge case: warmup + decay > total_steps stays finite and valid
    for step in range(1, 11):
        val = get_lr(step, 10, lr, warmup_ratio=0.6, schedule="wsd", decay_ratio=0.6)
        assert math.isfinite(val) and 0.0 <= val <= lr + 1e-12
    print("[PASS] test_lr_schedules")


def test_shared_expert_and_compat():
    torch.manual_seed(0)
    cfg0 = _make_cfg(num_shared_experts=0)
    m0 = MiniMindForCausalLM(cfg0)
    assert not any("shared_expert" in k for k in m0.state_dict())

    cfg1 = _make_cfg(num_shared_experts=1)
    m1 = MiniMindForCausalLM(cfg1)
    assert any("shared_expert.gate_proj.weight" in k for k in m1.state_dict())
    # Exact additive decomposition check
    mlp = m1.model.layers[0].mlp
    x = torch.randn(2, 16, cfg1.hidden_size)
    with torch.no_grad():
        y_full = mlp(x)
        y_shared = mlp.shared_expert(x)
        saved_se = mlp.shared_expert
        mlp.shared_expert = None
        y_routed = mlp(x)
        mlp.shared_expert = saved_se
    assert torch.allclose(y_full, y_routed + y_shared, atol=1e-5, rtol=1e-5)

    # Backward gradient flow through shared expert + routed experts
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = m1.to(device)
    ids = torch.randint(3, cfg1.vocab_size, (2, 32), device=device)
    out = m1(ids, labels=ids)
    (out.loss + out.aux_loss).backward()
    for n, p in m1.named_parameters():
        if "shared_expert" in n:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    print("[PASS] test_shared_expert_and_compat")


def test_aux_loss_free_routing_and_bias_update():
    # Verify preset does not override router_aux_loss_coef=0 when aux_loss_free=True
    old_preset = os.environ.get("MINIMIND_MOE_PRESET")
    os.environ["MINIMIND_MOE_PRESET"] = "plan2"
    try:
        cfg_p = MiniMindConfig(hidden_size=256, num_hidden_layers=2, use_moe=True, aux_loss_free=True)
        assert cfg_p.router_aux_loss_coef == 0.0
        assert cfg_p.router_scoring_func == "sigmoid"
    finally:
        if old_preset is None:
            os.environ.pop("MINIMIND_MOE_PRESET", None)
        else:
            os.environ["MINIMIND_MOE_PRESET"] = old_preset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    cfg = _make_cfg(aux_loss_free=True, router_bias_update_speed=0.05)
    model = MiniMindForCausalLM(cfg).to(device).train()

    # Artificially skew router so expert 0 gets nearly all tokens initially
    mlp0 = model.model.layers[0].mlp
    with torch.no_grad():
        mlp0.gate.weight.zero_()
        mlp0.gate.weight[0].fill_(2.0)

    # Verify bias changes selection WITHOUT polluting gating weights:
    # Make expert 3 strongly preferred via bias, verify its weight still uses raw sigmoid(0) = 0.5!
    x = torch.ones(1, 4, cfg.hidden_size, device=device) * 0.01
    with torch.no_grad():
        mlp0.e_score_correction_bias.zero_()
        mlp0.e_score_correction_bias[3] = 10.0
        mlp0.e_score_correction_bias[5] = 10.0
        logits = mlp0.gate(x.view(-1, cfg.hidden_size)).float()
        scores = torch.sigmoid(logits)
        # Raw scores for experts 3 & 5 are both sigmoid(0)=0.5 -> normalized weights MUST be 0.5, 0.5
        # Verify by comparing against manual experts 3 & 5 average
        y_actual = mlp0(x)
        gu = mlp0.gate_up_proj
        dp = mlp0.down_proj
        def run_e(e):
            g, u = F.linear(x, gu[e]).chunk(2, dim=-1)
            return F.linear(F.silu(g) * u, dp[e])
        y_expected = 0.5 * run_e(3) + 0.5 * run_e(5)
        assert torch.allclose(y_actual, y_expected, atol=1e-5, rtol=1e-5), "Bias must NOT alter gating weights!"
        assert mlp0.aux_loss.item() == 0.0
        mlp0.e_score_correction_bias.zero_()
        mlp0._expert_load_accum.zero_()

    # Run bias-update loop on a skewed (non-degenerate) router and confirm load CV drops & bias stays zero-centered
    torch.manual_seed(99)
    with torch.no_grad():
        nn_w = torch.randn_like(mlp0.gate.weight) * 0.05
        nn_w[0] += 0.25
        nn_w[1] += 0.20
        mlp0.gate.weight.copy_(nn_w)
        mlp0.e_score_correction_bias.zero_()
    mlp0.config.router_bias_update_speed = 0.005

    def measure_cv():
        with torch.no_grad():
            mlp0._expert_load_accum.zero_()
            x_b = torch.randn(8, 32, cfg.hidden_size, device=device) + 0.5
            mlp0(x_b)
            c = mlp0._expert_load_accum.clone()
            mlp0._expert_load_accum.zero_()
            return (c.std() / c.mean().clamp(min=1e-6)).item()

    cv_before = measure_cv()
    for _ in range(80):
        x_b = torch.randn(8, 32, cfg.hidden_size, device=device) + 0.5
        with torch.no_grad():
            mlp0(x_b)
        update_moe_router_bias(model)
    cv_after = measure_cv()
    assert abs(mlp0.e_score_correction_bias.mean().item()) < 1e-5, "Bias must remain zero-centered"
    assert mlp0._expert_load_accum.sum().item() == 0.0, "Accumulator must reset after update"
    assert cv_after < cv_before * 0.4, f"Expected load CV to drop sharply: {cv_before:.3f} -> {cv_after:.3f}"

    # Checkpoint strict=True preserves e_score_correction_bias
    sd = clean_state_dict(model)
    assert "model.layers.0.mlp.e_score_correction_bias" in sd
    assert "model.layers.0.mlp._expert_load_accum" not in sd
    m_reload = MiniMindForCausalLM(cfg).to(device)
    m_reload.load_state_dict(sd, strict=True)
    assert torch.allclose(m_reload.model.layers[0].mlp.e_score_correction_bias, mlp0.e_score_correction_bias)
    print(f"[PASS] test_aux_loss_free_routing_and_bias_update (CV {cv_before:.3f} -> {cv_after:.3f})")


def test_intra_doc_mask_and_rope_reset():
    # Gold-standard test: packed [doc_A, doc_B] output on doc_B MUST equal unpacked doc_B from pos 0!
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(7)
        cfg = _make_cfg(use_moe=False)
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        model = MiniMindForCausalLM(cfg).to(device=dev, dtype=dtype).eval()

        doc_a = torch.tensor([[1, 10, 20, 30, 40, 50, 2]], device=dev)
        doc_b = torch.tensor([[1, 77, 88, 99, 111, 122, 133, 144, 2]], device=dev)
        # Pad doc_a+doc_b to length 64 with another doc_c to exercise CUDA FlexAttention tiles cleanly
        doc_c = torch.randint(3, cfg.vocab_size, (1, 48), device=dev)
        doc_c[0, 0] = 1
        packed = torch.cat([doc_a, doc_b, doc_c], dim=1)
        doc_ids = PackedPretrainDataset.compute_doc_ids(packed, bos_token_id=1)
        assert (doc_ids[0, :7] == 1).all() and (doc_ids[0, 7:16] == 2).all() and (doc_ids[0, 16:] == 3).all()

        with torch.no_grad():
            out_packed = model(packed, doc_ids=doc_ids).logits
            out_b_solo = model(doc_b).logits
        diff = (out_packed[:, 7:16] - out_b_solo).abs().max().item()
        tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
        assert diff < tol, f"[{dev}] packed doc_B != solo doc_B: max_diff={diff}"

        # Perturb doc_A completely and verify doc_B logits change by EXACTLY 0.0
        packed_pert = packed.clone()
        packed_pert[0, 1:6] = torch.tensor([201, 202, 203, 204, 205], device=dev)
        with torch.no_grad():
            out_pert = model(packed_pert, doc_ids=doc_ids).logits
        leak = (out_packed[:, 7:16] - out_pert[:, 7:16]).abs().max().item()
        assert leak == 0.0, f"[{dev}] Cross-document leakage detected: {leak}"
    print("[PASS] test_intra_doc_mask_and_rope_reset (CPU + CUDA FlexAttention, 0.0 leakage)")


def test_mtp_module_and_eval_zero_overhead():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(11)

    for depth in (1, 2):
        cfg = _make_cfg(num_mtp_layers=depth, mtp_loss_weight=0.3, num_shared_experts=1, aux_loss_free=True)
        model = MiniMindForCausalLM(cfg).to(device=device, dtype=dtype).train()

        # Packed 2-doc batch
        ids = torch.randint(3, cfg.vocab_size, (2, 32), device=device)
        ids[:, 0] = 1
        ids[:, 16] = 1
        labels = ids.clone()
        labels[ids == 1] = -100
        doc_ids = PackedPretrainDataset.compute_doc_ids(ids, bos_token_id=1)

        for ce_mode in (("eager", "torch") if device == "cuda" else ("eager",)):
            model.zero_grad(set_to_none=True)
            with use_kernels(ce=ce_mode):
                out = model(ids, labels=labels, doc_ids=doc_ids)
            assert out.mtp_loss is not None and torch.isfinite(out.mtp_loss)
            assert torch.isfinite(out.loss)
            (out.loss + out.aux_loss).backward()
            for n, p in model.named_parameters():
                if n.startswith("mtp_layers."):
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"Zero grad on {n}"

        # Eval mode: ZERO MTP execution, out.mtp_loss is None, out.loss == pure main CE loss!
        model.eval()
        with torch.no_grad():
            out_eval = model(ids, labels=labels, doc_ids=doc_ids)
            assert out_eval.mtp_loss is None
            # Compare against backbone-only model with num_mtp_layers=0
            cfg_no_mtp = _make_cfg(num_mtp_layers=0, num_shared_experts=1, aux_loss_free=True)
            m_base = MiniMindForCausalLM(cfg_no_mtp).to(device=device, dtype=dtype).eval()
            m_base.load_state_dict(
                {k: v for k, v in model.state_dict().items() if not k.startswith("mtp_layers.")}, strict=True
            )
            out_base = m_base(ids, labels=labels, doc_ids=doc_ids)
            assert torch.allclose(out_eval.loss, out_base.loss, atol=1e-4, rtol=1e-4)

            # KV-cache generate works cleanly with MTP weights present
            gen = model.generate(ids[:1, :6], max_new_tokens=4, do_sample=False, use_cache=True)
            assert gen.shape == (1, 10)

        # Short sequence edge case (S=3, depth=2 -> shift=2 has all -100 targets, must NOT NaN!)
        model.train()
        short_ids = torch.tensor([[1, 10, 20]], device=device)
        short_lbl = torch.tensor([[-100, 10, 20]], device=device)
        out_s = model(short_ids, labels=short_lbl)
        assert torch.isfinite(out_s.loss) and torch.isfinite(out_s.mtp_loss)
    print("[PASS] test_mtp_module_and_eval_zero_overhead")


def test_full_v2_compiled_mxfp8_and_zero_sync():
    if not torch.cuda.is_available():
        print("[SKIP] test_full_v2_compiled_mxfp8_and_zero_sync (no CUDA)")
        return
    torch.manual_seed(42)
    cap = torch.cuda.get_device_capability()
    use_mxfp8 = cap[0] >= 10 and is_cudnn_cutedsl_available()
    moe_be = "cudnn_mxfp8" if use_mxfp8 else "torch"
    ce_be = "cudnn"

    cfg = MiniMindConfig(
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        use_moe=True,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=512,
        num_shared_experts=1,
        aux_loss_free=True,
        router_bias_update_speed=1e-2,
        num_mtp_layers=1,
        mtp_loss_weight=0.3,
        dropout=0.0,
    )
    model = compile_model(MiniMindForCausalLM(cfg).cuda().train())
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), fused=True)

    # Fixed repeating packed batch with varying doc boundaries to test convergence & no recompiles
    torch.manual_seed(123)
    base_ids = torch.randint(3, cfg.vocab_size, (4, 128), device="cuda")
    base_ids[:, 0] = 1
    losses = []

    with use_kernels(moe=moe_be, ce=ce_be):
        # Warmup 2 steps for torch.compile + FlexAttention
        for step in range(15):
            ids = base_ids.clone()
            split = 48 + (step % 4) * 16
            ids[:, split] = 1
            labels = ids.clone()
            labels[ids == 1] = -100
            doc_ids = PackedPretrainDataset.compute_doc_ids(ids, bos_token_id=1)

            lr = get_lr(step + 1, 15, 1e-3, warmup_ratio=0.15, schedule="wsd", decay_ratio=0.2)
            for pg in opt.param_groups:
                pg["lr"] = lr

            # Enforce ZERO CPU-GPU sync on steady-state steps!
            if step == 3:
                torch.cuda.set_sync_debug_mode("error")
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(ids, labels=labels, doc_ids=doc_ids)
                    loss = out.loss + out.aux_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_moe_router_bias(model)
                opt.zero_grad(set_to_none=True)
            finally:
                if step == 3:
                    torch.cuda.set_sync_debug_mode("default")

            losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.7, f"Expected full V2 compiled convergence: {losses[0]:.3f} -> {losses[-1]:.3f}"
    # Verify clean_state_dict strips all _orig_mod keys (main + mtp_layers) and reloads strict=True
    sd = clean_state_dict(model)
    assert not any("_orig_mod" in k for k in sd)
    assert any(k.startswith("mtp_layers.0.") for k in sd)
    assert any("shared_expert.gate_proj.weight" in k for k in sd)
    assert any("e_score_correction_bias" in k for k in sd)
    fresh = MiniMindForCausalLM(cfg).cuda()
    fresh.load_state_dict(sd, strict=True)
    print(f"[PASS] test_full_v2_compiled_mxfp8_and_zero_sync (moe={moe_be}, loss {losses[0]:.3f} -> {losses[-1]:.3f})")


if __name__ == "__main__":
    test_optimizer_param_groups()
    test_lr_schedules()
    test_shared_expert_and_compat()
    test_aux_loss_free_routing_and_bias_update()
    test_intra_doc_mask_and_rope_reset()
    test_mtp_module_and_eval_zero_overhead()
    test_full_v2_compiled_mxfp8_and_zero_sync()
    print("ALL RECIPE + MOE-V2 TESTS PASSED")
