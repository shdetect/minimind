"""Automated verification gates for Math & Code RLVR (verifiers, dataset, Dr.GRPO, V2 MoE rollout)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset.lm_dataset import RLVRDataset, rlvr_collate_fn
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rlvr_verifiers import (
    compute_rlvr_rewards,
    extract_boxed,
    extract_python_code,
    extract_thinking_and_answer,
    math_equal,
    verify_code_answer,
    verify_math_answer,
)
from trainer.rollout_engine import TorchRolloutEngine
from trainer.train_grpo import compute_grpo_loss
from trainer.trainer_utils import (
    build_optimizer,
    clean_state_dict,
    compile_model,
    update_moe_router_bias,
)


def test_math_verifier():
    # Nested boxed extraction & normalization
    assert extract_boxed(r"Step 1 \boxed{3} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert math_equal(r"\frac{2}{4}", "0.5")
    assert math_equal(r"\dfrac{3}{2}", "1.5")
    assert math_equal("1,234", "1234")
    assert math_equal("$42.00", "42")
    assert math_equal("x = -7", "-7")
    assert math_equal(r"\sqrt{16}", "4")
    assert math_equal("50%", "0.5")
    assert math_equal("2*x + 2*x", "4*x")
    assert not math_equal("41", "42")
    assert not math_equal("", "42")

    # End-to-end prompt/thinking/answer extraction (MiniMind open_thinking=True & False)
    prompt_think = "<|im_start|>user\nWhat is 12*12?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    prompt_direct = "<|im_start|>user\nWhat is 12*12?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    s, fmt = verify_math_answer("12*12 = 144</think>\nTherefore the answer is \\boxed{144}.", "#### 144", prompt=prompt_think)
    assert s == 1.0 and fmt is True
    # Unclosed </think> yields format_ok=False and 0.0 (answer never emitted)
    s, fmt = verify_math_answer("12*12 = 144, still thinking...", "144", prompt=prompt_think)
    assert s == 0.0 and fmt is False
    # Wrong answer with valid format
    s, fmt = verify_math_answer("oops</think>\n\\boxed{145}", "144", prompt=prompt_think)
    assert s == 0.0 and fmt is True
    # Chinese cue & GSM8K direct answer without think tags
    s, fmt = verify_math_answer("计算得结果，答案是：144。", "144", prompt=prompt_direct)
    assert s == 1.0 and fmt is True
    # Multiple </think> tags fail format hygiene
    _, _, fmt_dup = extract_thinking_and_answer("a</think>b</think>144", prompt=prompt_think)
    assert fmt_dup is False
    print("[PASS] test_math_verifier")


def test_code_verifier_and_sandbox():
    prompt_think = "<|im_start|>user\nWrite add(a,b)<|im_end|>\n<|im_start|>assistant\n<think>\n"
    tests = ["assert add(1, 2) == 3", "assert add(-5, 5) == 0", "assert add(10, 20) == 30"]

    good = "Simple sum</think>\nHere is the solution:\n```python\ndef add(a, b):\n    return a + b\n```"
    s, fmt, to = verify_code_answer(good, tests, prompt=prompt_think, timeout=3.0)
    assert s == 1.0 and fmt is True and to is False

    # Partial pass: binary=0.0, partial_credit=1/3
    partial = "Try</think>\n```python\ndef add(a, b):\n    return 3\n```"
    s_bin, _, _ = verify_code_answer(partial, tests, prompt=prompt_think, timeout=3.0, partial_credit=False)
    s_part, _, _ = verify_code_answer(partial, tests, prompt=prompt_think, timeout=3.0, partial_credit=True)
    assert s_bin == 0.0 and abs(s_part - 1.0 / 3.0) < 1e-6

    # Syntax error fails gracefully
    bad_syntax = "oops</think>\n```python\ndef add(a, b) return a + b\n```"
    s, _, to = verify_code_answer(bad_syntax, tests, prompt=prompt_think, timeout=3.0)
    assert s == 0.0 and to is False

    # Infinite loop is killed cleanly within timeout
    t0 = time.perf_counter()
    inf_loop = "loop</think>\n```python\ndef add(a, b):\n    while True:\n        pass\n```"
    s, _, to = verify_code_answer(inf_loop, tests, prompt=prompt_think, timeout=1.0)
    dt = time.perf_counter() - t0
    assert s == 0.0 and to is True and dt < 3.0, f"Timeout guard failed: s={s}, to={to}, dt={dt:.2f}s"

    # HumanEval-style check(candidate) + entry_point
    he_test = "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n"
    he_resp = "sum list</think>\n```python\ndef sum_list(xs):\n    return sum(xs)\n```"
    s, fmt, to = verify_code_answer(he_resp, he_test, entry_point="sum_list", prompt=prompt_think, timeout=3.0)
    assert s == 1.0 and fmt is True and to is False

    # Candidate printing noisy stdout still parses final JSON result cleanly
    noisy = "ok</think>\n```python\nprint('debug output')\ndef add(a, b):\n    return a + b\n```"
    s, _, to = verify_code_answer(noisy, tests, prompt=prompt_think, timeout=3.0)
    assert s == 1.0 and to is False

    # Batch parallel dispatch mixing math and code
    prompts = [prompt_think, prompt_think]
    responses = [
        "ok</think>\n\\boxed{42}",
        "bad</think>\n\\boxed{41}",
        good,
        partial,
    ]
    rewards, metrics = compute_rlvr_rewards(
        prompts=prompts,
        responses=responses,
        answers=["42", ""],
        tests_list=[None, tests],
        task_types=["math", "code"],
        num_generations=2,
        format_reward=0.1,
        code_timeout=2.0,
        max_workers=4,
    )
    assert [round(r, 4) for r in rewards] == [1.1, 0.1, 1.1, 0.1]
    assert abs(metrics["acc"] - 0.5) < 1e-6
    assert abs(metrics["math_acc"] - 0.5) < 1e-6
    assert abs(metrics["code_acc"] - 0.5) < 1e-6
    assert abs(metrics["format_ok"] - 1.0) < 1e-6
    assert extract_python_code("no code here") == ""
    print("[PASS] test_code_verifier_and_sandbox")


def test_rlvr_dataset_and_collate():
    tok = AutoTokenizer.from_pretrained(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model")))
    rows = [
        {"prompt": "What is 3 + 5?", "answer": "8", "task_type": "math"},
        {
            "conversations": [
                {"role": "user", "content": "Write double(x)."},
                {"role": "assistant", "content": "unused"},
            ],
            "tests": ["assert double(2) == 4", "assert double(-1) == -2"],
            "entry_point": "double",
        },
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        path = f.name
    try:
        ds = RLVRDataset(path, tok, max_length=256, thinking_ratio=1.0)
        assert len(ds) == 2
        batch = rlvr_collate_fn([ds[0], ds[1]])
        assert batch["task_type"] == ["math", "code"]
        assert batch["answer"] == ["8", ""]
        assert batch["tests"][0] is None and len(batch["tests"][1]) == 2
        assert batch["entry_point"] == [None, "double"]
        assert "<think>" in batch["prompt"][0] and "<think>" in batch["prompt"][1]
        assert "unused" not in batch["prompt"][1]
    finally:
        os.unlink(path)
    print("[PASS] test_rlvr_dataset_and_collate")


def test_dr_grpo_unbiased_loss():
    torch.manual_seed(0)
    # 1. Verify Dr.GRPO eliminates length bias: identical per-token grad regardless of completion length.
    old_lp = torch.full((2, 16), -1.0)
    lp = old_lp.clone().requires_grad_(True)
    rewards = torch.tensor([1.0, 0.0])  # mean = 0.5 -> adv = [+0.5, -0.5]
    mask = torch.zeros((2, 16), dtype=torch.int32)
    mask[0, :4] = 1   # short correct response (4 tokens)
    mask[1, :16] = 1  # long wrong response (16 tokens)

    loss_dr, adv_dr, kl_val, zero_frac = compute_grpo_loss(
        lp, old_lp, None, rewards, mask, num_generations=2,
        loss_type="dr_grpo", epsilon=0.2, beta=0.0, max_gen_len=16,
    )
    assert kl_val == 0.0 and zero_frac == 0.0
    assert torch.allclose(adv_dr, torch.tensor([0.5, -0.5]))
    loss_dr.backward()
    # Every active token in row 0 (+0.5) and row 1 (-0.5) has equal magnitude gradient (1/(2*16) * 0.5).
    expected_mag = 0.5 / (2.0 * 16.0)
    assert torch.allclose(lp.grad[0, :4].abs(), torch.full((4,), expected_mag), atol=1e-6)
    assert torch.allclose(lp.grad[1, :16].abs(), torch.full((16,), expected_mag), atol=1e-6)
    assert torch.all(lp.grad[0, 4:] == 0.0)

    # Contrast: standard GRPO divides row 1 by 16 vs row 0 by 4 (4x weaker per-token penalty on long wrong answer!)
    lp2 = old_lp.clone().requires_grad_(True)
    loss_std, _, _, _ = compute_grpo_loss(
        lp2, old_lp, None, rewards, mask, num_generations=2,
        loss_type="grpo", epsilon=0.2, beta=0.0, max_gen_len=16,
    )
    loss_std.backward()
    assert abs(lp2.grad[0, 0].abs().item() / lp2.grad[1, 0].abs().item() - 4.0) < 1e-4

    # 2. Zero-variance group yields exact 0 policy gradient when beta == 0
    lp3 = old_lp.clone().requires_grad_(True)
    loss_z, adv_z, _, zf = compute_grpo_loss(
        lp3, old_lp, None, torch.tensor([1.0, 1.0]), mask, num_generations=2,
        loss_type="dr_grpo", beta=0.0, max_gen_len=16,
    )
    loss_z.backward()
    assert zf == 1.0 and torch.all(adv_z == 0.0) and torch.all(lp3.grad == 0.0)

    # 3. active_group_norm prevents dead groups from diluting active-group gradient, and KL_ref is non-negative k3
    old4 = torch.full((4, 8), -1.0)
    ref4 = torch.full((4, 8), -1.2)
    mask4 = torch.ones((4, 8), dtype=torch.int32)
    rew4 = torch.tensor([1.0, 0.0, 0.0, 0.0])  # group 0 active, group 1 dead -> zero_adv_frac=0.5
    lp_a = old4.clone().requires_grad_(True)
    loss_a, _, kl_a, zf_a = compute_grpo_loss(
        lp_a, old4, ref4, rew4, mask4, num_generations=2,
        loss_type="dr_grpo", beta=0.05, max_gen_len=8, active_group_norm=True,
    )
    lp_b = old4.clone().requires_grad_(True)
    loss_b, _, kl_b, _ = compute_grpo_loss(
        lp_b, old4, ref4, rew4, mask4, num_generations=2,
        loss_type="dr_grpo", beta=0.05, max_gen_len=8, active_group_norm=False,
    )
    loss_a.backward(); loss_b.backward()
    assert abs(zf_a - 0.5) < 1e-6 and kl_a > 0.0 and abs(kl_a - kl_b) < 1e-6
    assert abs(lp_a.grad[0, 0].item() / lp_b.grad[0, 0].item() - 2.0) < 1e-4
    print("[PASS] test_dr_grpo_unbiased_loss")


def test_rollout_and_v2_moe_rlvr_step():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model")))
    cfg = MiniMindConfig(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=len(tok),
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        num_shared_experts=1,
        aux_loss_free=True,
        router_bias_update_speed=1e-2,
    )
    model = MiniMindForCausalLM(cfg).to(device)
    if device.type == "cuda":
        model = compile_model(model)
    opt = build_optimizer(model, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    rollout = TorchRolloutEngine(model, tok, device=str(device), autocast_ctx=ctx if device.type == "cuda" else None)

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}],
        tokenize=False, open_thinking=True, add_generation_prompt=True,
    )
    enc = tok([prompt], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(device)

    model.train()
    rr = rollout.rollout(enc["input_ids"], enc["attention_mask"], num_generations=2, max_new_tokens=16, temperature=0.9)
    assert model.training is True, "TorchRolloutEngine must restore model.train() after rollout!"
    assert rr.output_ids.shape[0] == 2 and rr.completion_ids.shape == (2, 16)
    assert rr.per_token_logps.shape == (2, 16) and torch.isfinite(rr.per_token_logps).all()

    full_mask = (rr.output_ids != tok.pad_token_id).long()
    logp_pos = rr.prompt_lens.to(device).unsqueeze(1) - 1 + torch.arange(16, device=device).unsqueeze(0)
    full_mask.scatter_(1, logp_pos + 1, rr.completion_mask.to(device, dtype=full_mask.dtype))

    rewards = torch.tensor([1.0, 0.0], device=device)
    with (torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.enable_grad()):
        res = model(rr.output_ids, attention_mask=full_mask)
        per_tok_lp = torch.nn.functional.log_softmax(res.logits[:, :-1, :], dim=-1).gather(
            2, rr.output_ids[:, 1:].unsqueeze(-1)
        ).squeeze(-1).gather(1, logp_pos)
        loss, _, _, _ = compute_grpo_loss(
            per_tok_lp, rr.per_token_logps.to(device).detach(), None,
            rewards, rr.completion_mask.to(device), num_generations=2,
            loss_type="dr_grpo", beta=0.0, max_gen_len=16,
        )
        total_loss = loss + res.aux_loss

    total_loss.backward()
    opt.step()
    update_moe_router_bias(model)
    opt.zero_grad(set_to_none=True)

    # Verify clean_state_dict reloads strict=True without _orig_mod keys
    sd = clean_state_dict(model)
    assert not any("_orig_mod" in k for k in sd)
    reloaded = MiniMindForCausalLM(cfg).to(device)
    reloaded.load_state_dict(sd, strict=True)
    assert all(torch.isfinite(p).all() for p in reloaded.parameters())
    print(f"[PASS] test_rollout_and_v2_moe_rlvr_step (device={device})")


if __name__ == "__main__":
    test_math_verifier()
    test_code_verifier_and_sandbox()
    test_rlvr_dataset_and_collate()
    test_dr_grpo_unbiased_loss()
    test_rollout_and_v2_moe_rlvr_step()
    print("ALL RLVR + GRPO TESTS PASSED")
