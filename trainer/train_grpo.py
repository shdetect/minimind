import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import math
import re
import gc
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from transformers import AutoTokenizer
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModel
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import RLAIFDataset, RLVRDataset, rlvr_collate_fn
from trainer.trainer_utils import (
    Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed,
    SkipBatchSampler, init_model, LMForRewardModel, rep_penalty, resolve_dtype,
    build_optimizer, clean_state_dict, compile_model, get_model_params, update_moe_router_bias,
)
from trainer.rollout_engine import create_rollout_engine
from trainer.rlvr_verifiers import compute_rlvr_rewards

warnings.filterwarnings('ignore')


def compute_grpo_loss(
    per_token_logps,
    old_per_token_logps,
    ref_per_token_logps,
    rewards,
    completion_mask,
    num_generations,
    *,
    loss_type="dr_grpo",
    epsilon=0.2,
    epsilon_high=5.0,
    clip_high=0.0,
    beta=0.0,
    max_gen_len=1024,
    active_group_norm=False,
):
    """Compute GRPO / CISPO / Dr.GRPO policy loss and return ``(policy_loss, advantages, kl_ref, zero_adv_frac)``."""
    grouped_rewards = rewards.view(-1, num_generations)  # [B, G]
    mean_r = grouped_rewards.mean(dim=1).repeat_interleave(num_generations)
    group_std = grouped_rewards.std(dim=1, unbiased=False)
    std_r = group_std.repeat_interleave(num_generations)
    active_groups = group_std >= 1e-6
    zero_adv_frac = (~active_groups).float().mean().item()

    if loss_type == "dr_grpo":
        # Dr.GRPO (Liu et al., 2025): drop std division (no difficulty bias) and normalize by a constant length scale.
        advantages = rewards - mean_r
    else:
        advantages = (rewards - mean_r) / (std_r + 1e-4)

    mask_f = completion_mask.to(per_token_logps.dtype)
    if beta > 0.0 and ref_per_token_logps is not None:
        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1.0
        kl_ref_val = (per_token_kl * mask_f).sum().item() / max(mask_f.sum().item(), 1.0)
    else:
        per_token_kl = 0.0
        kl_ref_val = 0.0

    ratio = torch.exp(per_token_logps - old_per_token_logps)
    if loss_type == "cispo":
        clamped_ratio = torch.clamp(ratio, max=epsilon_high).detach()
        per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - beta * per_token_kl)
    else:
        eps_hi = clip_high if clip_high > 0.0 else epsilon
        clipped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + eps_hi)
        per_token_loss1 = ratio * advantages.unsqueeze(1)
        per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
        per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - beta * per_token_kl)

    if loss_type == "dr_grpo":
        if active_group_norm:
            active_n = max(int(active_groups.sum().item()) * num_generations, num_generations)
            denom = float(active_n * max(int(max_gen_len), 1))
        else:
            denom = float(mask_f.size(0) * max(int(max_gen_len), 1))
        policy_loss = (per_token_loss * mask_f).sum() / denom
    else:
        policy_loss = ((per_token_loss * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)).mean()
    return policy_loss, advantages, kl_ref_val, zero_adv_frac


def calculate_rewards(prompts, responses, reward_model, batch=None):
    if args.reward_mode == "rlvr":
        answers = batch.get('answer', [''] * len(prompts)) if batch is not None else [''] * len(prompts)
        tests_list = batch.get('tests', [None] * len(prompts)) if batch is not None else [None] * len(prompts)
        task_types = batch.get('task_type', ['math'] * len(prompts)) if batch is not None else ['math'] * len(prompts)
        entry_points = batch.get('entry_point', [None] * len(prompts)) if batch is not None else [None] * len(prompts)
        reward_vals, metrics = compute_rlvr_rewards(
            prompts,
            responses,
            answers,
            tests_list,
            task_types,
            num_generations=args.num_generations,
            entry_points=entry_points,
            format_reward=args.format_reward,
            code_timeout=args.code_timeout,
            code_partial_credit=bool(args.code_partial_credit),
            max_workers=args.verifier_workers,
            rep_penalty_fn=rep_penalty if args.rep_penalty_coef > 0.0 else None,
            rep_penalty_coef=args.rep_penalty_coef,
        )
        return torch.tensor(reward_vals, dtype=torch.float32, device=args.device), metrics

    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        batch_size = len(prompts)

        for i in range(batch_size):
            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                prompt = prompts[i]

                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [{"role": role, "content": content.strip()} for role, content in matches]
                answer = response
                rewards[response_idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
                if '</think>' in response:
                    thinking_content, answer_content = response.split('</think>', 1)
                    rewards[response_idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                    rewards[response_idx] += 0.25 if response.count('</think>') == 1 else -0.25
                    answer = answer_content.strip()
                rewards[response_idx] -= rep_penalty(answer)

                score = reward_model.get_score(messages, answer)
                reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards, {}


def grpo_train_epoch(epoch, loader, iters, rollout_engine, ref_model, reward_model, start_step=0, wandb=None, use_sglang=False):
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch['prompt']  # list[str], length B
        prompt_inputs = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False,
                                  padding_side="left", add_special_tokens=False).to(args.device)
        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len:]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len:]

        rollout_result = rollout_engine.rollout(
            prompt_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            num_generations=args.num_generations,
            max_new_tokens=args.max_gen_len,
            temperature=args.temperature,
        )
        outputs = rollout_result.output_ids
        completion_ids = rollout_result.completion_ids
        completions = rollout_result.completions
        old_per_token_logps = rollout_result.per_token_logps.to(args.device).detach()
        prompt_lens = rollout_result.prompt_lens.to(args.device)
        full_mask = (outputs != tokenizer.pad_token_id).long()
        logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=args.device).unsqueeze(0)
        full_mask.scatter_(1, logp_pos + 1, rollout_result.completion_mask.to(args.device, dtype=full_mask.dtype))

        rewards, reward_metrics = calculate_rewards(prompts, completions, reward_model, batch=batch)  # [B*num_gen]
        rewards = rewards.to(args.device)

        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            for i in range(len(prompts)):
                Logger(f"[DEBUG] step={step}, sample[{i}]")
                Logger('-'*100)
                Logger(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                Logger(prompts[i])
                Logger(f"{'=' * 31} [DEBUG] sample[{i}] CONTEXT_END {'=' * 31}")
                for j in range(args.num_generations):
                    idx = i * args.num_generations + j
                    Logger(f"{'=' * 28} [DEBUG] gen[{j}] RESPONSE_BEGIN {'=' * 28}")
                    Logger(completions[idx])
                    Logger(f"{'=' * 29} [DEBUG] gen[{j}] RESPONSE_END {'=' * 29}")
                    Logger(f"[DEBUG] gen[{j}] reward={rewards[idx].item():.4f}")
                Logger('='*100)

        completion_pad_mask = rollout_result.completion_mask.to(args.device).bool()
        is_eos = (completion_ids == tokenizer.eos_token_id) & completion_pad_mask  # [B*num_gen, R]
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=args.device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = ((torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)) & completion_pad_mask).int()  # [B*num_gen, R]

        # Optional DAPO-style dynamic filtering: drop zero-variance groups before policy forward/backward.
        # Synchronize across DDP ranks so all ranks either step together or skip together (never deadlock).
        grouped_std = rewards.view(-1, args.num_generations).std(dim=1, unbiased=False)
        active_group_mask = grouped_std >= 1e-6
        zero_adv_frac = (~active_group_mask).float().mean().item()
        local_active = int(active_group_mask.sum().item())
        global_active = local_active
        if args.filter_zero_adv and dist.is_initialized():
            cnt = torch.tensor([local_active], dtype=torch.long, device=args.device)
            dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
            global_active = int(cnt.item())

        if args.filter_zero_adv and global_active == 0:
            policy_loss_val, current_aux_loss, kl_ref_val = 0.0, 0.0, 0.0
            advantages = torch.zeros_like(rewards)
            per_token_logps = ref_per_token_logps = None
        else:
            if args.filter_zero_adv:
                if local_active > 0:
                    keep = active_group_mask.repeat_interleave(args.num_generations)
                    rank_active_scale = 1.0
                else:
                    # Keep 1 dummy group with zero policy/KL weight so DDP AllReduce stays in lockstep.
                    keep = torch.zeros(rewards.size(0), dtype=torch.bool, device=args.device)
                    keep[:args.num_generations] = True
                    rank_active_scale = 0.0
                tr_outputs = outputs[keep]
                tr_full_mask = full_mask[keep]
                tr_logp_pos = logp_pos[keep]
                tr_old_logps = old_per_token_logps[keep]
                tr_rewards = rewards[keep]
                tr_comp_mask = completion_mask[keep]
            else:
                tr_outputs, tr_full_mask, tr_logp_pos = outputs, full_mask, logp_pos
                tr_old_logps, tr_rewards, tr_comp_mask = old_per_token_logps, rewards, completion_mask
                rank_active_scale = 1.0

            ref_per_token_logps = None
            if ref_model is not None and args.beta > 0.0 and rank_active_scale > 0.0:
                with torch.no_grad(), autocast_ctx:
                    ref_per_token_logps = F.log_softmax(ref_model(tr_outputs, attention_mask=tr_full_mask).logits[:, :-1, :], dim=-1).gather(2, tr_outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, tr_logp_pos)

            n_inner = max(int(args.num_inner_updates), 1)
            for inner_idx in range(n_inner):
                with autocast_ctx:
                    res = model(tr_outputs, attention_mask=tr_full_mask)
                    aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                    per_token_logps = F.log_softmax(res.logits[:, :-1, :], dim=-1).gather(2, tr_outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, tr_logp_pos)

                policy_loss, advantages, kl_ref_val, _ = compute_grpo_loss(
                    per_token_logps,
                    tr_old_logps,
                    ref_per_token_logps,
                    tr_rewards,
                    tr_comp_mask,
                    args.num_generations,
                    loss_type=args.loss_type,
                    epsilon=args.epsilon,
                    epsilon_high=args.epsilon_high,
                    clip_high=args.clip_high,
                    beta=args.beta if rank_active_scale > 0.0 else 0.0,
                    max_gen_len=args.max_gen_len,
                    active_group_norm=bool(args.active_group_norm),
                )
                loss = ((policy_loss * rank_active_scale) + (aux_loss * rank_active_scale)) / args.accumulation_steps
                loss.backward()

                if (step % args.accumulation_steps == 0 or step == iters) or n_inner > 1:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    if inner_idx == n_inner - 1:
                        scheduler.step()
                    update_moe_router_bias(model)
                    optimizer.zero_grad(set_to_none=True)

            policy_loss_val = loss.item() * args.accumulation_steps
            current_aux_loss = aux_loss.item()

        if step % args.log_interval == 0 or step == iters:
            avg_reward_val = rewards.mean().item()
            avg_len_val = completion_mask.sum(dim=1).float().mean().item()
            advantages_mean_val = advantages.mean().item()
            advantages_std_val = advantages.std().item() if advantages.numel() > 1 else 0.0
            current_lr = optimizer.param_groups[0]['lr']

            rlvr_str = ''
            if args.reward_mode == "rlvr" and reward_metrics:
                parts = [f"Acc: {reward_metrics['acc']:.3f}"]
                if not math.isnan(reward_metrics.get('math_acc', float('nan'))):
                    parts.append(f"Math: {reward_metrics['math_acc']:.3f}")
                if not math.isnan(reward_metrics.get('code_acc', float('nan'))):
                    parts.append(f"Code: {reward_metrics['code_acc']:.3f}")
                parts.append(f"Fmt: {reward_metrics['format_ok']:.3f}")
                parts.append(f"ZeroAdv: {zero_adv_frac:.2f}")
                rlvr_str = ', ' + ', '.join(parts)

            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), '
                   f'Reward: {avg_reward_val:.4f}{rlvr_str}, KL_ref: {kl_ref_val:.4f}, '
                   f'Adv Std: {advantages_std_val:.4f}, Adv Mean: {advantages_mean_val:.4f}, '
                   f'Actor Loss: {policy_loss_val:.4f}, Avg Response Len: {avg_len_val:.2f}, Learning Rate: {current_lr:.8f}')

            if wandb and is_main_process():
                log_dict = {
                    "reward": avg_reward_val,
                    "kl_ref": kl_ref_val,
                    "advantages_std": advantages_std_val,
                    "advantages_mean": advantages_mean_val,
                    "zero_adv_frac": zero_adv_frac,
                    "policy_loss": policy_loss_val,
                    "aux_loss": current_aux_loss,
                    "avg_response_len": avg_len_val,
                    "learning_rate": current_lr,
                }
                if args.reward_mode == "rlvr":
                    for k, v in reward_metrics.items():
                        if not math.isnan(v):
                            log_dict[f"rlvr/{k}"] = v
                wandb.log(log_dict)

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            state_dict = clean_state_dict(model)
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                         epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints', scheduler=scheduler)
            model.train()
            del state_dict

        if step % args.save_interval == 0 or step == iters: rollout_engine.update_policy(model)

        del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
        del completions, rewards, advantages, completion_mask, completion_pad_mask, prompt_lens, logp_pos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind GRPO / RLVR (Group Relative Policy Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='grpo', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW权重衰减（仅作用于2D+矩阵参数）")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--num_shared_experts', default=0, type=int, help="MoE常驻共享专家数（0=关闭）")
    parser.add_argument('--aux_loss_free', default=0, type=int, choices=[0, 1], help="是否启用Aux-Loss-Free动态Bias负载均衡")
    parser.add_argument('--router_bias_update_speed', default=1e-2, type=float, help="Aux-Loss-Free动态Bias更新步长gamma")
    parser.add_argument('--max_seq_len', default=768, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1024, help="生成的最大长度")
    parser.add_argument("--temperature", type=float, default=0.8, help="Rollout采样温度")
    parser.add_argument("--data_path", type=str, default="../dataset/rlaif.jsonl", help="RLAIF或RLVR数据路径")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="Tokenizer路径（支持6.4K/32K/64K等任意词表）")
    parser.add_argument('--vocab_size', default=0, type=int, help="词表大小（0表示自动按tokenizer向上对齐64）")
    parser.add_argument("--num_generations", type=int, default=6, help="每个prompt生成的样本数")
    parser.add_argument("--beta", type=float, default=0.1, help="KL惩罚系数（设为0可跳过ref_model节省显存）")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo", "dr_grpo"], help="loss类型")
    parser.add_argument("--epsilon", type=float, default=0.2, help="GRPO/Dr.GRPO的PPO clip下界epsilon")
    parser.add_argument("--clip_high", type=float, default=0.0, help="GRPO/Dr.GRPO的PPO clip上界（<=0则复用epsilon）")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="CISPO的ratio截断上界")
    parser.add_argument("--filter_zero_adv", default=0, type=int, choices=[0, 1], help="DAPO风格动态过滤：前反向丢弃组内零方差样本（全0/全1组）")
    parser.add_argument("--active_group_norm", default=0, type=int, choices=[0, 1], help="Dr.GRPO仅按非零方差有效组数归一化，避免死组稀释梯度")
    parser.add_argument("--num_inner_updates", default=1, type=int, help="每次rollout执行的策略内循环更新步数（配合clip_high复用rollout）")
    parser.add_argument("--reward_mode", type=str, default="rm", choices=["rm", "rlvr"], help="奖励模式：rm=神经RewardModel，rlvr=数学/代码确定性验证器")
    parser.add_argument("--format_reward", type=float, default=0.0, help="RLVR模式下规范闭合</think>的轻量格式奖励")
    parser.add_argument("--code_timeout", type=float, default=3.0, help="RLVR代码单测沙箱单样本超时秒数")
    parser.add_argument("--code_partial_credit", default=0, type=int, choices=[0, 1], help="代码多条assert是否按通过率给连续奖励")
    parser.add_argument("--rep_penalty_coef", type=float, default=0.0, help="RLVR模式下重复惩罚系数（默认0防干扰）")
    parser.add_argument("--verifier_workers", type=int, default=8, help="RLVR沙箱并发验证线程数")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward", help="Reward模型路径（仅reward_mode=rm时加载）")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-GRPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印训练调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="debug模式下每隔多少step打印一次采样")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_grpo", help="SGLang共享存储路径")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
        vocab_size=args.vocab_size if args.vocab_size > 0 else 6400,
        max_seq_len=args.max_seq_len + args.max_gen_len, use_moe=bool(args.use_moe),
        num_shared_experts=args.num_shared_experts, aux_loss_free=bool(args.aux_loss_free),
        router_bias_update_speed=args.router_bias_update_speed,
    )
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-GRPO-{args.reward_mode}-{args.loss_type}-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 初始化模型和数据 ==========
    base_weight = args.from_weight
    # Policy模型
    model, tokenizer = init_model(lm_config, base_weight, tokenizer_path=args.tokenizer_path, save_dir=args.save_dir, device=args.device)
    get_model_params(model, lm_config)
    # Reference模型（beta==0时跳过，节省一份模型显存与前向算力）
    ref_model = None
    if args.beta > 0.0:
        ref_model, _ = init_model(lm_config, base_weight, tokenizer_path=args.tokenizer_path, save_dir=args.save_dir, device=args.device)
        ref_model = ref_model.eval().requires_grad_(False)
    # Reward模型（RLVR确定性验证模式无需加载神经RM）
    reward_model = None
    if args.reward_mode == "rm":
        reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    # Rollout引擎（可插拔替换，只负责 policy 推理）
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    # 数据和优化器
    if args.reward_mode == "rlvr":
        train_ds = RLVRDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len, thinking_ratio=args.thinking_ratio)
        collate_fn = rlvr_collate_fn
    else:
        train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len, thinking_ratio=args.thinking_ratio)
        collate_fn = None
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = build_optimizer(
        model, lr=args.learning_rate, weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2), fused=(device_type == "cuda"),
    )
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, collate_fn=collate_fn)
    iters = len(loader_for_count)
    total_optimizer_steps = max(math.ceil(iters / args.accumulation_steps) * args.epochs, 1)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scheduler.load_state_dict(ckp_data['scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = compile_model(model)
        Logger('torch.compile enabled (per-layer)')
    if dist.is_initialized():
        # 同 train_ppo：RoPE buffer 各 rank 一致，每步广播纯属浪费
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)
    rollout_engine.update_policy(model)

    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            grpo_train_epoch(epoch, loader, len(loader) + skip, rollout_engine, ref_model, reward_model, start_step, wandb, use_sglang = (args.rollout_engine == "sglang"))
        else:
            grpo_train_epoch(epoch, loader, len(loader), rollout_engine, ref_model, reward_model, 0, wandb, use_sglang = (args.rollout_engine == "sglang"))

    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()