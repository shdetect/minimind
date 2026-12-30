"""
训练工具函数集合
"""
import os
import sys
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import ast
import operator
import random
import re
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model_minimind import MiniMindForCausalLM, MOEFeedForward
from model.kernels import get_kernel_config


# ======== 模型状态与编译辅助 ========
def clean_state_dict(model):
    """Unwrap DDP / torch.compile (whole-model or per-layer) into canonical checkpoint keys."""
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    return {k.replace('._orig_mod.', '.'): v for k, v in raw.state_dict().items()}


def compile_model(model):
    """Compile each transformer block independently for fast startup and DDP compatibility."""
    inner = getattr(model, 'model', None)
    layers = getattr(inner, 'layers', None)
    if layers is not None and len(layers) > 0:
        for i in range(len(layers)):
            layers[i] = torch.compile(layers[i])
        mtp_layers = getattr(model, 'mtp_layers', None)
        if mtp_layers is not None:
            for i in range(len(mtp_layers)):
                mtp_layers[i] = torch.compile(mtp_layers[i])
        return model
    return torch.compile(model)


def build_optimizer(model, lr, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8, fused=True):
    """AdamW with 2D+ matrix weight decay only (norms, biases, embeddings & lm_head excluded)."""
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(('embed_tokens.weight', 'lm_head.weight')):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [g for g in (
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ) if g['params']]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=fused)


def update_moe_router_bias(model, gamma=None):
    """DeepSeek-V3 aux-loss-free router bias update synced across DDP ranks with zero CPU sync."""
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    moe_modules = [m for m in raw.modules() if isinstance(m, MOEFeedForward) and m.config.aux_loss_free]
    if not moe_modules:
        return
    with torch.no_grad():
        loads = torch.stack([m._expert_load_accum for m in moe_modules], dim=0)
        if dist.is_initialized():
            dist.all_reduce(loads, op=dist.ReduceOp.SUM)
        mean_load = loads.mean(dim=-1, keepdim=True)
        active = (loads.sum(dim=-1, keepdim=True) > 0).to(loads.dtype)
        deltas = active * torch.sign(mean_load - loads)
        for i, m in enumerate(moe_modules):
            g = m.config.router_bias_update_speed if gamma is None else gamma
            if g > 0:
                m.e_score_correction_bias.add_(deltas[i], alpha=g)
                m.e_score_correction_bias.sub_(m.e_score_correction_bias.mean())
            m._expert_load_accum.zero_()

# ======== 模型参数量 ========
def get_model_params(model, config):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    mtp_total = sum(p.numel() for n, p in model.named_parameters() if n.startswith('mtp_layers.')) / 1e6
    backbone = total - mtp_total
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if not n.startswith('mtp_layers.') and 'mlp.experts.0.' in n) / 1e6
    if expert == 0 and n_routed > 0:
        expert = sum(p.numel() for n, p in model.named_parameters() if not n.startswith('mtp_layers.') and n.endswith(('mlp.gate_up_proj', 'mlp.down_proj'))) / (n_routed * 1e6)
    active = backbone - expert * max(0, n_routed - n_active)
    mtp_str = f' (+{mtp_total:.2f}M MTP)' if mtp_total > 0 else ''
    if active < backbone: Logger(f'Model Params: {backbone:.2f}M-A{active:.2f}M{mtp_str}')
    else: Logger(f'Model Params: {backbone:.2f}M{mtp_str}')


# ======== 主进程判断 ========
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== 日志 ========
def Logger(content):
    if is_main_process():
        print(content)


# ======== 混合精度类型 ========
def resolve_dtype(dtype, device):
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} 不原生支持 bfloat16，已回退为 float16")
    return "float16"


# ======== 学习率 ========
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0, schedule='cosine', decay_ratio=0.15, min_lr_ratio=None):
    total_steps = max(1, total_steps)
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    if schedule == 'wsd':
        min_r = 0.0 if min_lr_ratio is None else min_lr_ratio
        decay = max(1, int(decay_ratio * total_steps)) if decay_ratio > 0 else 0
        stable_end = max(warmup, total_steps - decay)
        if decay == 0 or current_step <= stable_end:
            return lr
        progress = min(1.0, (current_step - stable_end) / max(1, total_steps - stable_end))
        return lr * (min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * progress)))
    min_r = 0.1 if min_lr_ratio is None else min_lr_ratio
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(angle)))


# ======== 分布式初始化 ========
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== 随机种子 ========
def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== 断点保存与续训 ========
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    save_dir = os.environ.get('MINIMIND_CKPT_DIR', save_dir)
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        state_dict = {k: v.cpu() for k, v in clean_state_dict(model).items()}
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 加载模式
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        return None


# ======== 模型初始化 ========
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if getattr(lm_config, 'vocab_size', 0) <= 0 or lm_config.vocab_size < len(tokenizer):
        lm_config.vocab_size = ((len(tokenizer) + 63) // 64) * 64
    if tokenizer.bos_token_id is not None:
        lm_config.bos_token_id = int(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        lm_config.eos_token_id = int(tokenizer.eos_token_id)
    model = MiniMindForCausalLM(lm_config)

    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        if os.path.isfile(from_weight):
            weight_path = from_weight
        else:
            cand = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            weight_path = cand if os.path.isfile(cand) else f'../out/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(weights, strict=False)
        del weights

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    kcfg = get_kernel_config()
    Logger(f'Kernel Backends: rmsnorm={kcfg.rmsnorm}, qk_rope={kcfg.qk_rope}, moe={kcfg.moe}, ce={kcfg.ce}, linear={kcfg.linear}, sdpa={kcfg.sdpa}')
    return model.to(device), tokenizer


# ======== 跳过批次采样器 ========
class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== 奖励模型 ========
class LMForRewardModel:
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== 数学表达式安全求值 ========
def safe_math_eval(expression):
    """对模型生成的数学表达式求值：支持 + - * / // % **、math 白名单函数与 pi/e/tau 常量。"""
    def pow_guard(base, exp):  # 幂运算统一走这里，拦截 9**9**9 / 10**99999 这类把进程算死的输入
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100): raise ValueError('幂运算结果过大')
        return base ** exp
    def resolve(node):  # 同时兼容 sqrt(4) 与 math.sqrt(4) 两种写法
        if isinstance(node, ast.Name): return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, 'id', '') == 'math': return node.attr
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        name = resolve(node)
        if name in consts: return consts[name]
        if isinstance(node, ast.UnaryOp): return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp): return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and not node.keywords: return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f'不支持的表达式语法: {type(node).__name__}')
    consts = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    funcs = {'pow': pow_guard, **{n: getattr(math, n) for n in 'sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians'.split()}}
    bin_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: pow_guard}
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    chars = str.maketrans({'^': '**', '×': '*', '÷': '/', '−': '-', '²': '**2', '³': '**3', '（': '(', '）': ')'})
    expr = str(expression).translate(chars).strip()
    if not expr or len(expr) > 512: raise ValueError('表达式为空或过长')
    try:
        return walk(ast.parse(expr, mode='eval').body)
    except (KeyError, SyntaxError, TypeError):
        raise ValueError('不支持的表达式语法') from None


# ======== 重复惩罚 ========
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0
