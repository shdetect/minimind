import math, os, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from .kernels import build_doc_causal_mask, fused_linear_cross_entropy, get_kernel_config, linear_op, moe_dispatch_mlp, qk_norm_rope, qkv_proj_qk_norm_rope, rms_norm, sdpa_op

MOE_ARCH_PRESETS = {
    "plan3": {"num_attention_heads": 16, "num_key_value_heads": 4, "num_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 768, "router_aux_loss_coef": 1e-3},
    "plan2": {"num_attention_heads": 8, "num_key_value_heads": 4, "num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 1024, "router_aux_loss_coef": 1e-3},
    "v2_1b": {"num_attention_heads": 10, "num_key_value_heads": 2, "num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 1024, "router_aux_loss_coef": 1e-3},
}

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        preset = MOE_ARCH_PRESETS.get(os.environ.get("MINIMIND_MOE_PRESET", ""), {}) if use_moe else {}
        for k, v in preset.items():
            if k == "router_aux_loss_coef" and kwargs.get("aux_loss_free", False):
                continue
            kwargs.setdefault(k, v)
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.num_shared_experts = kwargs.get("num_shared_experts", kwargs.get("n_shared_experts", 0))
        self.shared_expert_intermediate_size = kwargs.get("shared_expert_intermediate_size", None)
        self.aux_loss_free = kwargs.get("aux_loss_free", False)
        self.router_bias_update_speed = kwargs.get("router_bias_update_speed", 1e-2)
        self.router_scoring_func = kwargs.get("router_scoring_func", "sigmoid" if self.aux_loss_free else "softmax")
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 0.0 if self.aux_loss_free else 5e-4)
        ### Multi-Token Prediction (DeepSeek-V3 style, training-only; 0 = disabled)
        self.num_mtp_layers = kwargs.get("num_mtp_layers", 0)
        self.mtp_loss_weight = kwargs.get("mtp_loss_weight", 0.3)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None, doc_mask=None):
        bsz, seq_len, _ = x.shape
        cos, sin = position_embeddings
        xq, xk, xv = qkv_proj_qk_norm_rope(
            x,
            self.q_proj.weight,
            self.k_proj.weight,
            self.v_proj.weight,
            self.q_norm.weight,
            self.k_norm.weight,
            cos,
            sin,
            self.q_norm.eps,
            self.n_local_heads,
            self.n_local_kv_heads,
            self.head_dim,
        )
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        if doc_mask is not None and past_key_value is None and seq_len > 1:
            is_tensor_mask = isinstance(doc_mask, torch.Tensor)
            output = sdpa_op(
                xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2),
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
                enable_gqa=(self.n_rep > 1),
                block_mask=None if is_tensor_mask else doc_mask,
                attn_mask=doc_mask if is_tensor_mask else None,
            )
        elif self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = sdpa_op(
                xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2),
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
                enable_gqa=(self.n_rep > 1),
            )
        else:
            xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(linear_op(output, self.o_proj.weight))
        return output, past_kv

class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return linear_op(self.act_fn(linear_op(x, self.gate_proj.weight)) * linear_op(x, self.up_proj.weight), self.down_proj.weight)

class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.gate_up_proj = nn.Parameter(torch.empty(config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(config.num_experts, config.hidden_size, config.moe_intermediate_size))
        std = getattr(config, "initializer_range", 0.02)
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=std)
        nn.init.normal_(self.down_proj, mean=0.0, std=std)
        self.act_fn = ACT2FN[config.hidden_act]
        if config.num_shared_experts > 0:
            shared_inter = config.shared_expert_intermediate_size or (config.num_shared_experts * config.moe_intermediate_size)
            self.shared_expert = FeedForward(config, intermediate_size=shared_inter)
        else:
            self.shared_expert = None
        if config.aux_loss_free:
            self.register_buffer("e_score_correction_bias", torch.zeros(config.num_experts, dtype=torch.float32))
            self.register_buffer("_expert_load_accum", torch.zeros(config.num_experts, dtype=torch.float32), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Accept legacy per-expert checkpoints (experts.{e}.{gate_proj,up_proj,down_proj}.weight)
        if f"{prefix}gate_up_proj" not in state_dict and f"{prefix}experts.0.gate_proj.weight" in state_dict:
            n = self.config.num_experts
            gates = [state_dict.pop(f"{prefix}experts.{e}.gate_proj.weight") for e in range(n)]
            ups = [state_dict.pop(f"{prefix}experts.{e}.up_proj.weight") for e in range(n)]
            downs = [state_dict.pop(f"{prefix}experts.{e}.down_proj.weight") for e in range(n)]
            state_dict[f"{prefix}gate_up_proj"] = torch.cat([torch.stack(gates), torch.stack(ups)], dim=1)
            state_dict[f"{prefix}down_proj"] = torch.stack(downs)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        logits = self.gate(x_flat).float()
        scores = torch.sigmoid(logits) if self.config.router_scoring_func == "sigmoid" else F.softmax(logits, dim=-1)
        if self.config.aux_loss_free:
            # Dynamic bias shifts top-k selection only, leaving gating weights unbiased (DeepSeek-V3).
            topk_idx = torch.topk(scores + self.e_score_correction_bias.unsqueeze(0), k=self.config.num_experts_per_tok, dim=-1, sorted=False).indices
            topk_weight = scores.gather(1, topk_idx)
        else:
            topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                gate_logits = self.gate(x_flat.detach()).float()
                gate_scores = torch.sigmoid(gate_logits) if self.config.router_scoring_func == "sigmoid" else F.softmax(gate_logits, dim=-1)
                top1 = gate_scores.gather(1, topk_idx)
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y, counts = moe_dispatch_mlp(
            x_flat, topk_idx, topk_weight,
            self.gate_up_proj, self.down_proj, self.act_fn, self.config.num_experts,
        )
        if self.training and self.config.aux_loss_free:
            with torch.no_grad():
                self._expert_load_accum.add_(counts.to(self._expert_load_accum.dtype))
        if self.training and self.config.router_aux_loss_coef > 0:
            load = counts.float() / topk_idx.numel()
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        y_out = y.view(batch_size, seq_len, hidden_dim)
        if self.shared_expert is not None:
            y_out = y_out + self.shared_expert(x)
        return y_out

class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None, doc_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask, doc_mask=doc_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class MTPModule(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.block = MiniMindBlock(layer_id, config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, next_embeds, position_embeddings, attention_mask=None, doc_mask=None):
        h = linear_op(torch.cat((self.hnorm(hidden_states), self.enorm(next_embeds)), dim=-1), self.eh_proj.weight)
        h, _ = self.block(h, position_embeddings, attention_mask=attention_mask, doc_mask=doc_mask)
        return self.norm(h)

class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)
        self._rope_verified = freqs_cos.device.type != "meta"
        self._step_ctx = None

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, doc_ids=None, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if not self._rope_verified:
            if self.freqs_cos[0, 0] == 0:
                freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
                self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
            self._rope_verified = True
        doc_mask = None
        if doc_ids is not None and start_pos == 0:
            # Reset RoPE positions at every packed document boundary so packed docs match single-doc geometry.
            is_start = torch.ones_like(doc_ids, dtype=torch.bool)
            is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
            idx = torch.arange(seq_length, device=doc_ids.device).unsqueeze(0).expand_as(doc_ids)
            position_ids = idx - torch.where(is_start, idx, 0).cummax(dim=-1).values
            position_embeddings = (self.freqs_cos[position_ids], self.freqs_sin[position_ids])
            if seq_length > 1:
                doc_mask = build_doc_causal_mask(doc_ids, use_flex=self.config.flash_attn and (self.config.dropout == 0.0 or not self.training))
        else:
            position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        self._step_ctx = (position_embeddings, doc_mask)
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
                doc_mask=doc_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.mtp_layers = nn.ModuleList([
            MTPModule(self.config.num_hidden_layers + k, self.config)
            for k in range(self.config.num_mtp_layers)
        ]) if self.config.num_mtp_layers > 0 else None
        self.post_init()

    def _compute_mtp_loss(self, hidden_states, input_ids, labels, attention_mask, doc_ids, pos_emb, doc_mask, use_fused_ce):
        h_mtp = hidden_states
        mtp_loss_sum = hidden_states.new_zeros((), dtype=torch.float32)
        mtp_aux = hidden_states.new_zeros((), dtype=torch.float32)
        seq_len = input_ids.shape[1]
        for k, mtp in enumerate(self.mtp_layers, start=1):
            # Keep fixed (B, S, H) shape so MTP reuses pos_emb & doc_mask; pad tail targets with -100.
            next_ids = F.pad(input_ids[:, k:], (0, min(k, seq_len)), value=0)[:, :seq_len]
            next_embeds = self.model.dropout(self.model.embed_tokens(next_ids))
            h_mtp = mtp(h_mtp, next_embeds, pos_emb, attention_mask=attention_mask, doc_mask=doc_mask)
            if seq_len > 1 + k:
                tgt = labels[:, 1 + k:]
                if doc_ids is not None:
                    tgt = tgt.masked_fill(doc_ids[:, :-(1 + k)] != doc_ids[:, (1 + k):], -100)
                mtp_labels = F.pad(tgt, (0, k), value=-100)
            else:
                mtp_labels = labels[:, 1:].new_full(labels[:, 1:].shape, -100)
            if use_fused_ce:
                loss_k = fused_linear_cross_entropy(h_mtp[..., :-1, :], self.lm_head.weight, mtp_labels, ignore_index=-100)
            else:
                logits_k = self.lm_head(h_mtp[..., :-1, :])
                loss_k = F.cross_entropy(
                    logits_k.reshape(-1, logits_k.size(-1)), mtp_labels.reshape(-1),
                    ignore_index=-100, reduction='sum',
                ) / (mtp_labels != -100).sum().clamp(min=1)
            mtp_loss_sum = mtp_loss_sum + loss_k
            if isinstance(mtp.block.mlp, MOEFeedForward):
                mtp_aux = mtp_aux + mtp.block.mlp.aux_loss
        return mtp_loss_sum / len(self.mtp_layers), mtp_aux

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, doc_ids=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, doc_ids=doc_ids, **kwargs)
        pos_emb, doc_mask = self.model._step_ctx
        self.model._step_ctx = None
        use_fused_ce = labels is not None and logits_to_keep == 0 and get_kernel_config().ce != "eager" and not kwargs.get("return_logits", False)
        if use_fused_ce:
            loss = fused_linear_cross_entropy(hidden_states[..., :-1, :], self.lm_head.weight, labels[..., 1:], ignore_index=-100)
            logits = None
        else:
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            loss = None
            if labels is not None:
                x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
                loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        mtp_loss = None
        if self.training and self.mtp_layers is not None and labels is not None:
            mtp_loss, mtp_aux = self._compute_mtp_loss(
                hidden_states, input_ids, labels, attention_mask, doc_ids, pos_emb, doc_mask, use_fused_ce
            )
            loss = loss + self.config.mtp_loss_weight * mtp_loss
            aux_loss = aux_loss + mtp_aux
        out = MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
        out.mtp_loss = mtp_loss
        return out
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids