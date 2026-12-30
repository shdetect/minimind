# MiniMind MoE V2 与可验证奖励 RLVR 实验记录（Experiments Report）

> 本文档完整记录沿 [`docs/intelligence_roadmap.md`](./intelligence_roadmap.md) 落地的三组核心实验：**① 配方修复 + MoE V2 三件套受控 A/B**、**② Track A（旧基座 DAPO RLVR 上限压测）** 与 **③ Track B（`MiniMind-V2-1.2B-A334M` + 64K 词表四阶段全链路训练与评测）**。

---

## 核心结论速览

决定小模型智力天花板的首要因素是**词表压缩率、激活容量与高质多领域语料底座**，而非在弱底座上单靠 RL 硬推：

1. **配方修复 + MoE V2 三件套（零数据成本免费涨智）**：同参数（`854M-A150M`）仅开新配方 + Aux-Loss-Free + Intra-Doc Mask 即可将独立单文档验证 Loss 从 `1.8033` 降至 **`1.5018`**（PPL `-26.0%`）；叠满 Shared Expert + MTP 后进一步降至 **`1.4840`**（PPL **`-27.3%`**），且彻底消除 Packed 训练与单文档推理的分布错配。
2. **Track A 证伪弱基座上限**：旧 `Plan 2`（`158M` 激活、`6.4K` 词表）即便使用 DAPO 动态零方差过滤跑满 `8.2 万` 条纯 GSM8K+MBPP rollout，真实 GSM8K Pass@1 仍卡死在 **`3.12%`**（MBPP `6.25%`），`ZeroAdv` 长期高达 `0.62–1.00`。
3. **Track B 跨代突破**：升级至 `MiniMind-V2-1.2B-A334M`（`64K` 单数字双语词表 + `5.59B` 高质两阶段预训练/退火 + `180K` 均衡 SFT + `103.5K` DAPO RLVR）后，在同口径 4 卡基准上实现全面跃升：
   - **Real GSM8K (256)**：Greedy Pass@1 **`2.34% → 21.09%`（`9.0×`）**，Pass@8 **`17.58% → 44.92%`**；
   - **Real MBPP (128)**：Greedy Pass@1 **`3.91% → 29.69%`（`7.6×`）**，Pass@8 **`8.59% → 45.31%`（`5.3×`）**；
   - **MMLU (500)**：`19.60% → 25.80%`（SFT 峰值 `27.60%`），**C-Eval (272)** 保持 `29.78%` 零遗忘。

---

## 实验一：配方修复 + MoE V2 三件套受控三臂 A/B（`feat/recipe-moe-v2`）

### 实验设定
- **硬件与内核**：4× GPU DDP，`cudnn_mxfp8` + Chunked CE + per-layer `torch.compile`，`S=2048`，全局 batch `524,288 tokens/step`。
- **受控条件**：严格同语料（packed `uint16`）、同随机种子，每臂训练 `1,500` 步（单臂 `0.786B` tokens，三臂共 `2.36B` tokens）。
- **核心改动**：2D+ 矩阵专用 `weight_decay=0.1` + `betas=(0.9, 0.95)`、WSD 学习率调度、Shared Expert、Aux-Loss-Free 动态 Bias（`sigmoid` 亲和分 + 每步跨卡 `[L, E]` AllReduce + 零中心化）、DeepSeek-V3 风格 MTP (`depth=1`)、Intra-Doc Causal Mask（FlexAttention `BlockMask`）与分文档 RoPE 重置。

### 三臂 A/B 实测结果

| 实验臂（`L=16, H=1024, E=16 k=2, S=2048`） | 骨干参数 (总 / 激活) | 独立单文档 Val Loss (**PPL**) | Packed Val Loss | 训练-推理分布差 (`\|SD-PK\|`) | 吞吐 (`tok/s`) | 峰值显存 | 最大梯度范数 / NaN | DDP Bias 跨卡最大误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Baseline**（旧 `wd=0.01, β2=0.999` + Cosine `0.1lr` + `aux=5e-4`, 无文档隔离） | `854.1M / 149.5M` | `1.8033` (**`6.07`**) | `1.7393` | `0.0640` | `4.51M` | `73.5 GB` | `1.27` / `0` | — |
| **B. V2 Iso-Param**（新配方 + Aux-Loss-Free `γ=1e-2` + 文档隔离与 RoPE 重置） | **`854.1M / 149.5M`** | **`1.5018` (`4.49`)** *(`-26.0%` PPL)* | **`1.5003`** | **`0.0015`** | `4.27M` | `73.5 GB` | `6.62` / `0` | **`0.0`** |
| **C. V2 Full**（B + 1 Shared Expert + MTP `depth=1`） | `904.4M / 199.8M` *(+58.2M MTP 仅训练)* | **`1.4840` (`4.41`)** *(`-27.3%` PPL)* | **`1.4839`** | **`0.0001`** | `3.40M` | `93.1 GB` | **`0.92`** / `0` | **`0.0`** |

### Aux-Loss-Free 专家负载均衡对比（4 卡 DDP `step=300`，同分布留出集，16 层 × 16 专家）
- **Baseline (`aux_loss=5e-4`)**：`mean_CV = 0.463`，最差层 `CV = 0.942`，专家占比 **`0.07% .. 18.96%`**（270× 极差），`val_loss = 3.0797`；
- **Aux-Loss-Free (`γ=1e-2, aux_loss=0.0`)**：**`mean_CV = 0.121`（均衡度提升 `3.8×`）**，最差层 `CV = 0.198`，全部 256 专家集中在 **`4.03% .. 9.25%`、`0/256` 死专家**，`val_loss = 2.4328`。
- **调优经验**：中短周期（1K–10K 步）`γ` 建议 `5e-3 ~ 1e-2`；退火阶段与 RL 阶段将 `γ` 置 `0.0` 冻结路由偏置。

---

## 实验二：确定性 RLVR（Dr.GRPO + DAPO）与 Track A 旧基座压测

### 管线改造（`trainer/rlvr_verifiers.py`, `trainer/train_grpo.py`, `dataset/lm_dataset.py`）
- **确定性 Verifier**：移除神经 RM 与启发式长度刷分；数学支持 `\boxed{}`/`####`/数值与 SymPy 符号等价校验；Python 代码采用按样本独立子进程沙箱（进程组限时强杀 + `RLIMIT` 资源限制 + 并发线程池），支持 `--code_partial_credit 1`。
- **无偏与高效优化**：实现 **Dr.GRPO**（去组内标准差归一化 + 按固定 `max_gen_len` 尺度归一化）、非负 Schulman k3 `KL_ref`、**DAPO 动态零方差过滤（`--filter_zero_adv 1`）**（含 DDP 跨卡零死锁同步）、**有效组归一化（`--active_group_norm 1`）**、**Clip-Higher（`--clip_high 0.28`）** 与 **多步内循环（`--num_inner_updates 2`）**。

### Track A：旧 `Plan 2` 基座（`full_sft_plan2_1024_moe.pth`, `862M-A158M`, `6.4K` 词表）实测

| 实验阶段（严格二值全通过校验） | Real MBPP (`test64`) Greedy **Pass@1** / Pass@8 | Real GSM8K (`test128`) Greedy **Pass@1** / Pass@8 | Graded Math+Code (`test136`) **Pass@1** / Pass@8 | 关键现象 |
|---|---:|---:|---:|---|
| `full_sft_plan2` 基线 (`len=256`) | `0.00%` / `4.69%` | `2.34%` / `17.19%` | `33.82%` / `76.47%` | 英文长题普遍触发 `256` 截断 |
| 68 步混合 RLVR（`17,088` rollouts, `K=8`） | `3.12%` / **`12.50%`** | `1.56%` / **`20.31%`** | **`75.00%`** / **`85.29%`** | 证明 RLVR 闭环有效且无长度刷分（均长 `160.6 → 48.6`） |
| **Track A：160 步纯 GSM8K+MBPP DAPO**（`81,920` rollouts, `K=16, len=320`） | **`6.25%`** / `10.94%` | **`3.12%`** / `12.50%` | — | `ZeroAdv 0.62–1.00`，旧基座硬天花板见顶 |

---

## 实验三：Track B — 新一代 `MiniMind-V2-1.2B-A334M` 四阶段全链路实测

### 1. 模型规格与 64K 单数字双语分词器
- **架构预设（`MINIMIND_MOE_PRESET=v2_1b`）**：`H=1280, L=16, 10Q/2KV (D=128), E=16 k=2 (intermediate=1024) + 1 Shared Expert, V=64000`，骨干总参 **`1214.76M`** / 激活 **`333.95M`**（预训练与退火阶段额外挂 `74.08M` MTP `depth=1`，SFT/RLVR/推理自动剥离零开销）。
- **64K BPE 分词器**：基于 `295.7 MB` 多领域语料（FineWeb-Edu + FineWeb2-ZH + Cosmopedia + FineMath + CodeParrot + OpenCoder）训练，`bos=1 / eos=2 / pad=0`，使用 Qwen2.5 风格正则并强制**数字逐位切分（`'1234567890' → 10 tokens`）**，EN/ZH/Python 全部无损回译：
  - 英文 GSM8K 样例：`93 → 67 tokens`（**`1.39×`** 压缩）；
  - 中文百科样例：`53 → 45 tokens`（**`1.18×`** 压缩）；
  - Python 代码样例：`67 → 57 tokens`（**`1.18×`** 压缩）。

### 2. 四阶段数据课程与训练配置（4× GPU DDP，全程严格去污染）

| 阶段 | 数据规模与构成 | 关键超参与训练观测 |
|---|---|---|
| **Stage 1 预训练** | **`4.671B` tokens**（`uint16` packed, 0% pad）：FineWeb-Edu `1.54B` + FineWeb2-ZH `1.25B` + Cosmopedia-v2 `0.75B` + FineMath-4plus `0.63B` + CodeParrot-Py `0.50B` | `S=2048`, global batch `524K tok` (`8,910` 步), WSD `warmup=2% → 6e-4` 平台, `γ=5e-3`, `MTP=1`, `Intra-Doc Mask=1`, `cudnn_mxfp8 + compile`；稳态 `2.04M–3.20M tok/s`，`logits_loss` 收敛至 **`2.37–2.59`**，`aux_loss=0.0000` |
| **Stage 2 退火** | **`0.917B` tokens**（`uint16` packed）：OpenMathInstruct-2 `300M` + FineMath `152M` + Cosmopedia `151M` + FineWeb2-ZH `151M` + NuminaMath `87M` + OpenCoder-Alg `76M` | 从 Stage 1 续训 `1,749` 步，WSD Cosine **`6e-4 → 0.0`**，`γ=0.0` 冻结路由偏置，`MTP=1`；`logits_loss` 骤降至 **`1.16–1.36`** |
| **Stage 3 均衡 SFT** | **`180,000` 条对话**（去污染拦截 `34` 条测试集重合）：OpenMath2 `45K` + NuminaMath `25K` + OpenCoder `25K` + Magicoder `20K` + Tulu-3 `25K` + COIG-ZH `25K` + MiniMind-ZH `15K` | 从 Stage 2 加载（自动剥离 MTP），`S=1280`, global batch `128`, `2 epochs` (`2,814` 步), Cosine `4e-5` (`warmup=3%`), `wd=0.05`, `γ=1e-3`；SFT loss 降至 **`0.85–1.35`** |
| **Stage 4 DAPO RLVR** | **`6,472` 道严格去污染可验证题**：GSM8K train `4,000` + MBPP train/val `472` + OpenCoder 单测 Python `2,000` | 从 Stage 3 启动，4 卡 DDP `203` 步 × `32` 题 × `K=16` = **`103,552` 条真实 rollout**，`max_seq_len=512, max_gen_len=384, T=0.9, lr=3e-6, beta=0.02, clip_high=0.28, filter_zero_adv=1, active_group_norm=1, num_inner_updates=2, γ=0.0`；`ZeroAdv` 降至 **`0.12–0.38`**（最低 `0.00`），`KL_ref` 稳控在 **`0.002–0.028`** |

### 3. 四阶段同口径全量基准成绩单

评测套件固定采用同一套 4 卡脚本与评测子集（`MMLU 500` 跨 57 学科等距采样、`C-Eval 272` 覆盖 12 学科、`Real GSM8K 256`、`Real MBPP-sanitized 128`，严格二值全通过、`format_reward=0`）：

| 阶段 / 模型 | 词表 | MMLU (`500`) | C-Eval (`272`) | GSM8K (`256`) **Pass@1** / Pass@8 (`mean@8`) | MBPP (`128`) **Pass@1** / Pass@8 (`mean@8`) | Greedy 均长 (GSM8K / MBPP) |
|---|---:|---:|---:|---:|---:|---:|
| **`plan2_sft_baseline`** *(旧基线)* | `6,400` | `19.60%` | `30.15%` | `2.34%` / `17.58%` (`2.93%`) | `3.91%` / `8.59%` (`1.66%`) | `279 / 314` |
| **`v2_1b_base_annealed`** *(Stage 1+2 纯底座)* | `64,000` | `22.80%` | `25.00%` | `12.11%` / `32.81%` (`8.94%`) | `21.88%` / `42.97%` (`16.60%`) | `217 / 80` |
| **`v2_1b_sft`** *(+ Stage 3 180K SFT)* | `64,000` | **`27.60%`** | **`29.78%`** | `19.14%` / **`46.48%`** (`18.36%`) | `25.00%` / `42.97%` (`22.27%`) | `172 / 62` |
| **`v2_1b_rlvr`** *(+ Stage 4 103.5K DAPO RLVR)* | `64,000` | `25.80%` | **`29.78%`** | **`21.09%`** / `44.92%` (`18.12%`) | **`29.69%`** / **`45.31%`** (`22.17%`) | **`154 / 61`** |
| **总提升 (`v2_1b_rlvr` vs `plan2_sft`)** | `10×` | **`+6.20%`** | `-0.37%` | **`9.0×` (`+18.75%`)** / **`2.56×`** | **`7.6×` (`+25.78%`)** / **`5.27×`** | **`-45% / -81%`** |

### 4. 诚实观察、局限与下一步优化方向
- **RLVR 效果与防坍缩**：在强 SFT 基座（`Pass@8 ~43%–46%`）上，DAPO+Dr.GRPO 不仅把 GSM8K/MBPP Greedy Pass@1 分别推高 `+1.95%` / `+4.69%` 且缩短了输出长度，更使 **MBPP Pass@8 从 `42.97% → 45.31%`**，同时 C-Eval 保持 `29.78%` 零遗忘。
- **已知短板**：定性抽检显示，Python 代码生成已简洁准确，但中文开放式问答在 `do_sample=False` 贪婪解码下仍较易出现复读——根因是 Stage 2 退火（~85% 英文）、Stage 3 SFT（仅 ~22% 中文）与 Stage 4 RLVR（100% 英文题）存在语言配比偏移。
- **后续高 ROI 方向**：① 将总预训练规模从 `5.6B` 扩至 `30B–100B` tokens 以进一步拉升 MMLU/C-Eval 知识底座；② 在 SFT/RLVR/DPO 中补齐中英均衡对话与中文数学题库；③ 跑完整 1,319 题 GSM8K 与 14K 全量 MMLU 回归。

---

## 推荐复现启动命令（`v2_1b` 四阶段）

```bash
# 1) Stage 1 预训练（WSD 平台期 lr=6e-4）
MINIMIND_MOE_PRESET=v2_1b MINIMIND_MOE_BACKEND=cudnn_mxfp8 \
torchrun --nproc_per_node=4 trainer/train_pretrain.py \
  --data_path /path/to/stage1_pretrain.bin --tokenizer_path /path/to/tokenizer_64k --vocab_size 64000 \
  --save_dir out/v2_1b --save_weight v2_s1 \
  --hidden_size 1280 --num_hidden_layers 16 --use_moe 1 \
  --num_shared_experts 1 --aux_loss_free 1 --router_bias_update_speed 5e-3 \
  --num_mtp_layers 1 --mtp_loss_weight 0.3 --intra_doc_mask 1 --use_compile 1 \
  --max_seq_len 2048 --batch_size 64 --accumulation_steps 1 --epochs 1 \
  --learning_rate 6e-4 --lr_schedule wsd --warmup_ratio 0.02 --decay_ratio 0.0 \
  --weight_decay 0.1 --beta1 0.9 --beta2 0.95

# 2) Stage 2 数学/代码退火（WSD Cosine 6e-4 -> 0, 冻结 router bias）
MINIMIND_MOE_PRESET=v2_1b MINIMIND_MOE_BACKEND=cudnn_mxfp8 \
torchrun --nproc_per_node=4 trainer/train_pretrain.py \
  --data_path /path/to/stage2_anneal.bin --tokenizer_path /path/to/tokenizer_64k --vocab_size 64000 \
  --from_weight out/v2_1b/v2_s1_1280_moe.pth --save_dir out/v2_1b --save_weight v2_s2 \
  --hidden_size 1280 --num_hidden_layers 16 --use_moe 1 \
  --num_shared_experts 1 --aux_loss_free 1 --router_bias_update_speed 0.0 \
  --num_mtp_layers 1 --mtp_loss_weight 0.3 --intra_doc_mask 1 --use_compile 1 \
  --max_seq_len 2048 --batch_size 64 --accumulation_steps 1 --epochs 1 \
  --learning_rate 6e-4 --lr_schedule wsd --warmup_ratio 0.0 --decay_ratio 1.0 \
  --weight_decay 0.1 --beta1 0.9 --beta2 0.95

# 3) Stage 3 均衡 SFT（自动丢弃 MTP）
MINIMIND_MOE_PRESET=v2_1b MINIMIND_MOE_BACKEND=cudnn_mxfp8 \
torchrun --nproc_per_node=4 trainer/train_full_sft.py \
  --data_path /path/to/stage3_sft.jsonl --tokenizer_path /path/to/tokenizer_64k --vocab_size 64000 \
  --from_weight out/v2_1b/v2_s2_1280_moe.pth --save_dir out/v2_1b --save_weight v2_s3_sft \
  --hidden_size 1280 --num_hidden_layers 16 --use_moe 1 \
  --num_shared_experts 1 --aux_loss_free 1 --router_bias_update_speed 1e-3 \
  --num_mtp_layers 0 --use_compile 1 \
  --max_seq_len 1280 --batch_size 32 --accumulation_steps 1 --epochs 2 \
  --learning_rate 4e-5 --lr_schedule cosine --warmup_ratio 0.03 --weight_decay 0.05

# 4) Stage 4 DAPO + Dr.GRPO RLVR
MINIMIND_MOE_PRESET=v2_1b \
torchrun --nproc_per_node=4 trainer/train_grpo.py \
  --reward_mode rlvr --loss_type dr_grpo \
  --data_path /path/to/stage4_rlvr.jsonl --tokenizer_path /path/to/tokenizer_64k --vocab_size 64000 \
  --from_weight out/v2_1b/v2_s3_sft_1280_moe.pth --save_dir out/v2_1b --save_weight v2_s4_rlvr \
  --hidden_size 1280 --num_hidden_layers 16 --use_moe 1 \
  --num_shared_experts 1 --aux_loss_free 1 --router_bias_update_speed 0.0 \
  --batch_size 8 --num_generations 16 --max_seq_len 512 --max_gen_len 384 \
  --temperature 0.9 --thinking_ratio 0.0 --learning_rate 3e-6 --beta 0.02 \
  --epsilon 0.2 --clip_high 0.28 --filter_zero_adv 1 --active_group_norm 1 \
  --num_inner_updates 2 --code_partial_credit 1 --code_timeout 3.0
```
