# MiniMind 模型智力提升路线图（Intelligence Roadmap）

> 本文档面向已完成吞吐与内核优化后的下一阶段：**阶段性停止追逐极限 MFU，将算力预算集中转化为模型实际推理与知识能力**。

## 当前智力基线诊断

基于现有 Plan 2（`862M-A158M`, `E=16, k=2`）与 Plan 3（`653M-A200M`, `E=16, k=4`）在 `lm-evaluation-harness` 下的评测与语料/代码审计：

| 评测维度 | 当前最佳表现 | 关键瓶颈定位 |
|---|---|---|
| **C-Eval / MMLU (5-shot)** | `28.5%` / `25.6%`（随机基线 `25%`） | 预训练语料规模过小（`~2.2B` tokens）且碎片化；`6,400` 小词表压缩率低；激活参数仅 `158M–200M` |
| **GSM8K-Chat (0-shot CoT)** | `3.26%` | 缺乏数学预训练与退火语料；缺少可验证奖励强化学习（RLVR） |
| **HumanEval-Chat (pass@1)** | `6.10%` | 预训练代码占比仅 `~2.1%`，SFT 采样中代码占比接近 `0%` |

以下按 **ROI（每单位算力与工程投入带来的智力增幅）从高到低** 列出 5 项核心建议。

---

## 建议 1（ROI #1）：升级预训练语料量级、质量与两阶段退火课程

- **现状问题**：当前 `pretrain_t2t.jsonl` 仅 `~7.8 GB`（约 `2.2B` tokens），采样平均文档长度仅 `~287` 字符且以拼接短问答为主、代码仅 `~2.1%`，远低于 1B–3B 级别模型的有效过训练规模（现代强小模型普遍在 `50B–300B+` tokens）。
- **落地动作**：
  1. **配合已落地的离线 Sequence Packing（`dataset/pack_pretrain.py`）将语料扩展至 `30B–100B+` tokens**，严格执行启发式过滤、去重与教育/知识密度打分。
  2. **采用两阶段数据配比课程（Base → Mid-training Annealing）**：
     - **阶段 A（前 80%–85% tokens，稳定高 LR 平台）**：约 70% 高质量中英网页/百科/书籍（如 FineWeb-Edu、FineWeb2-zh 等），15% 高质量代码（如 StarCoder2 / The Stack v2 清洗子集），15% 数学与 STEM 教材（如 OpenWebMath / FineMath）。
     - **阶段 B（最后 15%–20% tokens，LR 线性/平方根退火至 0）**：将高质量教材、长文档、数学推演、代码与合成问答比例拉高至 `40%–50%`，同时将上下文窗口从 `2048` 扩展至 `4096–8192`。

---

## 建议 2（ROI #2）：升级 Tokenizer 与词表规模（`6,400` → `32K–64K`）

- **现状问题**：当前 `model/tokenizer.json` 词表仅 `6,400`，实测中文压缩率低至 **`1.18 chars/token`**（现代 64K+ 词表约 `1.7–2.0 chars/token`），数学约 `2.00`、代码约 `2.42`。过小词表导致：
  - 同等 `max_seq_len` 下有效信息容量缩水 `35%–50%`（`max_seq_len=768` 时连 5-shot MCQA 都会截断）；
  - 模型被迫把大量注意力和 FFN 容量消耗在“拼字”和“逐字符拼写变量/数字”上。
- **落地动作**：
  1. 借助已落地的 **Fused Chunked Cross-Entropy（`model/kernels/chunked_ce.py`）**，大词表（`V=32K–64K`）不再产生数十 GB logits 显存爆炸。
  2. 重训或复用成熟的开源 `32K–64K` 中英代码 BPE 词表（数字按单/固定位切分以提升算术对齐），并将主训练上下文长度提升至 `2048–4096`。

---

## 建议 3（ROI #3）：强教师知识蒸馏 + 均衡 CoT SFT + 可验证奖励 RLVR（GRPO）

- **现状问题**：
  - 现有 `sft_t2t_mini.jsonl` 采样中虽然 `91.6%` 带 `<think>` 推理过程，但 **代码（`0.0%`）与工具调用（`0.0%`）严重缺失**，SFT 后反而洗弱了代码能力；
  - 现有 `trainer/train_grpo.py` 的 `calculate_rewards` 仅依赖启发式字符长度打分（`20 <= len <= 800`）与神经 RM，极易被模型刷长度（reward hacking），无法真正提升推理正确率。
- **落地动作**：
  1. **补齐均衡 SFT 数据**：构建覆盖通用指令、数学 CoT、代码编程与工具调用的高质多轮 SFT 集，避免单一领域覆盖导致的能力退化。
  2. **接入强教师 Logits 蒸馏（`trainer/train_distillation.py`）**：对小模型而言，与同词表强教师模型做 **Top-K Logits 蒸馏 / On-policy Distillation** 是同等 token 预算下智力跃升最快的路径之一。
  3. **将 `trainer/train_grpo.py` 升级为 RLVR（Reinforcement Learning with Verifiable Rewards）**：
     - 数学题：用符号/数值答案解析器给出确定性 `0/1` 奖励；
     - 代码题：在隔离沙箱中执行单元测试并按通过率给奖励；
     - 去掉硬性长度奖惩（采用 Dr.GRPO 风格无长度偏置归一化），专门针对 GSM8K / MATH / MBPP / HumanEval 类型任务进行强化。

---

## 建议 4（ROI #4）：修复当前训练配方与 MoE 架构中的 5 处“免费涨智”短板

以下改动算力开销极低，但直接消除当前训练管线中的收敛与泛化损失：

1. **修复 `AdamW` 超参与权重衰减分组**（`trainer/train_pretrain.py` 等）：
   - 当前默认使用了 PyTorch 的 `betas=(0.9, 0.999)` 且将 `weight_decay=0.01` 无差别施加到了 `RMSNorm` 和 `embed_tokens` 上；
   - 改为 LLM 标准的 **`betas=(0.9, 0.95)`**，仅对 2D 矩阵权重施加 **`weight_decay=0.1`**，对 1D Norm / Bias 设置 **`weight_decay=0.0`**；进阶可评估 **Muon 优化器**（矩阵层正交化更新，小中规模模型样本效率通常优于 AdamW）。
2. **用 WSD（Warmup-Stable-Decay）替代无 Warmup 的 Cosine**：
   - `trainer/train_pretrain.py` 默认 `warmup_ratio=0.0`，且 `trainer/trainer_utils.py` 中 `get_lr` 最低仅衰减到 `0.1 * lr`；
   - 改为 **`warmup_ratio=0.01–0.02` → 稳定平台 → 退火期衰减至 `0`**，便于持续扩数据而无需从头重算总步数。
3. **Packed 预训练增加文档隔离注意力掩码（Intra-document Causal Mask）**：
   - 当前 `PackedPretrainDataset` 仅用 `<eos>` 拼接文档，不同文档在注意力层仍会跨界互看；
   - 引入基于文档边界的 varlen / block-diagonal causal mask（并在 `<bos>` 处重置 RoPE position id），消除跨文档噪声污染。
4. **升级 MoE 架构三件套（`model/model_minimind.py`）**：
   - **常驻 Shared Expert（1–2 个）**：承接高频通用语法与常识，释放 Routed Experts 的专业分化能力；
   - **Auxiliary-Loss-Free 动态 Bias 负载均衡**：替代当前的 `router_aux_loss_coef=1e-3`，在维持专家均衡的同时避免辅损与主交叉熵 Loss 互相拉扯；
   - **Multi-Token Prediction（MTP, depth=1）**：预训练期增加单步多 token 预测目标（推理时可直接丢弃），以极小额外开销提升前瞻规划与知识压缩密度。
5. **扩大训练序列长度**：将默认预训练长度从 `340`、SFT 从 `768` 提升至 `2048–4096+`，完整覆盖多步推理链与多轮对话上下文。

---

## 建议 5（ROI #5）：脱离极小激活参数下限，选择合理的模型容量甜点

- **现状问题**：Plan 2 虽有 `862M` 总参数，但每 token 仅激活 **`158M` 参数**，事实知识与多步逻辑组合的物理容量天花板偏低。
- **推荐目标规格**：
  - 在多卡高算力节点上，下一代智力实验建议定型在 **`2B–4B 总参 / 0.5B–1.0B 激活参数`**（例如 `H=1536–2048, L=24, E=16, k=2 + 1 shared expert, V=32K–64K`），可在 4 卡 DDP 下直接高效训练（无需立刻引入复杂跨机并行）；
  - 若进一步向 `10B+` 扩宽加深，可在训练脚本中引入 PyTorch 原生 **FSDP2（`fully_shard`, ZeRO-2/3 语义）** 解决单卡优化器状态显存上限。

---

## 推荐落地顺序（最小闭环）

1. **先改代码配方（零数据成本）**：修 `AdamW` 分组 + `betas=(0.9, 0.95)` + WSD 调度 + Intra-doc Mask + MoE Shared Expert / Aux-loss-free 路由。
2. **固定评测集再换数据/词表**：用 `lm-evaluation-harness` 锁定 `C-Eval / MMLU / GSM8K / HumanEval` 自动回归基线，再切换 `32K–64K` 词表与 `30B–100B` 高质两阶段预训练语料。
3. **后训练冲刺推理上限**：执行均衡 CoT SFT（或强教师 Logits 蒸馏）→ 将 `train_grpo.py` 接入数学/代码确定性验证器跑 RLVR。
