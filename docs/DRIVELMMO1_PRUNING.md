# DriveLMM-o1 视觉剪枝

这是 P2D 剪枝思路在 DriveLMM-o1 上的原生适配。默认基线保持不变；剪枝仅作为推理时的可选开关，目标是在不改变原始 DriveLMM-o1 模型权重、训练行为和无剪枝路径的前提下，降低视觉 token 的开销。

**当前主轨道与下一步见 [docs/WORK_STATUS.md](WORK_STATUS.md)**（结论、caveats、执行单会随实验进度滚动更新）。

论文方法和实验口径请优先遵循：

```text
docs/HBR_MIGRATION_DRIVELMMO1.md
docs/HBR_EXPERIMENTS_DRIVELMMO1.md
docs/PAPER_METHOD_GUIDELINES.md
```

该文档约束“主方法只能有一套公式”：DriveLMM-o1 只能作为 token-organization adapter，不能写成第二套剪枝算法。

## 已移植内容

P2D 研究代码的组织结构如下：

```text
/root/autodl-fs/P2D_research/research/question_cues/extractor.py
/root/autodl-fs/P2D_research/research/budget_routing/mainline_core.py
/root/autodl-fs/P2D_research/research/budget_routing/probe_v2.py
/root/autodl-fs/P2D_research/scripts/inference.py
```

P2D 的原始运行时面向 LLaVA/SigLIP。它保留六个独立摄像头视角，用 SigLIP 分别编码每个视角，然后在语言模型中通过 `fastv_config` 路径在生成阶段对图像 token 进行剪枝。

DriveLMM-o1 有所不同：

- 当前基准路径使用拼接的多视角 PNG 图像。
- InternVL 动态预处理将每张拼接图像切分为图像 patch。
- `InternVLChatModel.extract_feature()` 返回形状为 `[num_patches, 256, hidden]` 的投影视觉 token。
- 模型在调用语言模型之前，将这些投影 token 插入 `<IMG_CONTEXT>` 槽位。

因此，安全的迁移点在 `extract_feature()` 之后、`<IMG_CONTEXT>` 嵌入替换之前。这样可以避免修改 InternVL 视觉塔、语言模型权重或训练时计算图。

## 当前实现

代码位于：

```text
models/drivelmmo1/src/pruning.py
models/drivelmmo1/src/modeling_internvl_chat.py
evaluation/inference.py
```

默认模式为 `full`，保留基线行为不变。

可用模式：

```text
full                         # 不剪枝
fixed                        # 对每个动态图像 patch 保留固定比例
p2d_mainline_sixview         # 首选的 P2D mainline 风格六视角路由
```

`p2d_mainline_sixview` 是当前最优候选方案，其流程如下：

1. 提取问题线索，包括摄像头标签（如 `<c0,CAM_FRONT,...>` / `<o1,CAM_FRONT,...>`）和方向语言（如前、后、左、右）。
2. 利用 token 空间坐标，将拼接的 InternVL 视觉 token 映射回六个摄像头视角。
3. 使用视觉软文本重加权构建 P2D 风格的干净锚点。
4. 计算视角级概率和 patch/token 级相关性。
5. 使用冻结的 P2D mainline 超参数，将视觉复杂度映射为总预算。
6. 将该预算分配给六个视角。
7. 使用以相关性为种子的 farway 风格选择器选取 token。

选中的 token 在传递给语言模型之前，按原始顺序排列好。提示词中 `<IMG_CONTEXT>` token 的数量与剪枝后视觉特征张量的行数完全一致。

## 与最新 P2D Mainline 的关系

当前 P2D 论文侧的入口为：

```text
/root/autodl-fs/P2D_research/research/budget_routing/mainline_core.py
_build_frozen_mainline_routing()
```

`p2d_mainline_sixview` 移植了 P2D mainline 中对 InternVL 安全且有用的部分：

- 六视角分配；
- 视觉软重加权锚点；
- 视角级概率与 patch/token 级相关性融合；
- 每视角保留数量和保留比例；
- farway 风格选择；
- 在 `chat()` 中一次性复用视觉特征，剪枝路径不会对同一图像二次编码。

为了保持论文方法的统一口径，DriveLMM-o1 适配不应写成特定问题的手工规则。当前主线做法是把 DriveLMM-o1 的 stitched dynamic token 先转换成 P2D 所需的六视角 token 组，然后在同一套 question cue、visual-soft anchor、view probability、patch relevance 和 farway selector 上运行。

默认 `p2d_mainline_sixview` 保持 P2D core 的同一套公式：

- view-level softmax 默认复用 `--probe-relevance-temp`；
- view floor 使用 P2D mainline 的绝对 floor 公式（`min_keep_ratio * avg_tokens / num_views`）；
- `--prune-target-tokens-after` 仅用于 paper-budget 对齐，不改变 token 排序和分配公式。

DriveLMM-o1 与 LLaVA/SigLIP 的差异只进入输入组织 adapter：将 stitched dynamic tokens 映射回六个 camera-view token group。`--prune-view-relevance-temp` 允许单独设置视角级 softmax 温度，patch/token 级 relevance 仍使用 `--probe-relevance-temp`；默认 0 表示两级共用一个温度。

该实现有意不将 SigLIP 视角身份变化移植到 InternVL 视觉塔中。该部分会改变视觉特征本身，若未经校准/微调直接启用，可能损害原始 DriveLMM-o1 的表征分布。

## 运行命令

不剪枝：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --out-dir results/drivelmmo1_baseline_dynamic
```

固定比例冒烟测试：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --limit 1 \
  --visual-pruning-mode fixed \
  --visual-keep-ratio 0.25 \
  --emit-routing-meta \
  --out-dir results/smoke_prune_fixed
```

推荐的六视角 P2D mainline 冒烟测试：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --limit 1 \
  --visual-pruning-mode p2d_mainline_sixview \
  --probe-min-keep-ratio 0.055 \
  --probe-max-keep-ratio 0.13 \
  --prune-selector-mode farway \
  --emit-routing-meta \
  --out-dir results/smoke_prune_mainline_sixview
```

启用 `--emit-routing-meta` 后，每个输出条目将包含 `routing` 块，内含 token 数量、每视角保留比例、视角概率、复杂度代理值和方向线索。

## 参数调优

常用参数：

```text
--visual-pruning-mode
--visual-keep-ratio
--probe-min-keep-ratio
--probe-max-keep-ratio
--prune-target-tokens-after
--probe-budget-center
--probe-budget-scale
--probe-relevance-temp
--prune-view-relevance-temp
--prune-min-tokens-per-patch
--prune-selector-mode
--prune-farway-seed-ratio
--emit-routing-meta
--limit
```

建议先用 `fixed` 模式进行形状和速度测试。在基线和固定比例运行均产生正常 JSON 输出后，再使用 `p2d_mainline_sixview` 作为质量候选方案。

`--prune-target-tokens-after` 用于 Prune2Drive paper-budget 对齐。例如 Prune2Drive 表中 DriveLMM-o1 的 90% pruning 约为 153 个视觉 token，75% pruning 约为 384 个视觉 token。该开关会直接指定剪枝后的绝对视觉 token 数，便于报告同等 LM 视觉 token 预算下的质量。

## 局限性

这不是 P2D 的 LLaVA `fastv_config` 对象的直接移植，而是在 InternVL 视觉 token 边界处等效的 DriveLMM-o1 钩子。

尚未移植的内容：

- SigLIP 塔内部的 SigLIP 视角身份修改。DriveLMM-o1 使用 InternVision，因此安全的等效方案应作为独立的微调/校准实验，而非默认推理开关。
- 每摄像头原始图像编码。当前路由将拼接图像 token 映射回六个摄像头视角。
- InternLM2 注意力块内部的语言层 token 剪枝。
- FA4/FlexAttention 作为默认后端的集成。

上述功能可后续添加，但应与本基线兼容的视觉 token 剪枝路径分开单独评估。

## 与 Prune2Drive 表格的比较口径

Prune2Drive 论文中给 DriveLMM-o1 统计的视觉 token 基线是 `1536 = 6 * 256`。这个口径可以理解为每个摄像头视角保留一个 InternVL 图像单元，每个图像单元经过 downsample 后产生 256 个视觉 token。

本工程当前的 DriveLMM-o1 baseline 采用原始 stitched multiview PNG，并启用 InternVL dynamic patching。模型权重配置中 `max_dynamic_patch` 为 6，因此 baseline 应使用 `--max-num 6` 或让 `evaluation/inference.py` 自动读取该配置。以常见的 2400x900 stitched 图像为例，动态预处理通常产生 3 个局部 tile 加 1 个 thumbnail，也就是 `4 * 256 = 1024` 个视觉 token。

Attention / FA4 后端不是剪枝方法本身。主实验建议先固定 eager 后端；FA4 Flex 只作为工程后端实验，详见 [DriveLMM-o1 Attention / FA4 说明](DRIVELMMO1_ATTENTION_FA4.md)。

这会带来两个影响：

- 直接拿 Prune2Drive 表格中的 `1536` 和本工程 native dynamic 的约 `1024` token 数、KV cache 或 speedup 做横向比较并不公平。
- 强行退回 `6 * 256` 会更接近 Prune2Drive 表格口径，但可能牺牲 DriveLMM-o1 原本 stitched multiview + dynamic patching 对细节和空间关系的优势。

因此推荐使用双轨评测。由于后续主要要和 Prune2Drive 改过的 DriveLMM-o1 表格比较，
主对比优先采用 paper-matched 轨道：

1. **Paper-matched 轨道**：使用 `--paper-sixview-tiles` 将 stitched 图切成 6 个 camera tile，使 vanilla 真实变成 `1536 = 6 * 256` visual tokens，再对齐 Prune2Drive 表格中的保留比例。主看 `--prune-target-tokens-after 384` 和 `--prune-target-tokens-after 153`。
2. **Native-dynamic 轨道**：保持本工程的 `--dynamic` stitched baseline，重点回答“在不破坏 DriveLMM-o1 原生优势的情况下，能省多少 token、损失多少质量，是否优于固定比例剪枝”。

论文写法上应把 paper-matched 表作为和 Prune2Drive 的主比较，把 native-dynamic 表作为补充消融。这样既能对齐公开表格体量，也不会丢掉 DriveLMM-o1 原生 stitched dynamic 路径的工程观察。

## 评测工具

批量运行剪枝配置：

```bash
LIMIT=50 scripts/run_drivelmmo1_pruning_suite.sh
```

不设置 `LIMIT` 时会跑完整测试集。默认包含：

```text
full
prune2drive_aligned_full_1536
fixed_25
fixed_10
p2d_mainline_sixview_25
p2d_mainline_sixview_10
p2d_mainline_sixview_10_topk
prune2drive_aligned_p2d_mainline_384
prune2drive_aligned_p2d_mainline_153
```

GPT 评测仍使用本工程的 `evaluation/evaluation_script.py`。拿到各 run 的评测 JSON 后，可用汇总脚本生成 Prune2Drive 风格表格：

```bash
python evaluation/summarize_pruning_eval.py \
  --run full:path/to/full_eval.json:path/to/full_predictions.json:p2d_paper_vanilla \
  --run p2d10:path/to/p2d10_eval.json:path/to/p2d10_predictions.json:p2d_paper_10pct \
  --out-md results/pruning_eval_summary.md \
  --out-csv results/pruning_eval_summary.csv \
  --out-json results/pruning_eval_summary.json
```

可用参考键：

```text
p2d_paper_vanilla
p2d_paper_25pct
p2d_paper_10pct
```

> **跨 judge 警告（2026-04-19 起）**：上述三组 `p2d_paper_*` 参考数是 Prune2Drive 用 `gpt-4o-mini` 打的。当前本工程 judge 改为 `gpt-5.4-mini`（中转站未提供 `gpt-4o-mini`，见 [WORK_STATUS.md §2 & USAGE.md §2.3](WORK_STATUS.md)），因此 `delta_overall_vs_reference` 列跨 judge **无意义**，汇总时建议省掉 `reference_key` 字段，只在同 judge 内比较。

## 验证计划

对每种方案使用相同的数据划分和生成设置进行比较：

1. 使用 `--limit N` 运行 `full` 模式。
2. 以保守的保留比例（如 `0.50` 或 `0.25`）运行 `fixed` 模式。
3. 启用路由元数据运行 `p2d_mainline_sixview` 模式。
4. 比较 JSON 格式、最终答案、推理质量、运行时间和峰值内存。
5. 确认无误后，再运行完整的 4634 样本基准测试。
