# DriveLMM-o1 上的 HBR 实验记录

> 本文档是 P2D/HBR 向 DriveLMM-o1 迁移的**实验账本**。它把"与 Prune2Drive 对齐的 paper-matched 对比"和"DriveLMM-o1 原生 dynamic 路径"分开记录，并收录当前的冒烟结果。
>
> **当前结论、caveats 和下一轮 run 的执行单请看 [WORK_STATUS.md](WORK_STATUS.md)**。本文档是单次冒烟运行和长表实验矩阵的账本；`WORK_STATUS.md` 才是"当前已决策 / 下一步该做什么"的单一事实源。

相关文档：

```text
docs/WORK_STATUS.md
docs/HBR_MIGRATION_DRIVELMMO1.md
docs/DRIVELMMO1_PRUNING.md
docs/PAPER_METHOD_GUIDELINES.md
```

---

## 核心论断

方法主张不是"把 token 剪掉"这么简单。真正要证明的是：

```text
HBR 通过 query-conditioned 的总预算和视角感知的分配，
在相同或更低的视觉 token 预算下，回答质量优于 fixed 或通用剪枝基线。
```

因此实验必须拿出两件事：

1. **Iso-budget quality（同预算对比）**：在与 Prune2Drive 相同的最终 token 数下，HBR 给出更好的答案。
2. **Dynamic-budget efficiency（动态预算效率）**：当允许 HBR 自行决定总预算时，它能用更低的平均预算，同时保持或提升答案质量。

这两条相关但**不是一回事**，不要合并进同一张表。

---

## Token 预算轨道

### Paper-Matched 轨道

用于与 Prune2Drive 改造后的 DriveLMM-o1 表格做主对比。

```text
--paper-sixview-tiles
```

它把每张拼接的 3×2 多视角 PNG 切成 6 个 camera tile。每个 tile 经 InternVL pixel-shuffle/projector 后产生 256 个视觉 token，于是：

```text
vanilla = 6 × 256 = 1536 visual tokens
```

主行：

| 行 | 命令意图 | Tokens |
|---|---|---:|
| Vanilla | `--paper-sixview-tiles --visual-pruning-mode full` | 1536 |
| Ours-384 | `--paper-sixview-tiles --prune-target-tokens-after 384` | 384 |
| Ours-153 | `--paper-sixview-tiles --prune-target-tokens-after 153` | 153 |

`--prune-target-tokens-after` 只用于同预算对比。它**覆盖**动态 Level-1 总预算的输出，让最终 token 数对齐 Prune2Drive 表格。视角分配和 token 选择仍走 HBR。

### Native-Dynamic 轨道

作为**补充消融**，用于说明本工程本地 DriveLMM-o1 实际输入路径下的情况。

```text
--dynamic --max-num 6
```

对常见的 `2400 × 900` 拼接图，通常得到：

```text
3 个局部切块 + 1 个缩略图 = 4 × 256 = 1024 visual tokens
```

该轨道与 paper-matched 1536 轨道**不能共用一个 speedup 分母**。

### Dynamic-HBR 轨道

用于完整展示 HBR 思想：

```text
--paper-sixview-tiles
--visual-pruning-mode p2d_mainline_sixview
# 不加 --prune-target-tokens-after
```

在这个模式下，Level-1 路由器自行选择总预算：

```text
visual complexity → total_keep_ratio → total_keep_count
```

这是支持"平均预算更低 + 质量持平或更好"主张的正式行。384/153 两行用于在固定预算下做公平对比。

---

## 机制回顾

HBR 执行分三个阶段：

```text
1. 总预算路由（Total-budget routing）
   visual_complexity = mean(view_spread, patch_spread, visual_dispersion)
   total_keep_ratio  = min_keep + (max_keep - min_keep) * sigmoid(...)
   total_keep_count  = round(total_keep_ratio * total_tokens)

2. 视角分配（View allocation）
   视角分配权重由 view probability 和 patch focus 推出
   方向先验以 0.5 * direction_gate 混入
   total_keep_count 被分到六个 view_keep_counts

3. 视角内选择（In-view selection）
   每个视角用 relevance-seeded farway selection 选 token
```

DriveLMM-o1 的 adapter **只改变**视觉 token 如何分组到六个视角。HBR 的评分、预算、分配、选择公式**必须**与 P2D 主线保持共享。

---

## 当前实现状态

已落地：

- `--paper-sixview-tiles`：真 `6 × 256 = 1536` paper-matched 输入。
- `<c...>` 与 `<o...>` 相机标签都支持。
- `mlp1` 之后、LLM 之前的视觉剪枝路径。
- 视角容量感知分配：若某视角触达其 256-token 上限，剩余预算自动重新分配到其他视角。
- 方向先验混合方式对齐 P2D 主线：`0.5 * direction_gate`。

关键文件：

```text
evaluation/inference.py
models/drivelmmo1/src/pruning.py
scripts/run_drivelmmo1_pruning_suite.sh
```

---

## 当前冒烟结果

> **Caveat（2026-04-19）**：下表中 `p2d384_fixedalloc` 一行是在**方向先验改回 weak-prior 之前**跑出来的。不能作为最终 paper-matched 正式数字。改回 weak-prior 之后只用 `limit=7` 跑过 sanity check，**量级不足下结论**。新的 `limit=50/100` weak-prior 扫描待做 —— 见 [WORK_STATUS.md §4 Step 2](WORK_STATUS.md)。
> 该 run 目录已随 2026-04-19 清理被搬到 `results/legacy/`。

Run 根目录：

```text
results/legacy/hbr_migration_paper_matched_l20_0419153009
```

paper-matched 六视角输入下评测了 20 条。

| Run | Tokens | 备注 |
|---|---:|---|
| `full1536` | 1536 | paper-matched vanilla |
| `p2d384_fixedalloc` | 384 / 1536 | 容量感知分配修复后的 fixed |
| `p2d153` | 153 / 1536 | 极端压缩 |

分配修复后的路由自检：

```text
p2d384_fixedalloc:
  tokens_before unique: [1536]
  tokens_after unique:  [384]
  mean view_keep_counts: [58.9, 66.8, 64.8, 66.7, 63.8, 63.0]
  referenced_views nonempty: 8 / 20

p2d153:
  tokens_before unique: [1536]
  tokens_after unique:  [153]
  mean view_keep_counts: [28.9, 24.2, 23.1, 31.9, 22.8, 22.2]
  referenced_views nonempty: 8 / 20
```

同样 20 条样本上，用粗略的选择题解析器：

| Run | 粗略 MC 命中 |
|---|---:|
| `full1536` | 6 / 10 |
| `p2d384_fixedalloc` | 6 / 10 |
| `p2d153` | 7 / 10 |

这个解析器**只是快速冒烟**，不衡量 reasoning 质量、开放题正确性，也不是 GPT judge 打分。

定性观察：

- `384 / 1536` 大多能保留答案格式和场景整体理解，但一些开放题的对象会**漂**，偏离 full baseline 的选择。
- `153 / 1536` 能跑，有时仍能保住选择题答案，但可见更激进；在正式评测确认质量之前，应当作**极端预算行**对待。

当前实务判断：

```text
384 / 1536 是当前 paper-matched 主比较档。
153 / 1536 是极端压缩档。
Dynamic-HBR 还需单独跑，才能支撑"更低平均预算"的主张。
```

---

## 建议的实验矩阵

### Stage 1：Paper-Matched 冒烟

在 `limit=20` 下已部分完成。

```bash
export OMP_NUM_THREADS=1

conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63731 \
  evaluation/inference.py \
  --paper-sixview-tiles \
  --limit 20 \
  --visual-pruning-mode full \
  --emit-routing-meta \
  --out-dir results/paper_matched_l20/full1536
```

再用以下两组跑一遍：

```text
--visual-pruning-mode p2d_mainline_sixview --prune-target-tokens-after 384
--visual-pruning-mode p2d_mainline_sixview --prune-target-tokens-after 153
```

### Stage 2：Fixed 基线

在相同 token 预算下加 fixed 选择器：

```text
fixed384: paper-sixview 输入下，keep_ratio ≈ 0.25
fixed153: paper-sixview 输入下，keep_ratio ≈ 0.10
```

目的：

```text
相同最终预算下，HBR 分配/选择 vs 简单 fixed 剪枝
```

### Stage 3：Dynamic HBR

**不加** `--prune-target-tokens-after`：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63740 \
  evaluation/inference.py \
  --paper-sixview-tiles \
  --limit 50 \
  --visual-pruning-mode p2d_mainline_sixview \
  --probe-min-keep-ratio 0.055 \
  --probe-max-keep-ratio 0.13 \
  --probe-budget-center 0.72 \
  --probe-budget-scale 6.0 \
  --probe-relevance-temp 0.03 \
  --prune-selector-mode farway \
  --emit-routing-meta \
  --out-dir results/paper_matched_l50/dynamic_hbr
```

上报：

```text
mean tokens
p10 / p50 / p90 tokens
质量指标
```

若 DriveLMM-o1 的 CoT 因平均预算过低而掉，只调工作点，**不改方法**：

```text
min_keep_ratio
max_keep_ratio
budget_center
budget_scale
```

### Stage 4：正式评测

对下列 run 跑 `evaluation/evaluation_script.py`：

```text
full1536
fixed384
ours384
fixed153
ours153
dynamic_hbr
native_dynamic_full
native_dynamic_hbr
```

论文主表**优先使用 paper-matched 行**。Native-dynamic 行进消融或附录风格的表。

---

## 当前可以声称的范围

可以写：

```text
DriveLMM-o1 迁移在工程上可行。
Paper-matched 1536-token 分母已落地。
HBR 能在 384 / 153 tokens 下用精确的最终 token 数运行。
384 tokens 是当前最有希望的对比点。
```

**还不能**写：

```text
HBR 在 DriveLMM-o1 上打赢 Prune2Drive。
HBR 在 153 tokens 下提升 reasoning 质量。
Dynamic HBR 在更低平均预算下反而拿到更高质量。
```

这些需要正式评测结果。

---

## 已知风险

- `153 / 1536` 行可能保住部分选择题答案，但**开放题推理和对象选择会劣化**。
- paper-matched 六视角路径对 Prune2Drive 对比是公平的，但**不是** DriveLMM-o1 原生拼接 + dynamic 路径。
- 后排布局 `BACK_RIGHT | BACK | BACK_LEFT` 已由 `datasets/drivelmmo1/manifests/drivelmmo1_test_stitch_manifest.json` **确认**（见 WORK_STATUS.md §1 R2），不再是 open risk。
- 若 dynamic HBR 给 CoT 的 token 太少，校准时可能需要抬高 `min_keep_ratio` 或 `max_keep_ratio`。

---

## 下一步行动

在 `limit=50` 或 `limit=100` 上跑：

```text
full1536
fixed384
ours384
fixed153
ours153
dynamic_hbr
```

随后跑正式评测，并把指标表回填到本文档。
