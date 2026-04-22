# 论文方法统一口径

本文档用于约束后续 DriveLMM-o1 适配、实验表格和论文写法，核心目标是：**论文中只能有一套剪枝公式和一条主方法线**。不同模型之间只允许存在输入 token 组织方式的 adapter，不能把 DriveLMM-o1 写成另一套方法。

## 一句话原则

主方法必须始终是：

```text
Question cue
-> clean visual-soft text anchor
-> view-level probability
-> patch/token-level relevance
-> visual complexity budget routing
-> view-wise budget allocation
-> relevance-seeded farway selector
```

所有模型都使用同一套 routing core。LLaVA/SigLIP 和 DriveLMM-o1/InternVL 的区别只在于如何把视觉 token 组织成六个 camera-view token group。

## Paper-Facing 主线来源

当前论文主线以 P2D research 里的最新 mainline 为准：

```text
/root/autodl-fs/P2D_research/research/question_cues/extractor.py
/root/autodl-fs/P2D_research/research/budget_routing/mainline_core.py
/root/autodl-fs/P2D_research/research/budget_routing/probe_v2.py
```

入口函数是：

```text
build_probe_v2_calibrated_clean_routing()
```

它委托给：

```text
_build_frozen_mainline_routing()
```

DriveLMM-o1 中的 `p2d_mainline_sixview` 必须对应这条主线，而不是 legacy variant、临时 heuristic 或针对 DriveLMM-o1 的特殊算法。

## 主方法不允许改变的部分

下面这些属于论文主公式，默认实验不能改：

```text
1. Question cue extractor
2. Clean anchor construction
3. Visual-soft reweighted text anchor
4. View score and patch score computation
5. Direction prior as soft log-bias
6. View probability from softmax
7. Patch probability from softmax
8. Visual complexity = view spread + patch spread + visual dispersion
9. Sigmoid budget routing
10. View allocation from view probability, patch focus, and direction prior
11. View-wise token selection using relevance/farway
```

也就是说，主方法不能额外加入：

```text
collision/front/lane/pedestrian/barrier 等关键词 boost
某个数据集或某类问题的 if-else
针对 DriveLMM-o1 的单独 view prior 规则
手写安全对象列表
根据 ground truth 或题型泄漏设计的预算规则
```

如果某个改动无法用 P2D routing core 统一解释，就不能进入主方法。

## 统一公式的抽象

论文中可以把输入表示为六个视角的 token group：

```text
V = {V_1, V_2, ..., V_6}
```

其中每个 `V_i` 是一个 camera view 的视觉 token 集合。

对问题 `q` 提取 cue：

```text
c = Cue(q)
```

构造 clean anchor：

```text
a = Anchor(q, c, V)
```

其中 `Anchor` 使用 visual-soft reweighting。它不是纯文本 embedding，而是用全局视觉 summary 对文本 token 权重做软重加权。

计算 view-level score：

```text
s_i = score(a, pool(V_i))
```

计算 patch/token-level relevance：

```text
r_{i,j} = score(a, v_{i,j})
```

得到 view probability：

```text
p_i = softmax((s_i + direction_bias_i) / tau)
```

得到 patch/token probability：

```text
u_{i,j} = softmax(r_{i,j} / tau)
```

计算复杂度：

```text
C = mean(view_spread, patch_spread, visual_dispersion)
```

预算路由：

```text
rho = rho_min + (rho_max - rho_min) * sigmoid(beta * (C - gamma))
B = round(rho * total_tokens)
```

分配视角预算：

```text
w_i = combine(p_i, focus_i, direction_prior_i)
B_i = Allocate(B, w_i)
```

最终在每个视角内选 token：

```text
S_i = Select(V_i, r_i, B_i)
```

拼接得到最终视觉 token：

```text
S = concat(S_1, ..., S_6)
```

这套公式必须同时覆盖 LLaVA/SigLIP 和 DriveLMM-o1/InternVL。DriveLMM-o1 不应拥有第二套公式。

## DriveLMM-o1 只允许作为 Token Adapter

DriveLMM-o1 的特殊性是输入不是六张独立图，而是 stitched multiview PNG 加 InternVL dynamic patching。

因此 DriveLMM-o1 adapter 只能做这件事：

```text
stitched dynamic InternVL tokens -> six camera-view token groups
```

具体来说：

```text
InternVL extract_feature(pixel_values)
-> [num_patches, 256, hidden]
-> flatten to visual tokens
-> 根据 stitched 3x2 camera layout 和 dynamic patch 坐标映射到六个 view
-> 交给同一套 P2D routing core
```

这个 adapter 不改变：

```text
模型权重
视觉塔
语言模型
训练目标
attention 实现
P2D routing 公式
```

它只解决“不同 VLM 的视觉 token 怎样变成六视角 token group”的输入组织问题。

## 主表允许使用的配置

主表建议只使用以下配置：

```text
--visual-pruning-mode p2d_mainline_sixview
--probe-relevance-temp 0.03
--probe-min-keep-ratio 0.055
--probe-max-keep-ratio 0.13
--probe-budget-center 0.72
--probe-budget-scale 6.0
--prune-selector-mode farway
```

如果需要和 Prune2Drive 表格对齐 token 预算，可以使用：

```text
--prune-target-tokens-after 153
--prune-target-tokens-after 384
```

这个参数只固定最终视觉 token 数，方便 paper-budget comparison。它不改变 view score、patch score、budget allocation 和 selector 的公式，因此可以进入 paper-matched 主表。

## 只能放入消融或附录的配置

`--prune-view-relevance-temp` 允许视角级 softmax 温度独立于 patch/token 级 `--probe-relevance-temp`。主线默认 0（两级共用温度）与 P2D core 完全一致；若把它调成非 0 值，就属于 adapter 消融，只能进 Appendix / Adapter Sensitivity，不放主表。

如果将来要把它纳入主方法，必须先回到 P2D_research，把同样逻辑也用于 LLaVA/SigLIP 主线，使其成为所有模型共享的统一公式。

## 不推荐的改进方向

为了避免方法变成 trick，下面这些方向不建议做：

```text
按问题关键词手写 view boost
按选项类型手写预算
按 DriveLMM-o1 错例手工补某个视角
按 benchmark 类别设置不同超参
在测试集上调 floor/smoothing/temperature
只报告对自己有利的 token baseline
```

这些会削弱论文说服力，即使短期分数变好，也容易被审稿人看成 rule-based patch。

## 推荐的改进方向

如果要提升效果，同时保持一套公式，优先做这些：

### 1. 校准 P2D Core 的已有超参

允许在 held-out calibration split 上校准：

```text
relevance_temp
min_keep_ratio
max_keep_ratio
budget_center
budget_scale
farway_seed_ratio
```

这些本来就在 P2D core 内，不构成第二套方法。注意不能用测试集调参。

### 2. 改进 P2D_research 主线本身

如果要加新模块，先加到 `/root/autodl-fs/P2D_research/research/budget_routing/mainline_core.py` 的统一主线里，再同步到 DriveLMM-o1。

例如：

```text
更稳定的 visual-soft anchor
更好的 patch focus summary
统一的 global-token handling
统一的 relevance + diversity selector
```

关键条件是：这些改动必须对所有模型共用，而不是 DriveLMM-o1-only。

### 3. 做 Selector 消融

可以比较：

```text
farway
topk
relevance-seeded farway
```

但论文主方法只选一个。其他 selector 放 ablation。

### 4. 做 Budget 对齐实验

为了和 Prune2Drive 表格比较，允许报告：

```text
paper153
paper384
native_dynamic_10pct
native_dynamic_25pct
```

其中 `paper153/paper384` 用于和 Prune2Drive 论文表格对齐；`native_dynamic_*` 用于说明 DriveLMM-o1 原生 dynamic patching 下的实际收益。

## 评测表格组织

建议论文至少有两张表。

### Table 1: Paper-Budget Matched

目的：和 Prune2Drive 表格正面比较。

```text
Method                    Visual Tokens    Risk    Traffic    Scene    Relevance    Missing    Overall
DriveLMM-o1 Vanilla        1536
Prune2Drive 25%             384
Ours paper384               384
Prune2Drive 10%             153
Ours paper153               153
```

注意：如果 Prune2Drive 未开源 DriveLMM-o1 代码，论文中只能说“match reported token budget and evaluation metrics”，不能说“exactly reproduce their implementation”。

### Table 2: Native Dynamic DriveLMM-o1

目的：证明没有破坏 DriveLMM-o1 原生 stitched multiview + dynamic patching 优势。

```text
Method                    Visual Tokens    Keep Ratio    Overall    Final Acc    Speed/Memory
Full dynamic               about 1024       100%
Fixed 25%
Fixed 10%
Ours dynamic 25%
Ours dynamic 10%
```

这张表是实际工程价值；Table 1 是论文对标价值。

## 论文措辞边界

推荐措辞：

```text
We use the same P2D routing core across models.
For DriveLMM-o1, we introduce only a token-organization adapter that maps stitched InternVL dynamic tokens into six camera-view token groups.
We match Prune2Drive's reported DriveLMM-o1 token budgets for paper-budget comparison.
```

避免措辞：

```text
We exactly reproduce Prune2Drive's DriveLMM-o1 implementation.
```

因为 Prune2Drive 没有公开对应代码，这句话风险太高。

也避免：

```text
We design special rules for DriveLMM-o1.
```

这会破坏统一方法口径。

## 当前工程对应关系

DriveLMM-o1 适配代码：

```text
models/drivelmmo1/src/pruning.py
models/drivelmmo1/src/modeling_internvl_chat.py
evaluation/inference.py
```

论文主线模式：

```text
--visual-pruning-mode p2d_mainline_sixview
```

Paper-budget 对齐：

```text
--prune-target-tokens-after 153
--prune-target-tokens-after 384
```

评测汇总：

```text
evaluation/evaluation_script.py
evaluation/summarize_pruning_eval.py
```

批跑脚本：

```text
scripts/run_drivelmmo1_pruning_suite.sh
```

## 最终检查清单

每次改方法前先检查：

```text
[ ] 这个改动是否也能用于 P2D_research 的 LLaVA/SigLIP 主线？
[ ] 是否改变了 P2D routing core 的公式？
[ ] 如果改变公式，是否已经同步回 P2D_research 主线？
[ ] 是否引入了 DriveLMM-o1-only heuristic？
[ ] 是否使用了测试集调参？
[ ] 是否能在 paper153/paper384 下公平比较？
[ ] 是否保留 native dynamic 表说明真实 DriveLMM-o1 场景？
```

如果答案不清楚，先不要把它写进主方法。
