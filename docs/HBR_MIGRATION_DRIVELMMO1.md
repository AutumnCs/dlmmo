# HBR 到 DriveLMM-o1 的迁移口径

> 目标：把 P2D_research 里免训练的分层预算路由器（HBR）
> 迁移到 DriveLMM-o1（InternVL2.5-8B + LoRA + 思维链）。
> 当前结论：方法本体不变，DriveLMM-o1 侧只承担视觉 token 组织适配器的角色。

---

## 0. 当前结论

迁移方向仍然合理。DriveLMM-o1 的差异主要来自输入组织层面：

| 维度 | P2D / DriveMM 主线 | DriveLMM-o1 适配 |
|---|---|---|
| 视觉输入 | 6 张独立相机图 | 1 张拼接后的 3×2 大图 + InternVL 动态切块 |
| 视觉 token | 每视角 729 个 × 6 视角 | 每切块 256 个 × 切块数 |
| 常见原生动态 token 数 | 4374 | 1024（即 3 个局部切块 + 1 个缩略图） |
| 路由接入位置 | 投影器之后、进入 LLM 之前 | `extract_feature()` 里 `mlp1` 输出之后、替换 `<IMG_CONTEXT>` 之前 |
| 方法公式 | 一级总预算 + 二级视角分配 | 不变 |
| 需要改动的部分 | 图像编码和视角切分接口 | 拼接图的动态 token → 六路相机视角 token 组 |

当前 DriveLMM-o1 工程已经采用本地 fork：

```text
/autodl-fs/data/DriveLMM-o1/models/drivelmmo1/src/modeling_internvl_chat.py
/autodl-fs/data/DriveLMM-o1/models/drivelmmo1/src/pruning.py
/autodl-fs/data/DriveLMM-o1/evaluation/inference.py
```

这版实现不是直接在 `extract_feature()` 内硬剪，而是在 `chat()` 中完成剪枝：

```text
pixel_values
→ extract_feature()
→ mlp1 之后的 visual_features
→ prune_visual_features()
→ 改写 <IMG_CONTEXT> 的数量
→ generate(visual_features=...)
```

这条路径比运行时 monkey-patch 更清晰，也能保持 `full` 基线不变。

---

## 1. 拼接布局口径

当前 DriveLMM-o1 拼接图像常见尺寸为 `2400 × 900`，对应 3 列 × 2 行。

目前采用的布局口径是：

```text
顶行：FRONT_LEFT | FRONT | FRONT_RIGHT
底行：BACK_RIGHT | BACK  | BACK_LEFT
```

也就是代码中的：

```python
STITCHED_VIEW_CELLS = {
    (0, 0): "front_left",
    (0, 1): "front",
    (0, 2): "front_right",
    (1, 0): "rear_right",
    (1, 1): "rear",
    (1, 2): "rear_left",
}
```

注意：早期草稿里曾写成 `BACK_LEFT / BACK / BACK_RIGHT`，那只是待核假设，
不应再作为当前的实现口径。

**布局已确认**（2026-04-19，见 [WORK_STATUS.md §1 R2](WORK_STATUS.md)）：
`datasets/drivelmmo1/manifests/drivelmmo1_test_stitch_manifest.json` 对样本
`e7ef..._b10f...` 明确记录顺序为 `FRONT_LEFT / FRONT / FRONT_RIGHT /
BACK_RIGHT / BACK / BACK_LEFT`。论文中 direction-aware allocation 的描述
以该 manifest 为准，不再是"肉眼猜"。

---

## 2. 动态切块到视角的适配器

DriveLMM-o1 不再天然拥有六段连续的视角 token。适配方式是：

1. `dynamic_preprocess()` 按拼接图的长宽比切出若干局部切块。
2. `extract_feature()` 对每个切块输出 256 个 `mlp1` 之后的视觉 token。
3. 根据切块在拼接图中的空间坐标以及 token 的局部坐标，反推每个 token 属于哪个视角单元。
4. 聚合为 P2D 需要的六组 token：

```text
front, front_left, front_right, rear, rear_left, rear_right
```

当前基线配置：

```text
use_thumbnail: True
max_dynamic_patch: 6
force_image_size: 448
patch_size: 14
downsample_ratio: 0.5
```

对常见 `2400 × 900` 的拼接图，`--dynamic --max-num 6` 通常得到：

```text
3 个局部切块 + 1 个缩略图 = 4 × 256 = 1024 个视觉 token
```

这与 Prune2Drive 表格里 `1536 = 6 × 256` 的口径不同。迁移评测时要分清两条轨道：

- **paper-matched 轨道**：用 `--paper-sixview-tiles` 把 stitched 图切成 6 个相机 tile，
  让 vanilla 真实变成 `1536 = 6 × 256` token，再用 `--prune-target-tokens-after`
  对齐 Prune2Drive 表格预算。
  如果主目标是与改造过 DriveLMM-o1 的 Prune2Drive 比较，这条应作为主对比。
- **native-dynamic 轨道**：保留 DriveLMM-o1 原生拼接加动态切块的优势，常见基线是 1024 token，
  适合作为补充消融。

如果 Prune2Drive 表格把 `1536 = 6 × 256` 作为 DriveLMM-o1 视觉 token 的基准，则优先使用：

```text
--paper-sixview-tiles              # vanilla = 6 × 256 = 1536
--prune-target-tokens-after 384   # 1536 的 25%
--prune-target-tokens-after 153   # 1536 的约 10%
```

汇报时不要把 native-dynamic 实测约 1024 token 的分母和 Prune2Drive 的
1536 token 分母混进同一张速度／保留率表。和 Prune2Drive 主比时，vanilla、
384、153 三行都应打开 `--paper-sixview-tiles`。

---

## 3. 缩略图口径

> **适用范围：native-dynamic 轨道**（`--dynamic --max-num 6` 且未开 `--paper-sixview-tiles`）。paper-matched 轨道直接走六 camera tile × 256 tokens，不调用 `dynamic_preprocess`，**没有 thumbnail 概念**。下面的消融只出现在 native-dynamic 表里，不进 paper-matched 主表。

早期方案建议缩略图不参与二级分配，或者单独保留。当前 DriveLMM-o1 native-dynamic 实现采用另一种口径：

```text
缩略图也按拼接图空间坐标拆回六个视角
```

这不是方法变化，而是适配器选择。它的好处是保持所有视觉 token 都进入同一套 P2D 路由核心；
风险是缩略图的全局上下文会和局部 token 一起竞争预算。

建议后续做一个小消融（**native-dynamic only**）：

| 方案 | 说明 | 用途 |
|---|---|---|
| spatial-thumbnail | 当前实现，缩略图按空间拆入六视角 | 主线候选 |
| keep-thumbnail | 缩略图单独全量保留，只剪局部切块 | 保守上界 |
| fixed-thumbnail | 缩略图固定保留比例 | 中间折中 |

在做完该消融之前，文档和主表都不要声称"缩略图已经被单独保留"。

---

## 4. 方向先验提取的 DriveLMM-o1 差异

DriveLM / P2D 旧数据常见的对象标签形式：

```text
<c1,CAM_FRONT,...>
```

DriveLMM-o1 测试集实际使用的形式：

```text
<o1,CAM_FRONT,...>
```

当前需要统一正则口径：

```python
r"<[co]\d+,(CAM_[A-Z_]+),([0-9.]+),([0-9.]+)>"
```

否则 DriveLMM-o1 中带 `CAM_*` 的问题无法进入"显式被引用视角"的先验。
在已检查的测试集里：

```text
问题总数：4634
含 CAM_ 的问题：1598
<c...> 命中：0
<o...> 命中：1598
```

这属于迁移必须补齐的接口差异，不是新方法。

---

## 5. 路由接入位置

DriveLMM-o1 的安全剪枝点是：

```text
vision_model
→ 去掉 CLS
→ pixel_shuffle
→ mlp1
→ 视觉 token 剪枝
→ 替换 <IMG_CONTEXT>
→ language_model.generate
```

对应当前代码：

```text
/autodl-fs/data/DriveLMM-o1/models/drivelmmo1/src/modeling_internvl_chat.py
```

关键事实：

- `extract_feature()` 返回 `[num_patches, 256, hidden]` 的 `mlp1` 之后的视觉特征。
- `chat()` 在生成提示词之前，根据剪枝后的 token 数量改写 `<IMG_CONTEXT>` 的数量。
- `generate()` 直接使用剪枝后的 `visual_features`，不会再次过视觉塔编码。

因此文档里不再推荐运行时 monkey-patch 作为主路径。monkey-patch 只适合快速实验，
当前工程主路径应使用本地 fork。

---

## 6. 超参数口径

P2D 主线超参数可作为初始值，但不应声称已经完成 DriveLMM-o1 上的校准：

```text
relevance_temp = 0.03
min_keep_ratio = 0.055
max_keep_ratio = 0.13
budget_center  = 0.72
budget_scale   = 6.0
```

DriveLMM-o1 的嵌入空间、思维链输出和动态切块都不同，后续需要小样本重扫。
建议顺序：

1. 先固定选择器，扫 `budget_center` 和 `budget_scale`。
2. 再调 `min_keep_ratio` 和 `max_keep_ratio`。
3. 最后调 `relevance_temp`，以及可选的 `view_relevance_temp`。
4. 单独检查思维链推理分数和最终答案准确率是否同向下降。

初版如果质量不稳，可以把 `min_keep_ratio` 抬到 0.10 做保守点。

---

## 7. 推进顺序

当前不再是从零迁移，DriveLMM-o1 已经有可运行路径。下一步应按如下顺序：

| 步骤 | 状态 | 说明 |
|---|---|---|
| S1. 基线 `full` 跑通 | 已有 | native 用 `--dynamic --max-num 6`，Prune2Drive 主比用 `--paper-sixview-tiles` |
| S2. `mlp1` 之后的剪枝接入点 | 已有 | `chat()` 中剪枝并改写 `<IMG_CONTEXT>` |
| S3. 六视角适配器 | 已有 | 使用拼接布局 + 动态切块坐标 |
| S4. 对齐 `<o...>` 标签 | 已做 | 正则已兼容 `<c...>` 和 `<o...>` |
| S5. 布局的官方确认 | 已做 | 由 `drivelmmo1_test_stitch_manifest.json` 定版：底行右后／后／左后 |
| S6. 路由元信息冒烟 | 待做 | 查看 `referenced_views` 和 `view_keep_counts` |
| S7. 缩略图消融 | 待做 | spatial 对比 keep 对比 fixed |
| S8. 小样本调参 | 待做 | 50–100 条即可先看趋势 |
| S9. 全量评测 | 待做 | paper-matched 主对比 + native-dynamic 补充消融 |

---

## 8. 写作口径

论文和项目文档应统一描述为：

```text
对于 DriveLMM-o1，我们只引入一个视觉 token 组织适配器，
把拼接后的 InternVL 动态 token 映射到六路相机视角的 token 组。
HBR 的打分、总预算路由、视角分配和 token 选择公式全部保持不变。
```

不要写成：

```text
我们为 DriveLMM-o1 设计了一种新的剪枝算法。
```

也不要把 DriveLMM-o1 原生动态情况下约 1024 个 token 的基线
和外部 `6 × 256 = 1536` token 的口径直接混进同一张速度／节省率表。
