# 工作现状

最后更新：2026-04-19

---

## 0. 工作范围（scope）

- 只讨论并调整 **DriveLMM-o1 adapter 与实验口径**。
- **P2D_research 主线不再顺手改**：最多只读、查文档、比对口径；主方法公式只能有一套（见 `PAPER_METHOD_GUIDELINES.md`）。

---

## 1. 已确认结论

### R1 — `--paper-sixview-tiles` 消掉 dynamic grid 是对齐 Prune2Drive 的最干净选择
严格产出 `6 cams × 256 tokens = 1536 tokens`，不走 `dynamic_preprocess`。比 native-dynamic 的 grid 反推稳。**Prune2Drive 对比一律走这条轨道**。

### R2 — 视角顺序以 stitch manifest 为准（已确认）
依据 `datasets/drivelmmo1/manifests/drivelmmo1_test_stitch_manifest.json`。
样本 `e7ef..._b10f...` 对应顺序：

```
top    : CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT
bottom : CAM_BACK_RIGHT | CAM_BACK  | CAM_BACK_LEFT
```

论文里写 direction-aware allocation 必须**基于 manifest 口径**，不能"肉眼猜"。paper-matched 轨道上该项可视为 confirmed。

### R3 — paper-matched 结构上简化 HBR（但超参仍要校准）
每 view 256 tokens，对称，HBR 回到类 DriveMM 六视角结构。工程优势明确。
**不等于超参无需校准**：backbone 从 SigLIP/DriveMM 换到 InternVL/DriveLMM-o1 后，visual similarity、dispersion、text-visual cosine 分布都会变——HBR 内部温度/阈值仍需在新 backbone 上扫。

### N2 — Thumbnail 只在 native-dynamic 轨道存在
`paper-matched` 不走 `dynamic_preprocess`，没有 thumbnail。任何"thumbnail 消融"都应标注 **native-dynamic only**。此修订只在 DriveLMM-o1 侧文档里做。

### N3 — Double image placeholder 不是问题（已关闭）
`DriveLMMo1_TEST.jsonl`：
- total: 4634
- questions_with_`<image>`: **0**

所以 `self.prompt + '\n<image>\n' + question` 不会 double。从待办移除。

---

## 2. 修正过的结论

### N1 — 默认动态预算在 paper-matched 下可能偏低（**而非偏高**）
limit=20 smoke 实测：

```
mean complexity       ≈ 0.681
budget_center (P2D)   = 0.72
sigmoid(6 * (0.681 - 0.72)) ≈ 0.44
keep_ratio = 0.055 + (0.13 - 0.055) * 0.44 ≈ 0.088
1536 * 0.088 ≈ 135 tokens (mean)
```

风险方向：默认 P2D 动态预算在 DriveLMM-o1 paper-matched 下平均落到 **130–150 tokens**，对 CoT 偏激进，可能伤 reasoning。
**行动**：paper-matched 单独扫 `budget_center / budget_scale / min_keep_ratio / max_keep_ratio`，目标是找预算下界不过度挤压 reasoning 的工作点。

### N4 — 必须同时记录 reasoning score 和 final answer accuracy
只看 final answer / 选择题字母不够。已观察：
- 384/1536：选择题粗略不差，但**开放题对象会漂**。
- 153/1536：更激进，**reasoning 质量风险更高**。

后续每一组评测都必须产出：
1. `Overall Score`（12 维 rubric 均值，对应 reasoning 质量）
2. `Final Answer Accuracy`（MCQ 子集）

若 reasoning score 掉得快于 final answer，说明需要更高 `min_keep_ratio` 或更高动态预算下界。

---

## 3. 当前效果（诚实版）

- ✅ 工程可行：paper-matched 1536 口径已打通。
- ✅ 最值得推进的主比较档：**384/1536**（约 25%）。
- ⚠️ 153/1536 能跑，但**当前只当 extreme compression 参考**，不宜作为主数字。
- ❌ "动态 HBR 以更低预算拿更高质量"的主张**尚未被证明**——需要单独扫预算才能表态。

### Caveat（已知污染）
- 之前 limit=20 的 `p2d384_fixedalloc` 是**改回 weak prior 之前**跑的 → **不可作为最终 0.5 prior 正式结果**。
- 改回 weak prior 后只用 limit=7 确认过方向分配逻辑正常，**量级不足以下结论**。
- 现有 `results/legacy/` 下所有 run 与上述 caveat 和当前 judge 口径（`gpt-5.4-mini`，2026-04-19 切换）混在一起，不建议直接引用数字。

---

## 4. 下一步排序

### Step 1 — DriveLMM-o1 文档微调（本次已做一部分）
- [x] R2：manifest 口径写清（见 §1）
- [x] N2：thumbnail 标成 native-dynamic only
- [x] N3：从待办移除
- [x] N4：reasoning + final answer 双指标约束写入执行单

### Step 2 — 重跑 weak-prior paper-matched（limit=50 或 100）
跑这六条 run，全部走 `--paper-sixview-tiles`，judge 统一 `gpt-5.4-mini`：

| run | 模式 | 预算 |
|---|---|---|
| `full1536` | `--visual-pruning-mode full` | 1536 |
| `fixed384` | `--visual-pruning-mode fixed` | keep_ratio 0.25 |
| `ours384` | `p2d_mainline_sixview` + weak prior | `--prune-target-tokens-after 384` |
| `fixed153` | `--visual-pruning-mode fixed` | keep_ratio 0.10 |
| `ours153` | `p2d_mainline_sixview` + weak prior | `--prune-target-tokens-after 153` |
| `dynamic_hbr` | `p2d_mainline_sixview` + 动态预算 | P2D 默认 min/max 先跑一轮 |

每个 run 都必须：推理 → judge 评测 → summarize 聚合。`reasoning score` 和 `final answer accuracy` 一起记。

### Step 3 — 对 dynamic_hbr 单独扫预算
目标**不是盲目降 token**，而是找：

- **工作点 A**："mean tokens < 384 且质量接近/超过 fixed384" ——证明动态预算的价值。
- **工作点 B**："mean tokens 介于 153–384 但质量明显比 fixed 更稳" ——证明动态预算的鲁棒性。

扫描维度（在 paper-matched 下）：
- `--probe-budget-center` (当前默认 0.72，paper-matched 实测 complexity 均值 0.681，往下调能把 keep_ratio 拉回中段)
- `--probe-budget-scale` (当前 6.0；减小 → 曲线更平，预算波动更小)
- `--probe-min-keep-ratio` / `--probe-max-keep-ratio` (当前 0.055 / 0.13；paper-matched 下可能要整体上移)

建议一次最多改两个维度，避免混淆因素。

---

## 5. 执行单（写死的约束）

做任何新 run 前确认：

- [ ] 走 `--paper-sixview-tiles`（除非显式对比 native-dynamic）
- [ ] `--max-num 6`（`--paper-sixview-tiles` 下实际无效，但不要显式传 12）
- [ ] weak-prior 配置（而非旧的 0.5 prior）
- [ ] 评测 judge = **当前 `.env` 里的同一个**（当前：`gpt-5.4-mini`）；run name 里带 judge 名能避免未来混淆，如 `ours384_g54m`
- [ ] 推理 JSON 里包含 `routing` 元信息（`--emit-routing-meta`），否则 `summarize_pruning_eval.py` 的 keep_ratio/tokens 列为空
- [ ] 输出：`Overall Score` + `Final Answer Accuracy` 两个都看

不要把跨 judge 的数字直接并排放到同一张表里。
