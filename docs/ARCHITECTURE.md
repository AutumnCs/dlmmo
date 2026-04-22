# 模块配合思路

这份文档解释**各目录各脚本在一次完整实验循环里扮演什么角色**，以及数据和配置如何在它们之间流动。细节设计见各专题 docs，这里只画骨架。

---

## 顶层数据/配置流

```
    ┌────────────────────────────────────────────────┐
    │   models/drivelmmo1/           (模型代码+权重)  │
    │   datasets/drivelmmo1/         (标注+多视角图)  │
    │   .env (gitignored)            (judge key/URL) │
    └────────────────────────────────────────────────┘
                │
                ▼
 ┌───────────────────────────┐
 │ evaluation/inference.py   │  ← torchrun 入口；吃标注+图像+剪枝开关
 │  ├─ DriveLMMo1Dataset     │     产生 per-item 的推理输入
 │  ├─ VisualPruningConfig   │     token 组织器（主方法在此启用）
 │  └─ InternVLChatModel     │     generate()
 └───────────────────────────┘
                │
                ▼
 results/<run>/DriveLMMo1_<ts>.json   ← 每条：question, answer, gt_answers, id, [routing]
                │
                ▼ (source scripts/setup_eval_env.sh)
 ┌────────────────────────────────────┐
 │ evaluation/evaluation_script.py   │ ← OpenAI-兼容 judge（默认 gpt-5.4-mini）
 │  ├─ 系统 prompt: 12 维 rubric      │     对每条推理 vs GT 打分
 │  ├─ json_schema 强约束结构化输出   │
 │  └─ MCQ 支线：idx 尾号 ∈ {2,3,4,5,8}│
 └────────────────────────────────────┘
                │
                ▼
 results/<run>/eval.json  +  eval.csv   ← 每条 12 分 + Overall + mcq
                │
                ▼
 ┌────────────────────────────────────┐
 │ evaluation/summarize_pruning_eval.py│ ← 多 run 聚合成 md/csv/json
 │  ├─ 5 项关键指标 + Final Acc       │
 │  ├─ 可选 PRUNE2DRIVE_REFERENCES     │
 │  └─ keep_ratio / tokens_before-after│ ← 来自 --emit-routing-meta
 └────────────────────────────────────┘
                │
                ▼
 results/<run>/summary.md  (论文表格素材)
```

---

## 各模块职责

### `models/drivelmmo1/`
原始 InternVL 模型代码（`src/`）+ 权重（`weights/`）+ 训练产物（`training_artifacts/`）。
- 运行时从 `models.drivelmmo1.src` import，不走 `trust_remote_code`。
- **与剪枝耦合点**：`src/pruning.py` 暴露 `VISUAL_PRUNING_MODES` 和 `VisualPruningConfig`。inference.py 通过这两个类决定 `extract_feature()` 后如何组织 token；视觉塔和 LLM 本身不动。详见 [DRIVELMMO1_PRUNING.md](DRIVELMMO1_PRUNING.md)。

### `datasets/drivelmmo1/`
- `annotations/DriveLMMo1_TEST.json` / `.jsonl`：基准标注，含 `idx / question / steps / final_answer`。
- `images/multiview_val/`：拼接 2×3 多视角 PNG，推理默认读这个。
- `images/nuscenes_test_images/`：原始 nuScenes JPG 缓存，拼接图的来源。
- `manifests/`：提取/拼接时的日志，便于追溯。

### `evaluation/`
| 文件 | 角色 |
|---|---|
| `prepare_data_internvl.py` | JSON → JSONL，InternVL 推理需要 JSONL |
| `inference.py` | torchrun 入口，主实验在这里跑；所有剪枝开关通过 `--visual-pruning-mode` 等 CLI 注入 |
| `demo.py` | 单张图调试/交互演示，不进入评测流水线 |
| `evaluation_script.py` | GPT judge 打分，对齐 DriveLMM-o1 官方 + Prune2Drive 附录；**不应修改打分逻辑**，只接 env-var |
| `summarize_pruning_eval.py` | 多 run 聚合；`PRUNE2DRIVE_REFERENCES` 是论文 Table 1 原数，**跨 judge 时 delta 无意义**，靠 `--run name:eval:pred:refkey` 决定是否引用 |

### `scripts/`
| 文件 | 角色 |
|---|---|
| `setup_env.sh` | conda env `p2d_fa4` 的依赖校准（pandas/openai/transformers 等） |
| `setup_eval_env.sh` | `source` 来把项目 `.env` 灌进当前 shell，给 `evaluation_script.py` 用 |
| `download_weights.sh` | 权重下载 |
| `fa4_smoke.py` | FA4/FlexAttention 后端冒烟 |
| `run_drivelmmo1_pruning_suite.sh` | 一把跑掉 9 组剪枝对比 |

### `results/`
每个子目录 = 一次 run。

- `results/legacy/`：**2026-04-19 之前的所有 run**。混合了旧 prior、不同 judge、不同口径，不可直接作为论文数字引用。结构保留以便追溯，命名约定见该目录下的 36 个子目录前缀（`baseline_*` / `hbr_migration_*` / `check_user_pruning_effect_*` / `fa4_*` / `sdpa_*` / `smoke_*`）。
- `results/<run-name>/`（根目录下其他）：**当前轨道的正式 run**。新 run 建议命名带上关键标签（预算 + judge + 口径），例如 `ours384_weakprior_g54m`。

每个 run 内至少有：`DriveLMMo1_<ts>.json`（推理），评测后加：`eval.json / eval.csv`。

### `docs/`
| 文件 | 定位 |
|---|---|
| `DRIVELMMO1_BASELINE.md` | 原始基线怎么跑、目录布局 |
| `DRIVELMMO1_ATTENTION_FA4.md` | FA4/FlexAttention 后端选择 |
| `DRIVELMMO1_PRUNING.md` | 视觉剪枝在 DriveLMM-o1 上的集成点 |
| `PAPER_METHOD_GUIDELINES.md` | 论文方法口径（主方法只能一套） |
| `HBR_MIGRATION_DRIVELMMO1.md` | HBR 从 P2D repo 的迁移记录 |
| `HBR_EXPERIMENTS_DRIVELMMO1.md` | HBR 实验记录 |
| `USAGE.md` | 常用指令速查（本目录同级） |
| `ARCHITECTURE.md` | 本文件 |
| `WORK_STATUS.md` | 工作现状 + 下一步排序（会随实验进度滚动更新） |

---

## 关键设计约束

1. **评测脚本忠实于上游**：`evaluation_script.py` 和上游 `mbzuai-oryx/DriveLMM-o1` 逐行一致（只加了 env-var 化），为的是与论文 Table 1 可比。**不要改打分逻辑**。
2. **主方法只能有一套公式**：`VisualPruningConfig` 是唯一入口。见 `PAPER_METHOD_GUIDELINES.md` 第 13 条，DriveLMM-o1 在主方法里只能作为 token-organization adapter，禁止在此写第二套剪枝算法。
3. **Judge 一致性**：同一篇论文/同一张表的 run 必须用**同一个 judge 模型**。当前因中转站限制改用 `gpt-5.4-mini`，比较 reference 时要在同 judge 下重跑 baseline。
4. **inference.py 的 `--max-num 6` 不可随意改**：来自权重配置 `max_dynamic_patch: 6`，改大会让动态切片分布偏离训练时设置。
5. **`results/` 内容只进不出**：每个 run 是一次不可复现的实验快照（GPU 噪声、judge 噪声、API 抖动），别清理，也别重命名。
