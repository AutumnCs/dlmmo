# DriveLMM-o1 常用指令速查

面向"记不住参数、需要快速跑一次"的场景。更细的背景/原理见其他 docs。

---

## 0. 一次性环境准备

```bash
# 依赖装到 conda env p2d_fa4（已有的话跳过）
bash scripts/setup_env.sh

# 第三方 GPT judge relay 的 key/URL（只设一次，写到 gitignored .env）
cp .env.example .env        # 如果还没有
$EDITOR .env                # 填入 OPENAI_API_KEY / BASE_URL / judge 名
chmod 600 .env
```

每次开新 shell 要用评测时，推荐：

```bash
source scripts/setup_eval_env.sh   # 把 .env 灌进当前 shell
```

不过当前 `evaluation/evaluation_script.py` 也会自动读取项目根目录 `.env`，所以即使没先 `source`，评测脚本本身也能拿到 `OPENAI_API_KEY / OPENAI_BASE_URL / DRIVELMMO1_*`。`source scripts/setup_eval_env.sh` 的好处是你在当前 shell 里更容易手工检查和复用这些变量。

验证：打印 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY = <set, N chars>` 即 OK。

### 0.1 当前评测环境约束（很重要）

当前仓库的 GPT judge 通过第三方 OpenAI-compatible relay 调用。实测有两个现实约束：

1. relay 对并发比较敏感，评测默认应视为 **串行任务**；
2. 即使单线程，如果 relay / token 状态异常，也可能返回 `401`、`该令牌状态不可用`、长时间不返回或部分样本掉线。

因此当前建议：

```bash
DRIVELMMO1_EVAL_NUM_WORKERS=1
DRIVELMMO1_EVAL_MAX_RETRIES=5
DRIVELMMO1_EVAL_RETRY_BACKOFF=5.0
```

`evaluation/evaluation_script.py` 现已支持：

- 自动读取项目根目录 `.env`
- 单样本失败重试
- `progress.jsonl` 续评
- `failed.jsonl` 记录失败样本
- coverage 汇总

如果 relay 返回 `401` / `该令牌状态不可用`，这通常表示 **token / relay 状态不可用**，而不是本地模型推理逻辑出错。

---

## 1. 推理（`evaluation/inference.py`）

产出：`<out-dir>/DriveLMMo1_<timestamp>.json`，每条包含 `question / answer / gt_answers / id`，加 `--emit-routing-meta` 时再加 `routing`。

### 1.1 原生基线（与 DriveLMM-o1 发布设置一致）

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=1 --master_port=63668 \
  evaluation/inference.py \
  --dynamic --max-num 6 \
  --out-dir results/baseline_dynamic_max6
```

冒烟跑 1 条：加 `--limit 1`。

### 1.2 Prune2Drive 对齐基线（六视角分块，1536 tokens）

```bash
... evaluation/inference.py \
  --paper-sixview-tiles \
  --visual-pruning-mode full \
  --out-dir results/p2d_aligned_full_1536
```

### 1.3 主方法：P2D mainline sixview 剪枝

常用两档预算（token 预算直接指定）：

```bash
# 384 tokens (~25%)
... evaluation/inference.py \
  --paper-sixview-tiles \
  --visual-pruning-mode p2d_mainline_sixview \
  --prune-target-tokens-after 384 \
  --prune-selector-mode farway \
  --emit-routing-meta \
  --out-dir results/p2d_mainline_384

# 153 tokens (~10%)
... --prune-target-tokens-after 153 ... --out-dir results/p2d_mainline_153
```

### 1.4 Fixed / TopK / 其他消融

```bash
--visual-pruning-mode fixed --visual-keep-ratio 0.25      # 均匀保留 25%
--prune-selector-mode topk                                # 换 token 选择器
```

全消融套件一键跑：

```bash
bash scripts/run_drivelmmo1_pruning_suite.sh              # 产出到 results/pruning_suite/<case>/
LIMIT=5 bash scripts/run_drivelmmo1_pruning_suite.sh      # 每个 case 只跑 5 条
```

---

## 2. GPT Judge 评测（`evaluation/evaluation_script.py`）

产出：与输入同目录或指定路径的 `*_result.json` / `*_result.csv`，每条包含 12 维分数、`Overall Score`、`mcq`。

**前置**：项目根目录 `.env` 里设好 `OPENAI_API_KEY / BASE_URL / DRIVELMMO1_JUDGE_MODEL`。推荐先 `source scripts/setup_eval_env.sh`，但如果忘了，`evaluation/evaluation_script.py` 也会自动读取 `.env`。

当前默认 `DRIVELMMO1_EVAL_NUM_WORKERS=1`，judge 串行调用；只有显式覆盖这个环境变量时才会提高并发。对于 relay / 中转站环境，**不建议**提高并发。

### 2.1 对某个推理结果跑评测

```bash
# 可选：先把 .env 灌进当前 shell，便于检查变量
# source scripts/setup_eval_env.sh

DRIVELMMO1_RESULTS=results/p2d_mainline_384/DriveLMMo1_<ts>.json \
DRIVELMMO1_EVAL_JSON=results/p2d_mainline_384/eval.json \
DRIVELMMO1_EVAL_CSV=results/p2d_mainline_384/eval.csv \
DRIVELMMO1_EVAL_NUM_WORKERS=1 \
DRIVELMMO1_EVAL_MAX_RETRIES=5 \
DRIVELMMO1_EVAL_RETRY_BACKOFF=5.0 \
  conda run -n p2d_fa4 --no-capture-output \
  python evaluation/evaluation_script.py
```

结尾会打印 `MCQ Accuracy`、`Percentage of correct steps (normalized)` 和 coverage。若任务中断，可在相同 `DRIVELMMO1_EVAL_PROGRESS / _FAILED / _SUMMARY / _RESULTS` 路径下直接重跑，脚本会按 `progress.jsonl` 自动续评。

### 2.2 冒烟（只判 1 条）

先手工切一条到 `/tmp/one.json`（`python -c "import json; json.dump([json.load(open(X))[0]], open('/tmp/one.json','w'))"`），再把 `DRIVELMMO1_RESULTS` 指过去。

### 2.3 关于 judge 模型

- 上游论文 judge = `gpt-4o-mini`；当前中转站不提供，默认改为 `gpt-5.4-mini`。
- 含义：绝对分数与论文 Table 1 **不可直接并排**。要对比必须在当前 judge 下重跑 `prune2drive_aligned_full_1536` 作为本地参考线。
- 切回真 OpenAI 时把 `.env` 的 `DRIVELMMO1_JUDGE_MODEL` 改回 `gpt-4o-mini`，别的不用动。

---

## 3. 汇总表格（`evaluation/summarize_pruning_eval.py`）

把多个 run 的 eval JSON 拼成一张 Prune2Drive 风格表格。

```bash
conda run -n p2d_fa4 --no-capture-output python evaluation/summarize_pruning_eval.py \
  --run full:results/p2d_aligned_full_1536/eval.json:results/p2d_aligned_full_1536/DriveLMMo1_*.json:p2d_paper_vanilla \
  --run p2d_384:results/p2d_mainline_384/eval.json:results/p2d_mainline_384/DriveLMMo1_*.json:p2d_paper_25pct \
  --run p2d_153:results/p2d_mainline_153/eval.json:results/p2d_mainline_153/DriveLMMo1_*.json:p2d_paper_10pct \
  --out-md results/summary.md
```

语法：`--run name:eval_json[:predictions_json[:reference_key]]`。`reference_key` 可选；如上节所述，跨 judge 时 `delta_overall_vs_reference` 无意义，写汇总时可省掉 reference 字段。

---

## 4. 典型端到端循环（从 0 到表格）

```bash
source scripts/setup_eval_env.sh

# 1) 跑一组实验（比如 384 tokens）
RUN=p2d_mainline_384
conda run -n p2d_fa4 torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=1 --master_port=63680 \
  evaluation/inference.py \
  --paper-sixview-tiles --visual-pruning-mode p2d_mainline_sixview \
  --prune-target-tokens-after 384 --prune-selector-mode farway \
  --emit-routing-meta --out-dir results/$RUN

# 2) 找到刚生成的推理文件
PRED=$(ls results/$RUN/DriveLMMo1_*.json | tail -1)

# 3) 评测
DRIVELMMO1_RESULTS=$PRED \
DRIVELMMO1_EVAL_JSON=results/$RUN/eval.json \
DRIVELMMO1_EVAL_CSV=results/$RUN/eval.csv \
  conda run -n p2d_fa4 --no-capture-output python evaluation/evaluation_script.py

# 4) 汇总（多 run 时一起）
conda run -n p2d_fa4 --no-capture-output python evaluation/summarize_pruning_eval.py \
  --run $RUN:results/$RUN/eval.json:$PRED \
  --out-md results/$RUN/summary.md
```

---

## 5. 疑难速查

| 症状 | 排查 |
|---|---|
| `No module named 'pandas'` | 用 `conda run -n p2d_fa4 python ...` 而不是裸 `python` |
| `model_not_found` | 中转站换了模型名；`curl -s -H "Authorization: Bearer $OPENAI_API_KEY" $OPENAI_BASE_URL/models` 查看列表 |
| `401` / `该令牌状态不可用` | token / relay 状态不可用，不是推理逻辑错误；先确认中转站可用性，再继续 judge |
| progress 不涨但进程还在 | 往往是 relay 请求挂住；优先保持 `DRIVELMMO1_EVAL_NUM_WORKERS=1`，必要时中断后按相同 progress 文件续跑 |
| `KeyError: 'mcq'` 崩栈 | 所有 judge 调用都失败、`results=[]`；先用 1 条冒烟确认 judge 通了再跑全量 |
| `--max-num` 改大导致分数异常 | 保持 6（来自权重配置 `max_dynamic_patch`）；别用 12 |
| eval JSON 里键是 `Commonsense Reasoning` 而不是 `Commonsense` | 当前中转站不强制 OpenAI `strict` json_schema；切回官方 `gpt-4o-mini` 会变回 `Commonsense` |
