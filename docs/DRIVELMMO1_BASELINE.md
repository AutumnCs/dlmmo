# DriveLMM-o1 基线说明

本仓库首先将 DriveLMM-o1 作为本地 InternVL2.5 风格的基线保持可运行状态。加速与剪枝功能是在该基线之上的可选开关，不是正确性的必要条件。

**工作现状与当前正在推进的对比轨道见 [WORK_STATUS.md](WORK_STATUS.md)；常用指令速查见 [USAGE.md](USAGE.md)。**

Attention / FA4 后端选择见 [DriveLMM-o1 Attention / FA4 说明](DRIVELMMO1_ATTENTION_FA4.md)。

## 本地目录结构

```text
models/drivelmmo1/src/                # 本地 InternVL/InternLM 模型代码
models/drivelmmo1/weights/            # 配置、分词器、safetensors 分片
models/drivelmmo1/training_artifacts/ # 发布时遗留的训练产物
datasets/drivelmmo1/annotations/      # 基准 JSON 和 JSONL 文件
datasets/drivelmmo1/images/           # 拼接和提取的 nuScenes 图像
evaluation/                           # 推理、数据准备、评估脚本
scripts/                              # 配置和下载辅助脚本
```

模型不再依赖 `trust_remote_code=True`。运行时从 `models.drivelmmo1.src` 导入代码，预训练资产从 `models/drivelmmo1/weights` 加载。

## 模型路径

```python
from models.drivelmmo1.src import InternVLChatModel, InternLM2Tokenizer

weights_path = "./models/drivelmmo1/weights"
model = InternVLChatModel.from_pretrained(weights_path, use_flash_attn=True)
tokenizer = InternLM2Tokenizer.from_pretrained(weights_path, use_fast=False)
```

这种分离比原始 Hugging Face 快照更清晰，因为源码、权重和训练产物各有不同的用途。`weights` 目录仍然包含 `from_pretrained()` 所需的文件：配置、分词器、生成配置、分片索引和 safetensors 分片。

## 数据路径

当前基准输入位于：

```text
datasets/drivelmmo1/annotations/DriveLMMo1_TEST.json
datasets/drivelmmo1/annotations/DriveLMMo1_TEST.jsonl
datasets/drivelmmo1/images/multiview_val/
datasets/drivelmmo1/images/nuscenes_test_images/
datasets/drivelmmo1/manifests/
```

`evaluation/inference.py` 默认读取 JSONL 文件和拼接的 2x3 多视角 PNG 图像。

## nuScenes 数据抽取要求

如果你准备把这个仓库迁到新的机器或公开到新的 GitHub 仓库，最容易漏掉的不是模型代码，而是 **DriveLMM-o1 测试集所需的 nuScenes 原始图像组织方式**。当前仓库默认假设以下内容已经准备好：

```text
datasets/drivelmmo1/annotations/DriveLMMo1_TEST.json
datasets/drivelmmo1/annotations/DriveLMMo1_TEST.jsonl
datasets/drivelmmo1/images/nuscenes_test_images/samples/<CAM_NAME>/*.jpg
datasets/drivelmmo1/images/multiview_val/*.png
datasets/drivelmmo1/manifests/drivelmmo1_test_nuscenes_files.txt
datasets/drivelmmo1/manifests/drivelmmo1_test_stitch_manifest.json
```

其中：

- `nuscenes_test_images/samples/<CAM_NAME>/*.jpg` 是从 nuScenes 原始 blobs 中抽取出的六路相机 JPG；
- `multiview_val/*.png` 是按 3×2 规则 stitch 好的多视角 PNG，供 `evaluation/inference.py` 直接读取；
- `drivelmmo1_test_stitch_manifest.json` 记录 stitch 顺序与来源；
- `drivelmmo1_test_nuscenes_files.txt` 记录测试集真正依赖的 nuScenes 文件列表。

### 最小必需目录

当前推理至少需要两层图像：

1. **原始六相机 JPG 缓存**

```text
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_FRONT/*.jpg
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_FRONT_LEFT/*.jpg
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_FRONT_RIGHT/*.jpg
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_BACK/*.jpg
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_BACK_LEFT/*.jpg
datasets/drivelmmo1/images/nuscenes_test_images/samples/CAM_BACK_RIGHT/*.jpg
```

2. **拼接后的 2×3 PNG**

```text
datasets/drivelmmo1/images/multiview_val/<sample_key>.png
```

### stitch 口径

当前仓库的 stitch 口径与 manifest 一致，默认按：

```text
top row:    front_left | front | front_right
bottom row: rear_right | rear  | rear_left
```

如果你在新环境里重建 `multiview_val/*.png`，必须保持这个顺序，否则 paper-sixview 与 routing 的视角分配会错位。

### 迁仓建议

如果准备把仓库推到新的 GitHub（例如 `AutumnCs/dlmmo`），建议：

1. **不要提交大体积图像与权重本体**，只提交目录结构约定和 manifest；
2. 在 README / baseline 文档里保留上述数据路径说明；
3. 至少保留：
   - `datasets/drivelmmo1/manifests/drivelmmo1_test_nuscenes_files.txt`
   - `datasets/drivelmmo1/manifests/drivelmmo1_test_stitch_manifest.json`
4. 让新环境按 manifest 从 nuScenes 原始数据重新抽取 JPG，再重建 stitched PNG。

## 迁服务器备份清单

如果要从当前服务器迁到新服务器，建议把“代码仓库”“运行环境”“模型权重”“数据缓存”“实验结果”分开考虑。下面这份清单按优先级排列：

### A. 必带：代码与配置

```text
/autodl-fs/data/DriveLMM-o1
```

但如果要推公开 GitHub，以下内容不要直接公开提交：

- `.env`（包含 judge token / base URL）
- `models/drivelmmo1/weights/`（16G 权重）
- `datasets/drivelmmo1/images/`（nuScenes 图像缓存）

建议：

1. Git 仓库提交源码、docs、scripts、manifests；
2. `.env` 单独安全备份；
3. 权重和数据单独 rsync / 打包迁移。

### B. 必带：运行环境

当前默认 conda 环境名是：

```text
p2d_fa4
```

迁移前建议在旧服务器导出一份明确环境：

```bash
conda env export -n p2d_fa4 > /autodl-fs/data/DriveLMM-o1/environment_p2d_fa4_export.yml
conda list -n p2d_fa4 --explicit > /autodl-fs/data/DriveLMM-o1/environment_p2d_fa4_explicit.txt
```

两份都建议留：

- `environment_p2d_fa4_export.yml`：可读性好，适合跨机重建
- `environment_p2d_fa4_explicit.txt`：更接近逐包锁定，适合精确复现

### C. 必带：模型权重

```text
/autodl-fs/data/DriveLMM-o1/models/drivelmmo1/weights/
```

当前约 `16G`，至少包括：

- `model-00001-of-00004.safetensors`
- `model-00002-of-00004.safetensors`
- `model-00003-of-00004.safetensors`
- `model-00004-of-00004.safetensors`
- `model.safetensors.index.json`
- `config.json`
- `generation_config.json`
- `preprocessor_config.json`
- `tokenizer.model`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `added_tokens.json`

### D. 必带：数据与 manifest

若你希望新服务器上**直接跑推理**，至少带走：

```text
/autodl-fs/data/DriveLMM-o1/datasets/drivelmmo1/annotations/
/autodl-fs/data/DriveLMM-o1/datasets/drivelmmo1/manifests/
```

若你希望新服务器上**不用重新抽图/拼图**，还应带走：

```text
/autodl-fs/data/DriveLMM-o1/datasets/drivelmmo1/images/
```

当前数据量级大致是：

- `datasets/drivelmmo1/` 约 `1.9G`
- 其中包括：
  - `annotations/DriveLMMo1_TEST.json`
  - `annotations/DriveLMMo1_TEST.jsonl`
  - `images/nuscenes_test_images/samples/<CAM_NAME>/*.jpg`
  - `images/multiview_val/*.png`
  - `manifests/drivelmmo1_test_nuscenes_files.txt`
  - `manifests/drivelmmo1_test_stitch_manifest.json`

### E. 建议带走：实验结果

```text
/autodl-fs/data/DriveLMM-o1/results/
```

虽然这些可以不进公开 Git 仓库，但迁服务器时建议整体备份，因为：

- 里面有已完成的推理 JSON
- 有 judge 评测结果
- 有 `progress.jsonl`，可用于续跑

### F. 建议带走：日志

```text
/autodl-fs/data/DriveLMM-o1/logs/
```

体积很小，但能帮助你在新环境排查环境差异。

## 推荐迁移方式

### 方案 1：代码 push + 大文件单独同步

适合迁到 GitHub：

1. push 仓库源码到新远端；
2. 在旧服务器打包以下目录并同步到新服务器：

```text
models/drivelmmo1/weights
datasets/drivelmmo1
results
```

3. `.env` 用安全通道单独复制，不进 Git。

### 方案 2：整目录 rsync

如果是你自己的两台机器，最省心：

```bash
rsync -avh --progress /autodl-fs/data/DriveLMM-o1/ <new-host>:/autodl-fs/data/DriveLMM-o1/
```

然后在新服务器：

```bash
conda env create -n p2d_fa4 -f environment_p2d_fa4_export.yml
```

或按你的现有环境名恢复。

## 推理

稳定基线推理：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --out-dir results/drivelmmo1_baseline_dynamic
```

小型冒烟运行：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --limit 1 \
  --out-dir results/smoke_baseline
```

`--max-num 6` 来自模型权重配置中的 `max_dynamic_patch: 6`。如果不显式传入，当前 `evaluation/inference.py` 也会默认读取该配置。不要用 `--max-num 12` 作为 baseline，否则 stitched multiview 图像会被切成更多动态块，输入分布会偏离 DriveLMM-o1 权重配置。

## 注意力后端

当 FlashAttention 2 不可用时，默认稳定路径为 eager attention。FA4/FlexAttention 被视为独立的兼容性项目，原因是 DriveLMM-o1 的远程代码最初是围绕 FA2 风格的 API 以及 InternVL vision varlen/qkvpacked 路径编写的。

当前建议：官方 baseline 复现使用 eager；FA4 体系实验使用 `DRIVELMMO1_USE_FA4_FLEX=1`；不要使用直接 `DRIVELMMO1_USE_FA4=1` 作为主路径。

即使没有激活任何 FA 后端，基线也应保持可用。
