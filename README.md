<h2 align="center">DriveLMM-o1：面向驾驶场景理解的逐步推理数据集与大型多模态模型</h2>

![](https://i.imgur.com/waxVImv.png)

[![arXiv](https://img.shields.io/badge/arXiv-Link-orange)](https://arxiv.org/abs/2503.10621v1)

[Ayesha Ishaq](https://github.com/ayesha-ishaq)、[Jean Lahoud](https://scholar.google.com/citations?user=LsivLPoAAAAJ&hl=en)、[Ketan More](https://github.com/mbzuai-oryx/DriveLMM-o1)、[Omkar Thawakar](https://omkarthawakar.github.io/)、[Ritesh Thawkar](https://github.com/mbzuai-oryx/DriveLMM-o1)、[Dinura Dissanayake](https://github.com/mbzuai-oryx/DriveLMM-o1)、[Noor Ahsan](https://github.com/mbzuai-oryx/DriveLMM-o1)、[Yuhao Li](https://github.com/mbzuai-oryx/DriveLMM-o1)、[Fahad Shahbaz Khan](https://scholar.google.es/citations?user=zvaeYnUAAAAJ&hl=en)、[Hisham Cholakkal](https://scholar.google.com/citations?hl=en&user=bZ3YBRcAAAAJ)、[Ivan Laptev](https://mbzuai.ac.ae/study/faculty/ivan-laptev/)、[Rao Muhammad Anwer](https://scholar.google.com/citations?hl=en&authuser=1&user=_KlvMVoAAAAJ) 和 [Salman Khan](https://salman-h-khan.github.io/)


**阿联酋穆罕默德·本·扎耶德人工智能大学**

<h5 align="center"> 如果您喜欢我们的项目，请在 GitHub 上给我们点个 ⭐，以获取最新更新。</h5>

---

## 📣 最新动态
- **2025年3月13日**：DriveLMM-o1 在 Arxiv 上发布。[论文](https://arxiv.org/abs/2503.10621v1)
- **2025年3月12日**：*代码、模型和数据集正式发布。* 模型权重：[HuggingFace](https://huggingface.co/ayeshaishaq/DriveLMMo1)。数据集：[HuggingFace](https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1)。代码：[GitHub](https://github.com/mbzuai-oryx/DriveLMM-o1)。🤗

---

## 🏆 主要贡献
- **我们提出了一个数据集和基准测试**，专门用于评估模型在自动驾驶场景中的推理能力，涵盖多样化的真实驾驶场景。
- **我们对驾驶场景进行标注**，这些场景天然包含丰富的输入，包括多视角图像、激光雷达点云和时序信息，为未来的多模态 VQA 解决方案提供支撑。
- **我们提出了一种新颖的评估指标**，专为自动驾驶设计，衡量模型生成解释的逻辑连贯性和准确性。
- **我们对已有的开源和闭源模型**在所提基准上进行评估，并引入了一个在我们逐步推理数据集上训练的模型。实验结果表明，我们的模型在推理得分和最终准确率方面均优于所有对比模型。
---

## 📂 数据集概览
<div align=center>
<img src="data/dataset_stats.png" width="900px">
</div>

DriveLMM-o1 数据集包含多样化的真实驾驶场景，并附有结构化推理标注，为评估自动驾驶大型多模态模型提供了丰富的基准。

### 数据集示例
<div align=center>
<img src="data/example.drawio.png" width="900px">
</div>

---

## 📊 基准测试与结果
### 结果概览
**表1：** 基于 DriveLMM-o1 基准的各模型最终答案准确率与驾驶专项推理步骤指标对比。

<div align=center>
<img src="data/benchmark.JPG" width="900px">
</div>

---

## ⚙️ 模型配置
### 加载预训练模型
```python
from models.drivelmmo1.src import InternVLChatModel, InternLM2Tokenizer
import torch

weights_path = './models/drivelmmo1/weights'
model = InternVLChatModel.from_pretrained(
    weights_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_flash_attn=True
).eval().cuda()

tokenizer = InternLM2Tokenizer.from_pretrained(weights_path, use_fast=False)
```

---

## 🏃 推理
在 `evaluation/demo.py` 中填入相关图像路径，然后运行：
```bash
python evaluation/demo.py
```

---

## 📏 评估

完整端到端流程（推理 → GPT judge → 汇总表）详见 [docs/USAGE.md](docs/USAGE.md)。一次性环境准备：

```bash
bash scripts/setup_env.sh          # 依赖装到 conda env p2d_fa4
cp .env.example .env && $EDITOR .env && chmod 600 .env
source scripts/setup_eval_env.sh   # 推荐：每次新 shell 之前
```

说明：当前 `evaluation/evaluation_script.py` 也会自动读取项目根目录 `.env`。所以即使没先 `source`，评测脚本本身仍能拿到 judge 所需的 `OPENAI_API_KEY / OPENAI_BASE_URL / DRIVELMMO1_*`；`source` 主要是为了让这些变量在当前 shell 里可见、便于排查。

补充两点当前环境约束：

- GPT judge 默认建议串行运行（`DRIVELMMO1_EVAL_NUM_WORKERS=1`）。第三方 relay 对并发敏感，并发过高时容易出现 token 不可用、长时间挂起或部分样本掉线。
- 当前仓库推理默认依赖本地整理好的 nuScenes 图像缓存与 stitched PNG。迁仓时至少应保留 `datasets/drivelmmo1/manifests/` 下的文件列表与 stitch manifest，便于在新环境中重建数据目录。

推理（以 Prune2Drive 对齐的 paper-sixview 轨道为例）：

```bash
conda run -n p2d_fa4 torchrun \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=1 --master_port=63668 \
  evaluation/inference.py \
  --paper-sixview-tiles --visual-pruning-mode full \
  --out-dir results/<run-name>
```

评测（本地脚本名为 `evaluation_script.py`，env-var 化，judge 走 `.env` 里的配置；脚本会自动读取项目根目录 `.env`）：

```bash
DRIVELMMO1_RESULTS=results/<run>/DriveLMMo1_<ts>.json \
DRIVELMMO1_EVAL_JSON=results/<run>/eval.json \
DRIVELMMO1_EVAL_CSV=results/<run>/eval.csv \
  conda run -n p2d_fa4 --no-capture-output python evaluation/evaluation_script.py
```

当前 judge 模型与论文可比性请看 [docs/WORK_STATUS.md](docs/WORK_STATUS.md)。

---

## 📚 数据集与模型链接
- **Hugging Face 模型：** [DriveLMM-o1 Model](https://huggingface.co/ayeshaishaq/DriveLMMo1)
- **Hugging Face 数据集：** [DriveLMM-o1 Dataset](https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1)

---


## 📜 引用
如果您发现本工作对您有帮助，请引用我们的论文：
```bibtex
@misc{ishaq2025drivelmmo1stepbystepreasoningdataset,
      title={DriveLMM-o1: A Step-by-Step Reasoning Dataset and Large Multimodal Model for Driving Scenario Understanding}, 
      author={Ayesha Ishaq and Jean Lahoud and Ketan More and Omkar Thawakar and Ritesh Thawkar and Dinura Dissanayake and Noor Ahsan and Yuhao Li and Fahad Shahbaz Khan and Hisham Cholakkal and Ivan Laptev and Rao Muhammad Anwer and Salman Khan},
      year={2025},
      eprint={2503.10621},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.10621}, 
}
```


---

## 本地基线布局

更详细的本地说明：

- [常用指令速查](docs/USAGE.md) ← 记不住参数时先看这个
- [模块配合思路](docs/ARCHITECTURE.md) ← 数据流 + 各目录职责
- [工作现状与下一步](docs/WORK_STATUS.md) ← 当前结论、caveats、执行单
- [DriveLMM-o1 基线说明](docs/DRIVELMMO1_BASELINE.md)
- [DriveLMM-o1 视觉剪枝说明](docs/DRIVELMMO1_PRUNING.md)
- [注意力 / FA4 后端](docs/DRIVELMMO1_ATTENTION_FA4.md)
- [论文方法口径](docs/PAPER_METHOD_GUIDELINES.md)
- [HBR 迁移](docs/HBR_MIGRATION_DRIVELMMO1.md) / [HBR 实验](docs/HBR_EXPERIMENTS_DRIVELMMO1.md)

本工作区将原始 DriveLMM-o1 模型与生成的基准数据分开存放：

```text
models/drivelmmo1/src/                       # 本地 InternVL/InternLM Python 模块
models/drivelmmo1/weights/                   # 配置、分词器和 safetensors 分片
models/drivelmmo1/training_artifacts/        # 发布时遗留的训练产物
datasets/drivelmmo1/annotations/             # DriveLMM-o1 基准 JSON/JSONL 文件
datasets/drivelmmo1/images/multiview_val/    # 用于 InternVL 推理的拼接 2x3 nuScenes 摄像头图像
datasets/drivelmmo1/images/nuscenes_test_images/ # 用于构建拼接图像的 nuScenes jpg 缓存
datasets/drivelmmo1/manifests/               # 提取与拼接的清单/日志
evaluation/                                  # 基线推理和 GPT 评估脚本
logs/                                        # 配置/下载日志
scripts/                                     # 配置/下载辅助脚本
```

运行时从 `models/drivelmmo1/src` 导入模型代码，从 `models/drivelmmo1/weights` 读取模型资产，因此基线不再依赖 `trust_remote_code=True`。

基线冒烟/完整推理默认使用上述组织好的路径：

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

GPT 评估默认使用 `datasets/drivelmmo1/annotations/DriveLMMo1_TEST.json` 作为真值。运行 `evaluation/evaluation_script.py` 前请设置 `OPENAI_API_KEY` 和 `DRIVELMMO1_RESULTS` 环境变量。
