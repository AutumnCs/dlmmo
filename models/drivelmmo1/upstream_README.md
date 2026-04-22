---
base_model:
- OpenGVLab/InternVL2_5-8B
language:
- en
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: transformers
datasets:
- ayeshaishaq/DriveLMMo1
---

**DriveLMM-o1：面向自动驾驶推理的大型多模态模型**

[论文](https://arxiv.org/abs/2503.10621)

DriveLMM-o1 是一个针对自动驾驶场景微调的大型多模态模型，基于 InternVL2.5-8B 并采用 LoRA 适配。它利用拼接的多视角图像进行逐步推理，这种结构化方式显著提升了模型在感知、预测和规划等复杂驾驶任务中的最终决策准确率和可解释性。

**主要特性：**
- **多模态融合：** 结合多视角图像，实现全面的场景理解。
- **逐步推理：** 生成详细的中间推理步骤以解释决策过程。
- **高效适配：** 采用动态图像分块和 LoRA 微调，以极少的额外参数处理高分辨率输入。
- **性能提升：** 与已有开源模型相比，在最终答案准确率和整体推理得分上均取得显著提升。

**性能对比：**

| 模型                   | 风险评估准确率 | 交通规则遵守 | 场景感知与目标理解 | 相关性 | 缺失细节 | 整体推理得分 | 最终答案准确率 |
|------------------------|--------------|------------|-----------------|--------|---------|------------|--------------|
| GPT-4o（闭源）         | 71.32        | 80.72      | 72.96           | 76.65  | 71.43   | 72.52      | 57.84        |
| Qwen-2.5-VL-7B         | 46.44        | 60.45      | 51.02           | 50.15  | 52.19   | 51.77      | 37.81        |
| Ovis1.5-Gemma2-9B      | 51.34        | 66.36      | 54.74           | 55.72  | 55.74   | 55.62      | 48.85        |
| Mulberry-7B            | 51.89        | 63.66      | 56.68           | 57.27  | 57.45   | 57.65      | 52.86        |
| LLaVA-CoT              | 57.62        | 69.01      | 60.84           | 62.72  | 60.67   | 61.41      | 49.27        |
| LlamaV-o1              | 60.20        | 73.52      | 62.67           | 64.66  | 63.41   | 63.13      | 50.02        |
| InternVL2.5-8B         | 69.02        | 78.43      | 71.52           | 75.80  | 70.54   | 71.62      | 54.87        |
| **DriveLMM-o1（我们）** | **73.01**    | **81.56**  | **75.39**       | **79.42** | **74.49** | **75.24** | **62.36** |


**使用方法：**

使用以下代码加载模型：

```python
from transformers import AutoModel, AutoTokenizer
import torch

path = 'ayeshaishaq/DriveLMMo1'
model = AutoModel.from_pretrained(
    path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_flash_attn=True,
    trust_remote_code=True
).eval().cuda()

tokenizer = AutoTokenizer.from_pretrained(
    path,
    trust_remote_code=True,
    use_fast=False
)
```

详细使用说明和更多配置，请参考 [OpenGVLab/InternVL2_5-8B](https://huggingface.co/OpenGVLab/InternVL2_5-8B) 仓库。

代码：[https://github.com/ayesha-ishaq/DriveLMM-o1](https://github.com/ayesha-ishaq/DriveLMM-o1)


**局限性：**
尽管 DriveLMM-o1 在自动驾驶任务中表现出色，但它是针对特定领域推理微调的模型。用户在不同驾驶环境下使用时，可能需要进一步微调或适配。
