# DriveLMM-o1 本地模型目录结构

本目录将运行时代码与模型资产分开存放：

- `src/`：本地 InternVL/InternLM 远程代码模块，作为普通 Python 包导入
- `weights/`：模型配置、分词器文件、safetensors 分片和权重索引
- `training_artifacts/`：发布时遗留的训练元数据和转换产物
- `upstream_README.md`：来自 Hugging Face 快照的原始模型卡 README
- `hf_metadata.gitattributes`：保留的 Hugging Face 元数据

运行时加载应从 `src/` 导入本地类，并从 `weights/` 读取资产：

```python
from models.drivelmmo1.src import InternVLChatModel, InternLM2Tokenizer

weights_path = "./models/drivelmmo1/weights"
model = InternVLChatModel.from_pretrained(weights_path, use_flash_attn=True)
tokenizer = InternLM2Tokenizer.from_pretrained(weights_path, use_fast=False)
```

这种方式无需依赖 `trust_remote_code=True`，同时保持上游检查点资产完整。
