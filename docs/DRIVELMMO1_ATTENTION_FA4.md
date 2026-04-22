# DriveLMM-o1 Attention / FA4 说明

本文档只回答一个问题：在当前 Blackwell 机器和本工程代码下，DriveLMM-o1 到底该怎么使用 FlashAttention / FA4。

## 结论

当前推荐分成两条路径：

| 用途 | 推荐后端 | 原因 |
| --- | --- | --- |
| 官方 baseline 复现与论文对表 | eager | 最稳定，最少工程变量，适合和 DriveLMM-o1 官方指标对齐 |
| FA4 体系实验 | `DRIVELMMO1_USE_FA4_FLEX=1` | 当前唯一能跑通的 FA4 相关路径 |
| 不推荐 | FA2 | Blackwell `sm_120` 缺少稳定可用的 FA2 旧 API 预编译环境 |
| 不推荐 | 直接 FA4 cute kernel | InternVL ViT 的 varlen/qkvpacked 路径会 JIT 失败 |

一句话版：

**想对官方 baseline：用 eager。想测试 FA4：用 FA4 Flex。不要用 FA2，不要用直接 FA4。**

## 当前环境事实

当前主要环境是：

```text
conda env: /root/miniconda3/envs/p2d_fa4
GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
compute capability: sm_120
torch: 2.11.0+cu130
CUDA: 13.0
flash-attn-4: 4.0.0b5
```

这个环境里：

- `flash_attn` / `flash-attn-4` 可用。
- FA2 旧接口不可用，例如 `flash_attn.flash_attn_interface` 不存在。
- DriveLMM-o1 原始 InternVL2.5 代码主要是按 FA2 API 写的。
- 直接把 FA4 beta 套到 FA2 API 形状上并不稳定。

## 四条 Attention 路径

### 1. eager

这是默认路径。不设置任何 FA4 环境变量时，模型会退回 eager attention。

运行：

```bash
OMP_NUM_THREADS=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode full \
  --out-dir results/drivelmmo1_baseline_dynamic_max6_full
```

用途：

- 官方 baseline 复现。
- 和 DriveLMM-o1 论文/模型卡指标对齐。
- 排查模型、数据、prompt、评测脚本问题。

优点：

- 最稳定。
- 不依赖 FA2/FA4 kernel。
- 不容易把工程兼容性问题混进模型效果问题。

缺点：

- 慢。当前单卡约 `4.8-5.0s/it`，全量 4634 条大约 6 小时量级。

### 2. FA2

不推荐。

原因：

- 当前环境没有 FA2 旧 API。
- Blackwell `sm_120` 上很难找到和当前 torch/CUDA 组合完全匹配的 FA2 wheel。
- DriveLMM-o1 需要的是 FA2 风格接口：

```python
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func
from flash_attn import flash_attn_func, flash_attn_varlen_func
```

只有这些 import 能过，才算真正具备官方 FA2 路径。

风险：

- 新建 FA2 环境会很大。
- 即使安装成功，也可能因为 `sm_120` / CUDA / torch 版本不匹配无法运行。
- 不建议在租卡时间紧张时继续投入。

### 3. 直接 FA4 cute kernel

不推荐。

开关：

```bash
DRIVELMMO1_USE_FA4=1
```

实测状态：

- 语言模型 dense attention 路径不一定先炸。
- 但 vision tower 的 InternVL ViT 使用 varlen/qkvpacked attention。
- 在 `flash_attn_varlen_qkvpacked_func` 兼容层进入 FA4 cute kernel 时会 JIT 失败。

典型错误位置：

```text
models/drivelmmo1/src/modeling_intern_vit.py
flash_attn_varlen_qkvpacked_func
flash_attn.cute.interface.flash_attn_varlen_func
```

结论：

**直接 FA4 当前不能作为 DriveLMM-o1 的可用路径。**

这不是显卡性能问题，而是 FA4 beta kernel/API 与这套 InternVL ViT 调用形状还没对齐。

补充实验：

本工程还尝试过一个更小的 ViT dense FA4 开关：

```bash
DRIVELMMO1_USE_FA4_VIT_DENSE=1
```

它避开了 FA2 风格的 varlen/qkvpacked 包装，直接在 ViT 无 padding 的 dense batch attention 上调用 FA4 cute `flash_attn_func`。该路径仍然在 FA4 cute kernel 编译阶段失败，典型错误为：

```text
flash_attn.cute.interface.flash_attn_func
flash_attn.cute.flash_fwd.py
quack.copy_utils.tma_get_copy_fn
AttributeError: 'NoneType' object has no attribute '_trait'
```

这说明当前失败不只是 qkvpacked wrapper 的问题，而是当前 `flash-attn-4==4.0.0b5` / CUTLASS CUTE / Blackwell / InternVL ViT shape 组合仍不稳定。该开关仅保留为实验入口，不建议用于正式推理。

### 4. FA4 Flex

这是当前唯一可用的 FA4 体系实验路径。

开关：

```bash
DRIVELMMO1_USE_FA4_FLEX=1
```

运行：

```bash
OMP_NUM_THREADS=1 DRIVELMMO1_USE_FA4_FLEX=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode full \
  --out-dir results/drivelmmo1_fa4flex_dynamic_max6_full
```

实现策略：

- ViT 仍然走 eager。
- LLM prefill 阶段走 PyTorch `flex_attention` + `torch.compile`。
- LLM decode 阶段 `q_len == 1` 走 PyTorch SDPA，避免每一步都触发不同 KV 长度的 flex compile 开销。
- causal mask 函数放在模块级，避免每次 forward 创建新 Python 函数对象导致 compile cache 失效。

核心逻辑位于：

```text
models/drivelmmo1/src/modeling_internlm2.py
InternLM2FA4FlexAttention
```

为什么 decode 不继续用 FlexAttention：

- 自回归生成时每一步 `q_len=1`。
- `kv_seq_len` 每步递增。
- 如果每一步都用 flex/block mask，会产生大量不同形状和 mask 编译开销。
- SDPA 对 `q_len=1` 更直接，且 PyTorch 在 Blackwell 上可以使用自己的高效 kernel。

实测状态：

- 能跑。
- 不会触发直接 FA4 的 ViT varlen/qkvpacked JIT 崩溃。
- 20 条 probe 速度约 `4.98s/it`，和 eager 接近。

结论：

**FA4 Flex 是可以使用的 FA4 体系路径，但当前实测没有显著快过 eager。**

## 为什么 FA4 Flex 没有明显快

DriveLMM-o1 当前慢的主要原因不是单个 attention kernel。

主要耗时来自：

1. 8B LLM 单样本自回归生成。
2. 每个问题都要生成完整 reasoning answer。
3. 视觉 prompt 较长。
4. 单卡、batch size 1。
5. decode 阶段逐 token 推理本身串行。

FA4/FlexAttention 更擅长改善大块 attention 计算。DriveLMM-o1 的生成阶段大量时间花在逐 token decode，kernel 加速收益没有想象中大。

## 视觉特征缓存

本工程已加入：

```bash
--cache-visual-features
```

作用：

- 按 stitched image path 缓存 ViT encoded features。
- 同一张图多次提问时不重复 encode 视觉塔。
- full baseline 和 pruning 模式都可以用。

运行：

```bash
OMP_NUM_THREADS=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode full \
  --cache-visual-features \
  --out-dir results/drivelmmo1_baseline_dynamic_max6_cache
```

实测：

- 前 20 条有 18 次 cache hit。
- 输出与 eager baseline 前 20 条完全一致。
- 速度仍约 `5.02s/it`。

结论：

缓存是正确优化，但 ViT encode 不是当前最大瓶颈，所以它不能把 6 小时变成几十分钟。

## 官方 baseline 与 FA4 的关系

建议实验口径：

1. **官方 baseline 复现表**：使用 eager。
2. **剪枝方法主表**：也建议先使用 eager，避免 attention 后端成为额外变量。
3. **工程加速附录**：可以报告 FA4 Flex。
4. **不要把直接 FA4 或未验证 FA2 混进主 baseline。**

论文写法建议：

```text
All main DriveLMM-o1 results are evaluated with the stable eager attention backend to avoid confounding model accuracy with backend compatibility. We additionally provide an experimental PyTorch FlexAttention/FA4 path on Blackwell GPUs, where the vision tower remains eager and the language model uses FlexAttention for prefill and SDPA for decode.
```

中文口径：

```text
DriveLMM-o1 主结果采用稳定 eager attention 后端，避免将 FA2/FA4 后端兼容性问题混入模型效果比较。Blackwell 平台上的 FA4 Flex 路径作为工程加速实验保留：视觉塔保持 eager，语言模型 prefill 使用 FlexAttention，decode 使用 SDPA。
```

## 当前推荐命令

### 稳定 baseline

```bash
OMP_NUM_THREADS=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode full \
  --out-dir results/drivelmmo1_baseline_dynamic_max6_full
```

### FA4 Flex 实验

```bash
OMP_NUM_THREADS=1 DRIVELMMO1_USE_FA4_FLEX=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode full \
  --out-dir results/drivelmmo1_fa4flex_dynamic_max6_full
```

### 剪枝实验

先用 eager：

```bash
OMP_NUM_THREADS=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode p2d_mainline_sixview \
  --emit-routing-meta \
  --out-dir results/drivelmmo1_pruning_p2d_mainline_sixview
```

如果只想工程上测试 FA4 Flex：

```bash
OMP_NUM_THREADS=1 DRIVELMMO1_USE_FA4_FLEX=1 \
/root/miniconda3/envs/p2d_fa4/bin/torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=1 \
  --master_port=63668 \
  evaluation/inference.py \
  --dynamic \
  --max-num 6 \
  --visual-pruning-mode p2d_mainline_sixview \
  --emit-routing-meta \
  --out-dir results/drivelmmo1_pruning_p2d_mainline_sixview_fa4flex
```

## 不要做什么

不要在当前主环境里继续安装 FA2：

```bash
pip install flash-attn==2.x
```

不要默认打开直接 FA4：

```bash
DRIVELMMO1_USE_FA4=1
```

不要把 `--max-num 12` 当 DriveLMM-o1 baseline：

```bash
--dynamic --max-num 12
```

权重配置中的 `max_dynamic_patch` 是 6，因此 baseline 应使用 `--max-num 6` 或让脚本自动读取配置。

## 最终判断

你可以“好好用 FA4”的方式只有一种：

```bash
DRIVELMMO1_USE_FA4_FLEX=1
```

但它当前是**可用的 FA4 体系实验路径**，不是已经证明显著加速的主路径。

如果目标是正确复现 DriveLMM-o1：

```text
eager + --dynamic --max-num 6
```

如果目标是证明你的剪枝方法有效：

```text
先固定 eager 后端，比较 full baseline 与 pruning；再可选报告 FA4 Flex 工程加速实验。
```
