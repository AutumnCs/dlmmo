#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="p2d_fa4"
REPO_DIR="/root/autodl-fs/DriveLMM-o1"

echo "[setup] repo: ${REPO_DIR}"
echo "[setup] env: ${ENV_NAME}"
echo "[setup] start: $(date -u "+%Y-%m-%d %H:%M:%S UTC")"

cd "${REPO_DIR}"

conda run -n "${ENV_NAME}" python -V

conda run -n "${ENV_NAME}" python -m pip install -U pandas openai tqdm pillow numpy torchvision transformers

echo "[setup] import check"
conda run -n "${ENV_NAME}" python -c "import torch, torchvision, transformers, PIL, pandas, openai, tqdm, numpy; print(\"torch\", torch.__version__); print(\"torchvision\", torchvision.__version__); print(\"transformers\", transformers.__version__); print(\"pillow\", PIL.__version__); print(\"pandas\", pandas.__version__); print(\"openai\", openai.__version__); print(\"tqdm\", tqdm.__version__); print(\"numpy\", numpy.__version__); print(\"cuda_available\", torch.cuda.is_available()); print(\"cuda_device_count\", torch.cuda.device_count())"

echo "[setup] done: $(date -u "+%Y-%m-%d %H:%M:%S UTC")"
