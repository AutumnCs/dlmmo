#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[weights] start: $(date -u "+%Y-%m-%d %H:%M:%S UTC")"
conda run -n p2d_fa4 python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ayeshaishaq/DriveLMMo1', local_dir='models/drivelmmo1/weights', allow_patterns=['*.json', '*.model', '*.safetensors'])"
echo "[weights] done: $(date -u "+%Y-%m-%d %H:%M:%S UTC")"
