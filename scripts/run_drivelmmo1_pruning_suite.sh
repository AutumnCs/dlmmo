#!/usr/bin/env bash
set -euo pipefail

LIMIT="${LIMIT:-}"
BASE_PORT="${BASE_PORT:-63680}"
OUT_ROOT="${OUT_ROOT:-results/pruning_suite}"
CONDA_ENV="${CONDA_ENV:-p2d_fa4}"

COMMON_ARGS=(
  --nnodes=1
  --node_rank=0
  --master_addr=127.0.0.1
  --nproc_per_node=1
)

INFER_ARGS=(
  evaluation/inference.py
  --dynamic
  --emit-routing-meta
)

if [[ -n "${LIMIT}" ]]; then
  INFER_ARGS+=(--limit "${LIMIT}")
fi

run_case() {
  local name="$1"
  local port="$2"
  shift 2
  local out_dir="${OUT_ROOT}/${name}"
  mkdir -p "${out_dir}"
  echo "[suite] running ${name} -> ${out_dir}"
  conda run -n "${CONDA_ENV}" torchrun \
    "${COMMON_ARGS[@]}" \
    --master_port="${port}" \
    "${INFER_ARGS[@]}" \
    "$@" \
    --out-dir "${out_dir}"
}

run_case full "$((BASE_PORT + 0))" \
  --visual-pruning-mode full

run_case prune2drive_aligned_full_1536 "$((BASE_PORT + 9))" \
  --paper-sixview-tiles \
  --visual-pruning-mode full

run_case fixed_25 "$((BASE_PORT + 1))" \
  --visual-pruning-mode fixed \
  --visual-keep-ratio 0.25

run_case fixed_10 "$((BASE_PORT + 2))" \
  --visual-pruning-mode fixed \
  --visual-keep-ratio 0.10

run_case p2d_mainline_sixview_25 "$((BASE_PORT + 3))" \
  --visual-pruning-mode p2d_mainline_sixview \
  --probe-min-keep-ratio 0.20 \
  --probe-max-keep-ratio 0.30 \
  --prune-selector-mode farway

run_case p2d_mainline_sixview_10 "$((BASE_PORT + 4))" \
  --visual-pruning-mode p2d_mainline_sixview \
  --probe-min-keep-ratio 0.055 \
  --probe-max-keep-ratio 0.13 \
  --prune-selector-mode farway

run_case p2d_mainline_sixview_10_topk "$((BASE_PORT + 5))" \
  --visual-pruning-mode p2d_mainline_sixview \
  --probe-min-keep-ratio 0.055 \
  --probe-max-keep-ratio 0.13 \
  --prune-selector-mode topk

run_case prune2drive_aligned_p2d_mainline_384 "$((BASE_PORT + 6))" \
  --paper-sixview-tiles \
  --visual-pruning-mode p2d_mainline_sixview \
  --prune-target-tokens-after 384 \
  --prune-selector-mode farway

run_case prune2drive_aligned_p2d_mainline_153 "$((BASE_PORT + 7))" \
  --paper-sixview-tiles \
  --visual-pruning-mode p2d_mainline_sixview \
  --prune-target-tokens-after 153 \
  --prune-selector-mode farway

echo "[suite] done. Outputs are under ${OUT_ROOT}"
