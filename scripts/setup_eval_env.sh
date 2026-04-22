#!/usr/bin/env bash
# Source this file (do NOT execute): `source scripts/setup_eval_env.sh`
# Loads project-local .env into the current shell so evaluation/evaluation_script.py
# picks up OPENAI_API_KEY / OPENAI_BASE_URL / DRIVELMMO1_* without touching code.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ERROR: run with 'source scripts/setup_eval_env.sh' (dot-source), not as a script." >&2
  exit 1
fi

_proj_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_env_file="${_proj_root}/.env"

if [[ ! -f "${_env_file}" ]]; then
  echo "No ${_env_file} found. Copy .env.example to .env and fill in values." >&2
  return 1
fi

set -a
# shellcheck disable=SC1090
source "${_env_file}"
set +a

echo "Loaded env from ${_env_file}"
echo "  OPENAI_BASE_URL    = ${OPENAI_BASE_URL:-<unset>}"
echo "  OPENAI_API_KEY     = ${OPENAI_API_KEY:+<set, ${#OPENAI_API_KEY} chars>}"
echo "  JUDGE_MODEL        = ${DRIVELMMO1_JUDGE_MODEL:-gpt-4o-mini (default)}"
