#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Usage: bash run_all.sh --model {qwen3_8b|llama3_1_8b|all}"
  exit 1
fi

echo "[STEP 1/6] Environment check"
python scripts/check_env.py --require-cuda

echo "[STEP 2/6] Model access check"
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

echo "[STEP 3-4/6] K/V outlier analysis + plots + summary"
bash run_analysis.sh --model "${MODEL}"

echo "[STEP 5/6] Asymmetric KV quantization evaluation"
bash run_quant_eval.sh --model "${MODEL}"

echo "[STEP 6/6] Final output directories"
echo "Analysis outputs: ${SCRIPT_DIR}/outputs/analysis"
echo "Quant eval outputs: ${SCRIPT_DIR}/outputs/quant_eval"
