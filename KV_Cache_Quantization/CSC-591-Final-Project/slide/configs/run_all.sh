#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

MODEL=""
RUN_FINE_GRAINED=1
RUN_KIVI=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --skip-kivi)
      RUN_KIVI=0
      shift
      ;;
    --skip-fine-grained)
      RUN_FINE_GRAINED=0
      shift
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Usage: bash run_all.sh --model {qwen3_8b|llama3_1_8b|all} [--skip-kivi] [--skip-fine-grained]"
  exit 1
fi

echo "[STEP 1/8] Environment check"
python scripts/check_env.py --require-cuda

echo "[STEP 2/8] Model access check"
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

echo "[STEP 3/8] K/V outlier analysis + plots + summary"
bash run_analysis.sh --model "${MODEL}"

echo "[STEP 4/8] All-token asymmetric KV fakequant sweep"
bash run_quant_eval.sh --model "${MODEL}"

if [[ "${RUN_KIVI}" -eq 1 ]]; then
  echo "[STEP 5/8] KIVI-style grouped residual-window fakequant sweep"
  bash run_kivi_eval.sh --model "${MODEL}"
else
  echo "[STEP 5/8] Skipping KIVI-style sweep"
fi

if [[ "${RUN_FINE_GRAINED}" -eq 1 ]]; then
  echo "[STEP 6/8] Fine-grained layer/head grid search"
  bash run_fine_grained.sh --model "${MODEL}"
else
  echo "[STEP 6/8] Skipping fine-grained grid search"
fi

echo "[STEP 7/8] Final output directories"
echo "Analysis outputs: ${SCRIPT_DIR}/outputs/analysis"
echo "All-token quant eval outputs: ${SCRIPT_DIR}/outputs/quant_eval"
echo "KIVI-style eval outputs: ${SCRIPT_DIR}/outputs/kivi_eval"
echo "Fine-grained grid outputs: ${SCRIPT_DIR}/outputs/fine_grained"

echo "[STEP 8/8] Done"
