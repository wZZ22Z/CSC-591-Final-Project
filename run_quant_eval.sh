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
  echo "Usage: bash run_quant_eval.sh --model {qwen3_8b|llama3_1_8b|all}"
  exit 1
fi

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

run_one() {
  local model_alias="$1"
  local cfg="configs/quant/${model_alias}_kv.yaml"
  local out_root="outputs/quant_eval/${model_alias}"

  echo "[INFO] Running quant evaluation for ${model_alias}"
  python -m src.eval.eval_quality --config "${cfg}" --output-root "outputs/quant_eval"
  python -m src.eval.eval_memory --config "${cfg}" --output-root "outputs/quant_eval"
  python -m src.eval.eval_context_scaling \
    --quality-json "${out_root}/quality/quality_results.json" \
    --output-dir "${out_root}/context_scaling"
  python -m src.eval.eval_lm_eval --config "${cfg}" --output-root "outputs/quant_eval"
}

if [[ "${MODEL}" == "all" ]]; then
  run_one "qwen3_8b"
  run_one "llama3_1_8b"
else
  run_one "${MODEL}"
fi

echo "[INFO] Quant eval complete. Outputs: ${SCRIPT_DIR}/outputs/quant_eval"
