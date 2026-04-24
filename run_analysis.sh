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
  echo "Usage: bash run_analysis.sh --model {qwen3_8b|llama3_1_8b|all}"
  exit 1
fi

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

run_one() {
  local model_alias="$1"
  local cfg="configs/analysis/${model_alias}.yaml"
  local out_dir="outputs/analysis/${model_alias}"

  echo "[INFO] Running analysis for ${model_alias}"
  python -m src.analysis.collect_kv_stats --config "${cfg}" --output-root "outputs/analysis"
  python -m src.analysis.plot_abs_3d \
    --stats "${out_dir}/stats.json" \
    --output-dir "${out_dir}/figures" \
    --token-count 200 \
    --channel-count 200
  python -m src.analysis.summarize_stats --stats "${out_dir}/stats.json" --output "${out_dir}/summary.md"
}

if [[ "${MODEL}" == "all" ]]; then
  run_one "qwen3_8b"
  run_one "llama3_1_8b"
else
  run_one "${MODEL}"
fi

echo "[INFO] Analysis complete. Outputs: ${SCRIPT_DIR}/outputs/analysis"
