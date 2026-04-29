#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

MODEL=""
OUTPUT_ROOT="outputs/quant_eval"
BASELINE_ONLY=0
RUN_LM_EVAL=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --baseline-only)
      BASELINE_ONLY=1
      shift
      ;;
    --skip-lm-eval)
      RUN_LM_EVAL=0
      shift
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Usage: bash run_quant_eval.sh --model {qwen3_8b|llama3_1_8b|all} [--output-root DIR] [--baseline-only] [--skip-lm-eval]"
  exit 1
fi

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

run_one() {
  local model_alias="$1"
  local cfg="configs/quant/${model_alias}_kv.yaml"
  local run_cfg="${cfg}"
  local out_root="${OUTPUT_ROOT}/${model_alias}"

  if [[ "${BASELINE_ONLY}" -eq 1 ]]; then
    local generated_dir="${OUTPUT_ROOT}/generated_configs"
    mkdir -p "${generated_dir}"
    run_cfg="${generated_dir}/${model_alias}_baseline_only.yaml"
    BASE_CFG="${cfg}" OUT_CFG="${run_cfg}" python - <<'PY'
import os
from pathlib import Path

import yaml

base_cfg = Path(os.environ["BASE_CFG"])
out_cfg = Path(os.environ["OUT_CFG"])
with base_cfg.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

baseline = None
for entry in cfg.get("quant_settings", []):
    if str(entry.get("name", "")).lower() == "baseline":
        baseline = entry
        break
if baseline is None:
    raise SystemExit(f"No baseline quant setting found in {base_cfg}")

cfg["quant_settings"] = [baseline]
out_cfg.parent.mkdir(parents=True, exist_ok=True)
with out_cfg.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
  fi

  echo "[INFO] Running quant evaluation for ${model_alias}"
  python -m src.eval.eval_quality --config "${run_cfg}" --output-root "${OUTPUT_ROOT}"
  python -m src.eval.eval_memory --config "${run_cfg}" --output-root "${OUTPUT_ROOT}"
  python -m src.eval.eval_context_scaling \
    --quality-json "${out_root}/quality/quality_results.json" \
    --output-dir "${out_root}/context_scaling"
  if [[ "${RUN_LM_EVAL}" -eq 1 ]]; then
    python -m src.eval.eval_lm_eval --config "${run_cfg}" --output-root "${OUTPUT_ROOT}"
  fi
}

if [[ "${MODEL}" == "all" ]]; then
  run_one "qwen3_8b"
  run_one "llama3_1_8b"
else
  run_one "${MODEL}"
fi

echo "[INFO] Quant eval complete. Outputs: ${SCRIPT_DIR}/${OUTPUT_ROOT}"
