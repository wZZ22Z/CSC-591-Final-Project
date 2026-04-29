#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

MODEL=""
OUTPUT_ROOT="outputs/kivi_eval"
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
  echo "Usage: bash run_kivi_eval.sh --model {qwen3_8b|llama3_1_8b|all} [--output-root DIR] [--skip-lm-eval]"
  exit 1
fi

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

make_kivi_cfg() {
  local model_alias="$1"
  local base_cfg="configs/quant/${model_alias}_kv.yaml"
  local generated_dir="${OUTPUT_ROOT}/generated_configs"
  local out_cfg="${generated_dir}/${model_alias}_kivi.yaml"

  mkdir -p "${generated_dir}"
  BASE_CFG="${base_cfg}" OUT_CFG="${out_cfg}" python - <<'PY'
import os
from pathlib import Path

import yaml

base_cfg = Path(os.environ["BASE_CFG"])
out_cfg = Path(os.environ["OUT_CFG"])
with base_cfg.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

baseline = None
for entry in cfg.get("quant_settings", []):
    if str(entry.get("name", "").lower()) == "baseline":
        baseline = entry
        break
if baseline is None:
    raise SystemExit(f"No baseline quant setting found in {base_cfg}")

settings = [baseline]
for k_bits, v_bits in [(2, 2), (4, 2), (2, 4), (4, 4)]:
    settings.append(
        {
            "name": f"KIVI_K{k_bits}_V{v_bits}_Kpc_Vpt_R128_G32",
            "k_bits": k_bits,
            "v_bits": v_bits,
            "k_granularity": "per_channel",
            "v_granularity": "per_token",
            "clip_percentile": None,
            "outlier_guard_factor": 0.0,
            "quant_mode": "asymmetric_minmax",
            "kv_group_size": 32,
            "kv_residual_length": 128,
            "keep_recent_kv_fp16": True,
            "quantize_old_tokens_only": True,
        }
    )

cfg["quant_settings"] = settings
out_cfg.parent.mkdir(parents=True, exist_ok=True)
with out_cfg.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
  printf '%s\n' "${out_cfg}"
}

run_one() {
  local model_alias="$1"
  local cfg
  cfg="$(make_kivi_cfg "${model_alias}")"
  local out_root="${OUTPUT_ROOT}/${model_alias}"

  echo "[INFO] Running KIVI-style residual/window evaluation for ${model_alias}"
  python -m src.eval.eval_quality --config "${cfg}" --output-root "${OUTPUT_ROOT}"
  python -m src.eval.eval_memory --config "${cfg}" --output-root "${OUTPUT_ROOT}"
  python -m src.eval.eval_context_scaling \
    --quality-json "${out_root}/quality/quality_results.json" \
    --output-dir "${out_root}/context_scaling"
  if [[ "${RUN_LM_EVAL}" -eq 1 ]]; then
    python -m src.eval.eval_lm_eval --config "${cfg}" --output-root "${OUTPUT_ROOT}"
  fi
}

if [[ "${MODEL}" == "all" ]]; then
  run_one "qwen3_8b"
  run_one "llama3_1_8b"
else
  run_one "${MODEL}"
fi

echo "[INFO] KIVI-style eval complete. Outputs: ${SCRIPT_DIR}/${OUTPUT_ROOT}"
