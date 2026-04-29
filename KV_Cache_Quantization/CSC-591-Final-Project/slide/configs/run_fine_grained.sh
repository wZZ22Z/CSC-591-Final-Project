#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

MODEL=""
OUTPUT_ROOT="outputs/fine_grained"
RUN_QUALITY=1
RUN_MEMORY=1
RUN_LM_EVAL=0
RUN_CONTEXT_SCALING=1
QUANT_MODE="asymmetric_minmax"
OUTLIER_GUARD_FACTOR="0.0"
KV_GROUP_SIZE=32
KV_RESIDUAL_LENGTH=128

usage() {
  cat <<'EOF'
Usage: bash run_fine_grained.sh --model {qwen3_8b|llama3_1_8b|all} [options]

Options:
  --output-root DIR      Output root. Default: outputs/fine_grained
  --quality-only         Run quality + context scaling only
  --memory-only          Run memory only
  --run-lm-eval          Also run lm_eval for each grid point. Expensive.
  --skip-context-scaling Skip context scaling summaries
  --all-token            Disable KIVI residual/window mechanics for this grid.

Grid searched by default:
  strategies: layerwise, headwise, layer_head
  low bits:   K2/V2
  high bits:  K4/V2, K2/V4, K4/V4
  granularities: Kpc/Vpt, Kpc/Vpc, Kpt/Vpc, Kpt/Vpt
  quant mode: asymmetric_minmax
  KIVI mechanics: group_size=32, residual_length=128
EOF
}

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
    --quality-only)
      RUN_QUALITY=1
      RUN_MEMORY=0
      shift
      ;;
    --memory-only)
      RUN_QUALITY=0
      RUN_MEMORY=1
      RUN_CONTEXT_SCALING=0
      shift
      ;;
    --run-lm-eval)
      RUN_LM_EVAL=1
      shift
      ;;
    --all-token)
      KV_GROUP_SIZE=0
      KV_RESIDUAL_LENGTH=0
      shift
      ;;
    --skip-context-scaling)
      RUN_CONTEXT_SCALING=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  usage
  exit 1
fi

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model "${MODEL}" --trust-remote-code

STRATEGIES=("layerwise" "headwise" "layer_head")
LOW_BIT_GRID=("2 2")
HIGH_BIT_GRID=("4 2" "2 4" "4 4")
GRAN_GRID=(
  "per_channel per_token Kpc_Vpt"
  "per_channel per_channel Kpc_Vpc"
  "per_token per_channel Kpt_Vpc"
  "per_token per_token Kpt_Vpt"
)

make_grid_files() {
  local model_alias="$1"
  local strategy="$2"
  local low_k="$3"
  local low_v="$4"
  local high_k="$5"
  local high_v="$6"
  local k_gran="$7"
  local v_gran="$8"
  local gran_tag="$9"
  local exp_name="${strategy}_lowK${low_k}V${low_v}_highK${high_k}V${high_v}_${gran_tag}"
  local cfg_dir="${OUTPUT_ROOT}/${model_alias}/generated_configs"
  local json_path="${cfg_dir}/${exp_name}.json"
  local yaml_path="${cfg_dir}/${exp_name}.yaml"
  local base_cfg="configs/quant/${model_alias}_kv.yaml"

  mkdir -p "${cfg_dir}"

  MODEL_ALIAS="${model_alias}" \
  STRATEGY="${strategy}" \
  LOW_K="${low_k}" \
  LOW_V="${low_v}" \
  HIGH_K="${high_k}" \
  HIGH_V="${high_v}" \
  K_GRAN="${k_gran}" \
  V_GRAN="${v_gran}" \
  QUANT_MODE="${QUANT_MODE}" \
  OUTLIER_GUARD_FACTOR="${OUTLIER_GUARD_FACTOR}" \
  KV_GROUP_SIZE="${KV_GROUP_SIZE}" \
  KV_RESIDUAL_LENGTH="${KV_RESIDUAL_LENGTH}" \
  EXP_NAME="${exp_name}" \
  BASE_CFG="${base_cfg}" \
  JSON_PATH="${json_path}" \
  YAML_PATH="${yaml_path}" \
  python - <<'PY'
import os
from pathlib import Path

import yaml

strategy = os.environ["STRATEGY"]
low_k = int(os.environ["LOW_K"])
low_v = int(os.environ["LOW_V"])
high_k = int(os.environ["HIGH_K"])
high_v = int(os.environ["HIGH_V"])
k_gran = os.environ["K_GRAN"]
v_gran = os.environ["V_GRAN"]
quant_mode = os.environ["QUANT_MODE"]
outlier_guard_factor = float(os.environ["OUTLIER_GUARD_FACTOR"])
kv_group_size = int(os.environ["KV_GROUP_SIZE"])
kv_residual_length = int(os.environ["KV_RESIDUAL_LENGTH"])
exp_name = os.environ["EXP_NAME"]
base_cfg_path = Path(os.environ["BASE_CFG"])
json_path = Path(os.environ["JSON_PATH"]).resolve()
yaml_path = Path(os.environ["YAML_PATH"])

default = {
    "k_bits": low_k,
    "v_bits": low_v,
    "k_granularity": k_gran,
    "v_granularity": v_gran,
    "quant_mode": quant_mode,
    "outlier_guard_factor": outlier_guard_factor,
}
high = {
    "k_bits": high_k,
    "v_bits": high_v,
    "k_granularity": k_gran,
    "v_granularity": v_gran,
    "quant_mode": quant_mode,
    "outlier_guard_factor": outlier_guard_factor,
}
if kv_group_size > 0:
    default.update(
        {
            "kv_group_size": kv_group_size,
            "kv_residual_length": kv_residual_length,
            "keep_recent_kv_fp16": True,
            "quantize_old_tokens_only": True,
        }
    )
    high.update(
        {
            "kv_group_size": kv_group_size,
            "kv_residual_length": kv_residual_length,
            "keep_recent_kv_fp16": True,
            "quantize_old_tokens_only": True,
        }
    )

advanced = {"default": default}
if strategy == "layerwise":
    advanced["layers"] = {
        "0": high,
        "1": high,
        "2": high,
        "3": high,
    }
elif strategy == "headwise":
    advanced["heads"] = {
        "0": high,
        "1": high,
    }
elif strategy == "layer_head":
    advanced["layers"] = {
        "0": {"heads": {"0": high, "1": high}},
        "1": {"heads": {"0": high}},
    }
else:
    raise SystemExit(f"Unsupported strategy: {strategy}")

json_path.parent.mkdir(parents=True, exist_ok=True)
with json_path.open("w", encoding="utf-8") as f:
    import json
    json.dump(advanced, f, indent=2)
    f.write("\n")

with base_cfg_path.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

baseline = None
for entry in cfg.get("quant_settings", []):
    if str(entry.get("name", "")).lower() == "baseline":
        baseline = entry
        break
if baseline is None:
    raise SystemExit(f"No baseline quant setting found in {base_cfg_path}")

fine_grained = {
    "name": exp_name,
    "k_bits": low_k,
    "v_bits": low_v,
    "k_granularity": k_gran,
    "v_granularity": v_gran,
    "clip_percentile": None,
    "outlier_guard_factor": outlier_guard_factor,
    "quant_mode": quant_mode,
    "kv_quant_config": str(json_path),
}
if kv_group_size > 0:
    fine_grained.update(
        {
            "kv_group_size": kv_group_size,
            "kv_residual_length": kv_residual_length,
            "keep_recent_kv_fp16": True,
            "quantize_old_tokens_only": True,
        }
    )
cfg["quant_settings"] = [baseline, fine_grained]
yaml_path.parent.mkdir(parents=True, exist_ok=True)
with yaml_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY

  printf '%s\n' "${exp_name}|${yaml_path}|${json_path}"
}

run_one_model() {
  local model_alias="$1"
  local index_csv="${OUTPUT_ROOT}/${model_alias}/grid_index.csv"
  mkdir -p "$(dirname "${index_csv}")"
  echo "experiment,strategy,low_k_bits,low_v_bits,high_k_bits,high_v_bits,k_granularity,v_granularity,config_yaml,config_json,output_root" > "${index_csv}"

  for strategy in "${STRATEGIES[@]}"; do
    for low_pair in "${LOW_BIT_GRID[@]}"; do
      read -r low_k low_v <<< "${low_pair}"
      for high_pair in "${HIGH_BIT_GRID[@]}"; do
        read -r high_k high_v <<< "${high_pair}"
        for gran in "${GRAN_GRID[@]}"; do
          read -r k_gran v_gran gran_tag <<< "${gran}"
          IFS='|' read -r exp_name yaml_path json_path < <(
            make_grid_files "${model_alias}" "${strategy}" "${low_k}" "${low_v}" "${high_k}" "${high_v}" "${k_gran}" "${v_gran}" "${gran_tag}"
          )
          local run_root="${OUTPUT_ROOT}/${model_alias}/${exp_name}"
          echo "[INFO] Fine-grained grid: model=${model_alias} experiment=${exp_name}"

          if [[ "${RUN_QUALITY}" -eq 1 ]]; then
            python -m src.eval.eval_quality --config "${yaml_path}" --output-root "${run_root}"
            if [[ "${RUN_CONTEXT_SCALING}" -eq 1 ]]; then
              python -m src.eval.eval_context_scaling \
                --quality-json "${run_root}/${model_alias}/quality/quality_results.json" \
                --output-dir "${run_root}/${model_alias}/context_scaling"
            fi
          fi

          if [[ "${RUN_MEMORY}" -eq 1 ]]; then
            python -m src.eval.eval_memory --config "${yaml_path}" --output-root "${run_root}"
          fi

          if [[ "${RUN_LM_EVAL}" -eq 1 ]]; then
            python -m src.eval.eval_lm_eval --config "${yaml_path}" --output-root "${run_root}"
          fi

          echo "${exp_name},${strategy},${low_k},${low_v},${high_k},${high_v},${k_gran},${v_gran},${yaml_path},${json_path},${run_root}" >> "${index_csv}"
        done
      done
    done
  done

  echo "[INFO] Grid index written to ${index_csv}"
}

if [[ "${MODEL}" == "all" ]]; then
  run_one_model "qwen3_8b"
  run_one_model "llama3_1_8b"
else
  run_one_model "${MODEL}"
fi

echo "[INFO] Fine-grained grid search complete. Outputs: ${SCRIPT_DIR}/${OUTPUT_ROOT}"
