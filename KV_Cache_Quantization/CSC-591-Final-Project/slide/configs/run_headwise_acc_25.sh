#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

OUTPUT_ROOT="outputs/headwise_compare_acc_25/qwen3_8b"
RUN_CFG="${OUTPUT_ROOT}/generated_configs/qwen3_8b_headwise_compare_lm_eval_25.yaml"

HEADWISE_CONFIGS=(
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK4V2_Kpc_Vpt.yaml"
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK4V2_Kpc_Vpc.yaml"
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK4V2_Kpt_Vpc.yaml"
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK4V2_Kpt_Vpt.yaml"
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK2V4_Kpc_Vpt.yaml"
  "outputs/fine_grained/qwen3_8b/generated_configs/headwise_lowK2V2_highK2V4_Kpc_Vpc.yaml"
)

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model qwen3_8b --trust-remote-code

RUN_CFG="${RUN_CFG}" python - "${HEADWISE_CONFIGS[@]}" <<'PY'
import os
import sys
from pathlib import Path

import yaml

config_paths = [Path(x) for x in sys.argv[1:]]
run_cfg = Path(os.environ["RUN_CFG"])

if not config_paths:
    raise SystemExit("No headwise configs provided")

for path in config_paths:
    if not path.exists():
        raise SystemExit(f"Missing config: {path}")

with config_paths[0].open("r", encoding="utf-8") as f:
    merged = yaml.safe_load(f)

baseline = None
settings = []
seen = set()

for path in config_paths:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for entry in cfg.get("quant_settings", []):
        name = str(entry.get("name", ""))
        if name.lower() == "baseline":
            if baseline is None:
                baseline = entry
            continue
        if name in seen:
            continue
        kv_quant_config = entry.get("kv_quant_config")
        if kv_quant_config and not Path(kv_quant_config).is_absolute():
            entry["kv_quant_config"] = str((path.resolve().parent / kv_quant_config).resolve())
        if entry.get("kv_quant_config") and not Path(entry["kv_quant_config"]).exists():
            raise SystemExit(f"Missing kv_quant_config for {name}: {entry['kv_quant_config']}")
        settings.append(entry)
        seen.add(name)

if baseline is None:
    raise SystemExit("No baseline quant setting found")

merged["quant_settings"] = [baseline] + settings
merged["lm_eval"] = {
    "enabled": True,
    "tasks": ["ruler_qa_hotpot"],
    "num_fewshot": 0,
    "limit": 25,
    "ruler_num_samples": 25,
    "ruler_http_timeout_sec": 60,
    "batch_size": 1,
    "apply_chat_template": False,
    "log_samples": False,
    "metadata": {"max_seq_lengths": [4096]},
}

run_cfg.parent.mkdir(parents=True, exist_ok=True)
with run_cfg.open("w", encoding="utf-8") as f:
    yaml.safe_dump(merged, f, sort_keys=False)

print(f"[INFO] Wrote {run_cfg}")
print("[INFO] Quant settings:")
for entry in merged["quant_settings"]:
    print(f"  - {entry['name']}")
PY

python -m src.eval.eval_lm_eval \
  --config "${RUN_CFG}" \
  --output-root "${OUTPUT_ROOT}"

echo "[INFO] Done."
echo "[INFO] Metrics CSV: ${SCRIPT_DIR}/${OUTPUT_ROOT}/qwen3_8b/lm_eval/lm_eval_metrics.csv"
echo "[INFO] Summary: ${SCRIPT_DIR}/${OUTPUT_ROOT}/qwen3_8b/lm_eval/lm_eval_summary.md"
