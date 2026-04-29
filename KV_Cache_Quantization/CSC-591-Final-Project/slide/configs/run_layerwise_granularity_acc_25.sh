#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

BASE_CFG="configs/quant/qwen3_8b_layerwise_granularity_compare.yaml"
OUTPUT_ROOT="outputs/granularity_compare_acc_25/qwen3_8b_layerwise"
RUN_CFG="${OUTPUT_ROOT}/generated_configs/qwen3_8b_layerwise_granularity_compare_lm_eval_25.yaml"

python scripts/check_env.py --require-cuda
python scripts/check_model_access.py --model qwen3_8b --trust-remote-code

BASE_CFG="${BASE_CFG}" RUN_CFG="${RUN_CFG}" python - <<'PY'
import os
from pathlib import Path

import yaml

base_cfg = Path(os.environ["BASE_CFG"])
run_cfg = Path(os.environ["RUN_CFG"])

with base_cfg.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

base_dir = base_cfg.resolve().parent
for entry in cfg.get("quant_settings", []):
    kv_quant_config = entry.get("kv_quant_config")
    if kv_quant_config:
        kv_path = Path(kv_quant_config)
        if not kv_path.is_absolute():
            entry["kv_quant_config"] = str((base_dir / kv_path).resolve())

lm_eval = dict(cfg.get("lm_eval", {}))
lm_eval.update(
    {
        "enabled": True,
        "tasks": ["ruler_qa_hotpot"],
        "num_fewshot": 0,
        "limit": 25,
        "ruler_num_samples": 25,
        "batch_size": 1,
        "apply_chat_template": False,
        "log_samples": False,
        "metadata": {"max_seq_lengths": [4096]},
    }
)
cfg["lm_eval"] = lm_eval

run_cfg.parent.mkdir(parents=True, exist_ok=True)
with run_cfg.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print(run_cfg)
PY

python -m src.eval.eval_lm_eval \
  --config "${RUN_CFG}" \
  --output-root "${OUTPUT_ROOT}"

echo "[INFO] Done."
echo "[INFO] Metrics CSV: ${SCRIPT_DIR}/${OUTPUT_ROOT}/qwen3_8b/lm_eval/lm_eval_metrics.csv"
echo "[INFO] Summary: ${SCRIPT_DIR}/${OUTPUT_ROOT}/qwen3_8b/lm_eval/lm_eval_summary.md"
