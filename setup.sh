#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="kv_asym_proj"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda is not available. Install Miniconda/Anaconda first."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "[INFO] Creating conda env from environment.yml"
conda env create -f environment.yml || conda env update -f environment.yml

echo "[INFO] Activate with: conda activate ${ENV_NAME}"
echo "[INFO] CUDA recommendation: CUDA 12.1 with PyTorch 2.3.x"
echo "[INFO] If model access fails, do one of:"
echo "       export HF_TOKEN=..."
echo "       hf auth login"
