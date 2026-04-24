from __future__ import annotations

import argparse
import importlib
import platform
import sys

REQUIRED = [
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "matplotlib",
    "seaborn",
    "pandas",
    "numpy",
    "scipy",
    "yaml",
    "tqdm",
    "lm_eval",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate local Python/CUDA environment.")
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail if CUDA is not available.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Python version: {platform.python_version()}")
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        raise SystemExit("Python >= 3.10 is required")

    missing = []
    for pkg in REQUIRED:
        try:
            importlib.import_module(pkg)
        except Exception:
            missing.append(pkg)

    if missing:
        raise SystemExit(f"Missing required packages: {missing}")

    import torch
    import transformers

    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Transformers version: {transformers.__version__}")
    if torch.cuda.is_available():
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"GPU count: {torch.cuda.device_count()}")
    elif args.require_cuda:
        raise SystemExit("CUDA is required for this run, but torch.cuda.is_available() is False.")

    if not hasattr(transformers, "Qwen3Config"):
        print("[WARN] transformers build does not include Qwen3 support.")
        print("[WARN] qwen3_8b workflows will fail until you upgrade transformers.")
        print("[WARN] Suggested fix: pip install --upgrade 'transformers>=4.57.1'")

    print("Environment check passed")


if __name__ == "__main__":
    main()
