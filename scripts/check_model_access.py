from __future__ import annotations

import argparse
import sys
from pathlib import Path

import transformers
from transformers import AutoConfig

# Allow `python scripts/check_model_access.py ...` from repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import MODEL_NAME_MAP
from src.utils.hf_auth import resolve_hf_token


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check Hugging Face model access for target models.")
    p.add_argument("--model", type=str, required=True, choices=["qwen3_8b", "llama3_1_8b", "all"])
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def _has_qwen3_support() -> bool:
    return hasattr(transformers, "Qwen3Config")


def _is_unknown_architecture_error(exc: Exception) -> bool:
    msg = str(exc)
    needles = [
        "does not recognize this architecture",
        "model type `qwen3`",
        "model type 'qwen3'",
    ]
    return any(n in msg for n in needles)


def _is_gated_repo_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    needles = [
        "gated repo",
        "access is restricted",
        "you are not in the authorized list",
        "403 client error",
    ]
    return any(n in msg for n in needles)


def _check_one(hf_name: str, trust_remote_code: bool, token: str | None, token_source: str) -> bool:
    try:
        _ = AutoConfig.from_pretrained(hf_name, token=token, trust_remote_code=trust_remote_code)
        print(f"[OK] Access/config load succeeded: {hf_name}")
        return True
    except Exception as e:
        if _is_unknown_architecture_error(e):
            print(
                f"[FAIL] Cannot access {hf_name}: installed transformers=={transformers.__version__} "
                "does not support this model architecture."
            )
            print("       Upgrade with: pip install --upgrade 'transformers>=4.57.1'")
            return False
        if _is_gated_repo_error(e):
            print(f"[FAIL] Cannot access {hf_name}: gated model access denied.")
            print("       Request/accept access on the model page and verify account with: hf auth whoami")
            if token_source in {"HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"}:
                print(f"       Token source: {token_source} (env override).")
                print("       If this is the wrong token, unset it and retry.")
            elif token_source == "hf_auth_cache":
                print("       Token source: cached token from `hf auth login`.")
            else:
                print("       No token detected. Run: hf auth login")
            print(f"       Full error: {e}")
            return False
        print(f"[FAIL] Cannot access {hf_name}: {e}")
        return False


def main() -> None:
    args = parse_args()
    token, token_source = resolve_hf_token()

    targets = MODEL_NAME_MAP.values() if args.model == "all" else [MODEL_NAME_MAP[args.model]]
    needs_qwen3 = args.model in {"qwen3_8b", "all"}

    if token_source in {"HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"}:
        print(f"[INFO] Using token from {token_source} environment variable.")
    elif token_source == "hf_auth_cache":
        print("[INFO] Using cached token from `hf auth login`.")
    else:
        print("[INFO] No explicit HF token found; trying anonymous access.")

    if needs_qwen3 and not _has_qwen3_support():
        print(
            f"[FAIL] transformers=={transformers.__version__} in this environment does not include "
            "Qwen3 architecture support required by Qwen/Qwen3-8B."
        )
        print("Upgrade with: pip install --upgrade 'transformers>=4.57.1'")
        raise SystemExit(1)

    ok = True
    for hf_name in targets:
        ok = (
            _check_one(
                hf_name,
                trust_remote_code=args.trust_remote_code,
                token=token,
                token_source=token_source,
            )
            and ok
        )

    if not ok:
        print("\nModel access check failed.")
        print("If authentication is required, ensure one of the following:")
        print("1) export HF_TOKEN=<your_token>")
        print("2) hf auth login")
        print("If architecture support is missing, upgrade transformers.")
        raise SystemExit(1)

    print("Model access check passed")


if __name__ == "__main__":
    main()
