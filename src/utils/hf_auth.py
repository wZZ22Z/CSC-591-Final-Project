from __future__ import annotations

import os
from typing import Tuple

try:
    from huggingface_hub import get_token as hf_get_token
except Exception:  # pragma: no cover - defensive fallback
    hf_get_token = lambda: None


def resolve_hf_token() -> Tuple[str | None, str]:
    """Resolve HF auth token with explicit env override, then cached login."""
    token = os.getenv("HF_TOKEN")
    if token:
        return token, "HF_TOKEN"

    token = os.getenv("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token, "HUGGINGFACE_HUB_TOKEN"

    token = hf_get_token()
    if token:
        return token, "hf_auth_cache"

    return None, "none"
