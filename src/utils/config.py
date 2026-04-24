from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


MODEL_NAME_MAP = {
    "qwen3_8b": "Qwen/Qwen3-8B",
    "llama3_1_8b": "meta-llama/Llama-3.1-8B-Instruct",
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_model_name(model_alias_or_hf_name: str) -> str:
    if model_alias_or_hf_name in MODEL_NAME_MAP:
        return MODEL_NAME_MAP[model_alias_or_hf_name]
    return model_alias_or_hf_name


def resolve_model_alias(model_alias_or_hf_name: str) -> str:
    rev = {v: k for k, v in MODEL_NAME_MAP.items()}
    return rev.get(model_alias_or_hf_name, model_alias_or_hf_name.replace("/", "_").lower())
