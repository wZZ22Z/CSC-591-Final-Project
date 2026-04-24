from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .config import resolve_model_name
from .hf_auth import resolve_hf_token


DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    key = dtype_str.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return DTYPE_MAP[key]


def _resolve_runtime_device(device: str, allow_cpu: bool = False) -> torch.device:
    key = device.lower()
    if key.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Config requested CUDA device, but torch.cuda.is_available() is False. "
                "Ensure GPU is visible and CUDA-enabled PyTorch is installed."
            )
        try:
            target = torch.device(device)
        except Exception as exc:
            raise ValueError(f"Invalid CUDA device string: {device}") from exc

        if target.index is not None and target.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested CUDA device {device}, but only {torch.cuda.device_count()} visible device(s) exist."
            )
        return target

    if key == "cpu":
        if not allow_cpu:
            raise RuntimeError(
                "Config requested CPU device, but this pipeline enforces GPU execution. "
                "Set device to 'cuda' or 'cuda:N'."
            )
        return torch.device("cpu")

    raise ValueError(f"Unsupported device: {device}. Use 'cuda', 'cuda:N', or 'cpu'.")


def load_tokenizer_and_model(
    model_name_or_alias: str,
    dtype: str = "bfloat16",
    device: str = "cuda",
    trust_remote_code: bool = False,
    tokenizer_kwargs: Dict[str, Any] | None = None,
    allow_cpu: bool = False,
) -> Tuple[Any, Any, str]:
    hf_name = resolve_model_name(model_name_or_alias)
    tok_kwargs = tokenizer_kwargs or {}

    token, _token_source = resolve_hf_token()
    if token is not None:
        tok_kwargs.setdefault("token", token)

    tokenizer = AutoTokenizer.from_pretrained(
        hf_name,
        trust_remote_code=trust_remote_code,
        **tok_kwargs,
    )

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = get_torch_dtype(dtype)
    model_kwargs = {
        "trust_remote_code": trust_remote_code,
        "token": token,
    }
    # Newer Transformers prefers `dtype`; older releases still use `torch_dtype`.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf_name,
            dtype=torch_dtype,
            **model_kwargs,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            hf_name,
            torch_dtype=torch_dtype,
            **model_kwargs,
        )

    runtime_device = _resolve_runtime_device(device, allow_cpu=allow_cpu)
    model = model.to(runtime_device)
    resolved_device = str(runtime_device)

    model.eval()
    return tokenizer, model, resolved_device


def load_model_config(model_name_or_alias: str, trust_remote_code: bool = False) -> Any:
    hf_name = resolve_model_name(model_name_or_alias)
    token, _token_source = resolve_hf_token()
    return AutoConfig.from_pretrained(
        hf_name,
        trust_remote_code=trust_remote_code,
        token=token,
    )
