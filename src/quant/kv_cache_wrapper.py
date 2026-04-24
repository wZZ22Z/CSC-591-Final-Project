from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

from src.analysis.common import to_legacy_past_key_values, to_model_past_key_values
from src.quant.kv_quantizer import AsymmetricKVQuantizer


@dataclass
class StepOutput:
    logits: torch.Tensor
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]


class QuantizedCacheStepper:
    """
    Lightweight wrapper that simulates KV quantization by quantize->dequantize
    on the cache. Old tokens are not re-quantized repeatedly.
    """

    def __init__(self, model: Any, quantizer: Optional[AsymmetricKVQuantizer] = None) -> None:
        self.model = model
        self.quantizer = quantizer

    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Any] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> StepOutput:
        model_past_key_values = to_model_past_key_values(past_key_values)
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=model_past_key_values,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )

        raw_pkv = to_legacy_past_key_values(outputs.past_key_values)
        if self.quantizer is not None:
            prev_quant_pkv = (
                to_legacy_past_key_values(past_key_values) if past_key_values is not None else None
            )
            pkv = self.quantizer.quantize_past_key_values_incremental(
                new_past_key_values=raw_pkv,
                prev_quantized_past_key_values=prev_quant_pkv,
            )
        else:
            pkv = raw_pkv

        return StepOutput(logits=outputs.logits, past_key_values=pkv)
