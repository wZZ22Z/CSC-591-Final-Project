from __future__ import annotations

from typing import Any, List, Optional

import torch
from lm_eval.models.huggingface import HFLM

from src.analysis.common import to_legacy_past_key_values, to_model_past_key_values
from src.quant.kv_quantizer import AsymmetricKVQuantizer


class KVQuantizedHFLM(HFLM):
    """
    lm_eval HuggingFace backend wrapper that applies KV fake-quantization on cache reuse.

    This wrapper keeps compatibility with lm_eval's HFLM interface, while overriding
    causal `_model_call` and `_model_generate` paths to use an explicit decode loop.
    """

    def __init__(self, *args: Any, kv_quantizer: Optional[AsymmetricKVQuantizer] = None, **kwargs: Any) -> None:
        self.kv_quantizer = kv_quantizer
        super().__init__(*args, **kwargs)

    def set_kv_quantizer(self, quantizer: Optional[AsymmetricKVQuantizer]) -> None:
        self.kv_quantizer = quantizer

    def _quantize_cache_incremental(
        self,
        new_past_key_values: Any,
        prev_quantized_past_key_values: Any | None,
    ) -> Any:
        if self.kv_quantizer is None:
            return to_legacy_past_key_values(new_past_key_values)
        return self.kv_quantizer.quantize_past_key_values_incremental(
            new_past_key_values=new_past_key_values,
            prev_quantized_past_key_values=prev_quantized_past_key_values,
        )

    def _model_call(
        self,
        inps: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Seq2seq paths and non-quantized baseline should use the parent implementation.
        if self.kv_quantizer is None or attn_mask is not None or labels is not None:
            return super()._model_call(inps=inps, attn_mask=attn_mask, labels=labels)

        # Causal model path: explicitly decode token-by-token so KV cache quantization is active.
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.mixed_precision_dtype,
                enabled=self.mixed_precision_dtype is not None,
            ),
        ):
            batch_size, seq_len = inps.shape
            if seq_len <= 0:
                raise ValueError("Input sequence length must be > 0")

            logits_steps: List[torch.Tensor] = []
            past = None

            for t in range(seq_len):
                token_t = inps[:, t : t + 1]
                outputs = self.model(
                    input_ids=token_t,
                    past_key_values=to_model_past_key_values(past),
                    use_cache=True,
                )
                logits_steps.append(outputs.logits)

                raw_past = to_legacy_past_key_values(outputs.past_key_values)
                past = self._quantize_cache_incremental(
                    new_past_key_values=raw_past,
                    prev_quantized_past_key_values=past,
                )

            logits = torch.cat(logits_steps, dim=1)
            if logits.shape[:2] != (batch_size, seq_len):
                raise RuntimeError(
                    "Unexpected logits shape from quantized decode path: "
                    f"got={tuple(logits.shape)} expected_prefix={(batch_size, seq_len)}"
                )
            return logits

    def _model_generate(
        self,
        context: torch.Tensor,
        max_length: int,
        stop: list[str],
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        if self.kv_quantizer is None:
            return super()._model_generate(context=context, max_length=max_length, stop=stop, **generation_kwargs)

        # Keep custom path deterministic and simple.
        do_sample = generation_kwargs.get("do_sample", False)
        if do_sample:
            return super()._model_generate(context=context, max_length=max_length, stop=stop, **generation_kwargs)

        eos_token_id = generation_kwargs.get("eos_token_id", self.tokenizer.eos_token_id)
        generated = context.clone()
        decoded_tails = ["" for _ in range(generated.shape[0])]

        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.mixed_precision_dtype,
                enabled=self.mixed_precision_dtype is not None,
            ),
        ):
            prefill = self.model(input_ids=generated, use_cache=True)
            next_logits = prefill.logits[:, -1, :]
            past = self._quantize_cache_incremental(
                new_past_key_values=to_legacy_past_key_values(prefill.past_key_values),
                prev_quantized_past_key_values=None,
            )

            finished = torch.zeros(generated.shape[0], dtype=torch.bool, device=generated.device)

            while generated.shape[1] < max_length:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)

                if eos_token_id is not None:
                    finished = finished | (next_token.squeeze(-1) == eos_token_id)

                if stop:
                    pieces = self.tokenizer.batch_decode(next_token, skip_special_tokens=False)
                    for idx, piece in enumerate(pieces):
                        decoded_tails[idx] = (decoded_tails[idx] + piece)[-256:]
                        for s in stop:
                            if s and s in decoded_tails[idx]:
                                finished[idx] = True
                                break

                if torch.all(finished):
                    break

                out = self.model(
                    input_ids=next_token,
                    past_key_values=to_model_past_key_values(past),
                    use_cache=True,
                )
                next_logits = out.logits[:, -1, :]
                raw_past = to_legacy_past_key_values(out.past_key_values)
                past = self._quantize_cache_incremental(
                    new_past_key_values=raw_past,
                    prev_quantized_past_key_values=past,
                )

        return generated
