You are helping me extend my CSC 591 final project codebase for KV cache quantization.

Context:
I have already completed the basic KIVI baseline reproduction and validation. The baseline supports KIVI-style fake quantization for KV cache, including asymmetric treatment of K and V. Now I want to implement the advanced task described in my project direction: customized quantization precision and granularity for different layers and attention heads.

Important:
This is an ADVANCED task, not a replacement for the baseline task. You must preserve all existing baseline functionality and behavior. The original KIVI-style baseline should still work exactly as before when no advanced configuration is provided.

Main goal:
Add configurable fake quantization support so that different transformer layers and different attention heads can use different quantization bit-widths and/or granularity settings for K and V.

Requirements:

1. Preserve baseline behavior
- Do not remove or break the existing KIVI baseline.
- The default behavior should remain the same as the current baseline.
- Existing command-line arguments, scripts, and baseline configs should continue to work.
- If the user only specifies global K/V bit-widths, the code should behave like the current asymmetric K/V baseline.

2. Use fake quantization only
- All quantization in this task must be fake quantization.
- Do not implement real int packing, custom CUDA kernels, or actual compressed storage.
- Quantize and then dequantize K/V tensors before attention, so the attention computation still receives floating-point tensors.
- The purpose is to evaluate quality sensitivity and simulate quantization effects, not to achieve real memory reduction.
- However, the code may report estimated effective KV cache size based on the selected bit-widths.

3. Add configurable quantization parameters
Add support for the following parameter levels:

A. Global configuration:
- Same K/V bit-width and granularity applied to all layers and all heads.
- Example: K2/V2, K4/V2, K2/V4, K4/V4.
- This should match the current baseline style.

B. Per-layer configuration:
- Allow each transformer layer to use different K and V bit-widths.
- Allow each layer to use different K and V quantization granularity.
- Example: early layers use K4/V4, middle layers use K4/V2, late layers use K2/V2.

C. Per-head configuration:
- Allow different attention heads to use different K and V bit-widths.
- Allow different heads to use different K and V granularity.
- This can be global across all layers or specified inside each layer.

D. Per-layer-per-head configuration:
- The most general mode.
- Each layer and each head can have independent K/V bit-width and granularity settings.

4. Granularity options
Support multiple fake quantization granularities, at minimum:
- per-token
- per-channel
- per-head
- per-tensor

Use the existing KIVI convention as the default:
- K default granularity: per-channel
- V default granularity: per-token

If the existing implementation already has different names for these granularities, reuse the existing naming style when possible.

5. Suggested CLI/config interface
Please add a clean interface that supports both simple command-line arguments and advanced JSON config.

Global options:
- --k-bits
- --v-bits
- --k-granularity
- --v-granularity

Advanced options:
- --kv-quant-config path/to/config.json

The JSON config should support layer/head customization. For example:

{
  "default": {
    "k_bits": 2,
    "v_bits": 2,
    "k_granularity": "per_channel",
    "v_granularity": "per_token"
  },
  "layers": {
    "0": {
      "k_bits": 4,
      "v_bits": 4
    },
    "1": {
      "k_bits": 4,
      "v_bits": 2,
      "heads": {
        "0": {
          "k_bits": 4,
          "v_bits": 4,
          "k_granularity": "per_channel",
          "v_granularity": "per_token"
        },
        "1": {
          "k_bits": 2,
          "v_bits": 2
        }
      }
    }
  },
  "heads": {
    "0": {
      "k_bits": 4,
      "v_bits": 2
    }
  }
}

Resolution rule:
- Start from the default config.
- Apply global CLI overrides if provided.
- Apply global per-head overrides if provided.
- Apply per-layer overrides if provided.
- Apply per-layer-per-head overrides last.
- The most specific setting should always win.

6. Quantization implementation details
The implementation should work with KV tensor shapes commonly used in transformer models, for example:
- [batch, num_heads, seq_len, head_dim]
or equivalent shapes used in the current codebase.

Please inspect the existing code carefully and adapt to its actual tensor layout.

Fake quantization should:
- Compute scale and zero-point or symmetric scale depending on the existing baseline design.
- Quantize to the selected bit-width.
- Clamp to the valid quantized range.
- Dequantize back to floating-point.
- Preserve dtype/device compatibility as much as possible.

Please avoid unnecessary CPU-GPU transfers.

7. Experimental configurations to support
At minimum, the final implementation should make it easy to run:

Baseline/global configs:
- K2/V2
- K4/V2
- K2/V4
- K4/V4

Advanced configs:
- layer-wise K/V bit allocation
- head-wise K/V bit allocation
- layer-wise granularity selection
- head-wise granularity selection

Example advanced experiments:
- More bits for early layers, fewer bits for later layers.
- More bits for attention heads that are more sensitive.
- K per-channel and V per-token as baseline.
- Compare alternative granularities such as K per-token or V per-channel for selected layers/heads.

8. Logging and reporting
Add clear logging for:
- Whether baseline mode or advanced config mode is used.
- The final resolved K/V quantization config for each layer/head.
- Estimated effective KV cache bit-width or memory ratio.
- Any invalid config entries.

The code should fail clearly with helpful error messages if:
- A layer index is out of range.
- A head index is out of range.
- An unsupported granularity is selected.
- An invalid bit-width is provided.

9. Code quality
- Keep the implementation modular.
- Avoid hard-coding model-specific layer counts or head counts unless already done by the existing code.
- Add helper functions/classes if needed, for example:
  - KVQuantConfig
  - resolve_layer_head_quant_config(...)
  - fake_quant_kv(...)
  - estimate_kv_cache_size(...)
- Keep backward compatibility with the current scripts.
- Do not make large unrelated refactors.

10. Tests / sanity checks
Please add lightweight sanity checks or test scripts if appropriate:
- Confirm baseline mode still works.
- Confirm global K2/V2 and K4/V2 configs work.
- Confirm per-layer config overrides default.
- Confirm per-head config overrides default.
- Confirm per-layer-per-head config overrides all other settings.
- Confirm fake quantized outputs have the same shape as original K/V tensors.
- Confirm fake quantized outputs remain floating-point tensors.

Deliverable:
Modify the codebase to support advanced layer/head-aware fake KV cache quantization while preserving the original KIVI baseline. Also provide example JSON config files and example command lines for running:
1. Original baseline behavior.
2. Global asymmetric K/V bit allocation.
3. Per-layer customized quantization.
4. Per-head customized quantization.
5. Per-layer-per-head customized quantization.

Do not implement real compression or custom kernels in this task. This task is only for fakequant-based experimental evaluation.