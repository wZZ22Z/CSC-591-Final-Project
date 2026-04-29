You are helping me extend my KV cache fake quantization codebase.

Context:
I have already implemented a basic KIVI-style fakequant baseline for KV cache quantization. The current implementation supports K/V bit-widths and granularity choices such as K per-channel and V per-token, but it currently quantizes the whole KV cache directly. This is more aggressive than real KIVI.

Now I want to implement one missing KIVI feature only:

KIVI-style token grouping + full-precision residual window.

This task is separate from the layer/head customized quantization task. Do not implement layer-wise or head-wise mixed precision in this task unless the code already supports it. Focus only on adding group-wise token quantization and recent-token residual cache behavior.

Main goal:
Add fakequant support that simulates KIVI’s grouped quantized cache plus full-precision residual cache:

- Older KV tokens are fake-quantized.
- Recent KV tokens are kept in full precision.
- Old K tokens are quantized in token groups with per-channel quantization.
- Old V tokens are quantized with KIVI-style per-token quantization, optionally with channel grouping if the existing code supports it.
- All quantization must remain fake quantization: quantize and dequantize back to floating point before attention.

Important:
Do not implement real int packing, real compressed storage, custom CUDA kernels, or memory-efficient kernels. This task only simulates KIVI quantization effects for evaluation.

Required behavior:

1. Preserve existing baseline behavior
- Do not remove or break the current all-token fakequant behavior.
- Existing scripts and command-line arguments should still work.
- The default mode should remain backward compatible unless explicitly changed by a new flag.
- Add the new residual-window behavior as an optional mode.

2. Add new CLI/config parameters

Please add the following arguments:

--kv-residual-length
    Integer. Number of most recent tokens to keep in full precision.
    Example default for KIVI-style behavior: 128.
    If set to 0, quantize all tokens as the current implementation does.

--kv-group-size
    Integer. Token group size for grouped quantization.
    Example default for KIVI-style behavior: 32.

--keep-recent-kv-fp16
    Boolean flag. If enabled, keep the last kv_residual_length tokens unquantized.

--quantize-old-tokens-only
    Boolean flag. If enabled, only tokens before the residual window are fake-quantized.

If the codebase already has a configuration system, integrate these options into it cleanly.

Suggested modes:
- Current behavior:
  --kv-residual-length 0
  or keep-recent-kv-fp16 disabled

- KIVI-style behavior:
  --kv-group-size 32
  --kv-residual-length 128
  --keep-recent-kv-fp16
  --quantize-old-tokens-only

3. Tensor shape handling

The code should support the KV tensor layout used by the current model implementation. Common layouts include:

[B, H, S, D]
or
[B, S, H, D]

Please inspect the existing code and correctly identify:
- batch dimension
- head dimension
- sequence/token dimension
- head_dim/channel dimension

Do not hard-code a layout unless the existing codebase already assumes one.

4. K fakequant behavior

For K cache, implement grouped token-wise per-channel fake quantization.

Assume logical K shape:

K: [batch, num_heads, seq_len, head_dim]

If residual length R > 0:

recent_K = K[:, :, -R:, :]
old_K = K[:, :, :-R, :]

Only old_K should be fake-quantized.

Then split old_K along the token dimension into groups of size G:

old_K group 0: tokens [0 : G]
old_K group 1: tokens [G : 2G]
...

For each group, apply K fakequant using the selected K granularity.

For KIVI default:
- K granularity = per_channel
- This means each channel/head_dim dimension should have its own quantization scale inside each token group.
- The scale/zero-point should be computed over the token dimension within that group.

In logical terms, for each batch/head/group/channel:
- collect values across tokens in that group for one channel
- compute quantization parameters
- quantize and dequantize those values

After quantization:
quantized_old_K + recent_K should be concatenated back along the token dimension.

The output K tensor must:
- have the same shape as input K
- remain floating point
- remain on the same device
- preserve dtype as much as possible

5. V fakequant behavior

For V cache, implement KIVI-style old-token fakequant with recent-token residual window.

Assume logical V shape:

V: [batch, num_heads, seq_len, head_dim]

If residual length R > 0:

recent_V = V[:, :, -R:, :]
old_V = V[:, :, :-R, :]

Only old_V should be fake-quantized.

For KIVI default:
- V granularity = per_token
- This means each token’s value vector should have its own quantization parameters.
- If the existing implementation supports grouping along head_dim, reuse it.
- Otherwise, implement per-token quantization over the head_dim dimension.

After quantization:
quantized_old_V + recent_V should be concatenated back along the token dimension.

The output V tensor must:
- have the same shape as input V
- remain floating point
- remain on the same device
- preserve dtype as much as possible

6. Handling short sequences and edge cases

Please handle these cases cleanly:

- If seq_len <= residual_length:
  Do not quantize anything. Return K/V unchanged or cloned safely if needed.

- If residual_length == 0:
  Quantize all tokens using the existing fakequant behavior, but with group_size if applicable.

- If old token length is not divisible by group_size:
  Either quantize the final partial group correctly or leave the final partial group in full precision. Choose the cleaner implementation and document the choice in comments.
  Prefer quantizing the final partial group unless this breaks the existing fakequant implementation.

- If group_size <= 0:
  Raise a clear error.

- If residual_length < 0:
  Raise a clear error.

- If unsupported granularity is requested:
  Raise a clear error.

7. Relationship to RoPE

Do not move the RoPE position unless absolutely necessary.

KIVI quantizes K after RoPE in the standard LLaMA-style implementation. Therefore, if the current code applies RoPE before fakequant, keep that behavior.

The intended order is:

hidden states
 -> q_proj / k_proj / v_proj
 -> reshape into heads
 -> apply RoPE to Q and K
 -> split KV into old quantized part and recent full-precision residual part
 -> fakequant old K/V
 -> concatenate old fakequant KV with recent full-precision KV
 -> attention

Do not quantize pre-RoPE K unless the code already has an explicit option for that.

8. Logging

Add concise logging that reports:

- Whether residual-window KIVI-style fakequant is enabled.
- kv_group_size.
- kv_residual_length.
- Whether recent KV tokens are kept full precision.
- Number of tokens quantized and number of tokens kept full precision for each forward pass, or at least once for sanity/debug mode.
- Effective estimated average bit-width or memory ratio if the code already reports memory estimates.

Avoid excessive logging inside every generation step unless a debug flag is enabled.

9. Estimated memory reporting

Even though this is fakequant, add or update memory estimation if possible.

For a sequence length S, residual length R, K bits Bk, V bits Bv, and FP dtype bits F, estimate:

quantized_tokens = max(S - R, 0)
residual_tokens = min(S, R)

Estimated K memory:
quantized_tokens * Bk + residual_tokens * F

Estimated V memory:
quantized_tokens * Bv + residual_tokens * F

This does not need to include exact scale/zero-point overhead unless the existing code already models it. If scale overhead is included, document it clearly.

10. Tests / sanity checks

Please add lightweight tests or a small debug script to verify:

- Output K/V shapes match input shapes.
- Output K/V tensors remain floating-point.
- If seq_len <= residual_length, K/V are unchanged.
- If residual_length = 0, all tokens are quantized.
- If residual_length = 128 and seq_len > 128, only tokens before the last 128 are quantized.
- Recent tokens are exactly unchanged after fakequant.
- Old tokens are changed by fakequant for low-bit settings.
- K grouping along token dimension works for group_size = 32.
- Final partial token group is handled correctly.

Do not run expensive lm_eval jobs automatically. Only run small tensor-level sanity tests if needed.

11. Example commands to provide

After implementation, provide example command lines for:

A. Existing all-token fakequant baseline:
--k-bits 2 --v-bits 2 --k-granularity per_channel --v-granularity per_token --kv-residual-length 0

B. KIVI-style fakequant simulation:
--k-bits 2 --v-bits 2 --k-granularity per_channel --v-granularity per_token --kv-group-size 32 --kv-residual-length 128 --keep-recent-kv-fp16 --quantize-old-tokens-only

C. K4/V2 with KIVI-style residual window:
--k-bits 4 --v-bits 2 --k-granularity per_channel --v-granularity per_token --kv-group-size 32 --kv-residual-length 128 --keep-recent-kv-fp16 --quantize-old-tokens-only

D. Ablation for residual length:
--kv-residual-length 32
--kv-residual-length 64
--kv-residual-length 128

Deliverable:
Modify the codebase to support KIVI-style grouped fake quantization with a full-precision recent-token residual window. Preserve the existing all-token fakequant baseline. Provide clean CLI/config options, lightweight sanity tests, and example commands. Do not implement real compression, int packing, CUDA kernels, or layer/head customization in this task.