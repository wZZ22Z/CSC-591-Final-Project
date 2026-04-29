# CSC591-Final Project

KV Cache Quantization: Asymmetric K/V Bit Allocation and Fine-Grained Precision

Group member: Zizhong Wang

Qwen3-8B / Llama-3.1-8B, RULER Hotpot, 4096 context

---

## Background and Motivation

- Long-context decoding stores a KV cache for every layer, head, and token.
- KV memory grows linearly with context length and can become a bottleneck at 4K+ context.
- Quantizing KV cache can reduce memory, but overly coarse quantization can damage retrieval QA accuracy.
- Goal: preserve long-context accuracy while reducing KV payload and memory footprint.

---

## SOTA Method: KIVI

- KIVI quantizes older KV cache while keeping a residual window of recent tokens in FP16.
- It uses asymmetric treatment of K and V: K per-channel, V per-token.
- This is motivated by different outlier structure in keys and values.
- KIVI-style quantization is the baseline foundation for controlled bit-allocation tests.

---

## Observed K Outliers Across Models

![Qwen3-8B K outlier](figures/qwen3_8b_k_outlier_abs3d.png)

![Llama-3.1-8B K outlier](figures/llama3_1_8b_k_outlier_abs3d.png)

Both models show sparse high-magnitude key activations, supporting KIVI's K per-channel quantization motivation.

---

## Our Contributions

- Reproduce KIVI-style residual-window KV quantization on Qwen3-8B and Llama-3.1-8B.
- Directly test the proposal question: K4/V2 vs K2/V4 under similar payload.
- Compare all-token quantization against KIVI-style residual-window quantization.
- Implement config-driven layer/head KV quantization with JSON overrides.
- Evaluate layerwise/headwise high-bit allocation and granularity as advanced extensions.

---

## Design and Implementation

- `QuantizedCacheStepper` applies quantization during cached decoding.
- `AsymmetricKVQuantizer` supports global, layerwise, headwise, and layer-head configs.
- Layer/head JSON overrides resolve to per-layer/per-head K/V bit and granularity settings.
- Evaluation scripts collect quality, memory estimates, context scaling, and lm_eval accuracy.

---

## Experimental Setup

| Item | Setting |
|---|---|
| Task | `ruler_qa_hotpot` |
| Accuracy eval | `lm_eval`, `limit=25`, `num_fewshot=0` |
| Context length | `4096` |
| Batch size | `1` |
| Residual window | `128` recent KV tokens in FP16 |
| Group size | `32` |
| Quant mode | `asymmetric_minmax` |

Note: `kv_payload_ratio_fp16` is average K/V payload bits vs FP16 and excludes scale/residual overhead. `memory_table.csv` ratios include residual-window and scale-overhead estimates.

---

## KIVI Reproduction: Accuracy vs Payload

| Model | Config | Payload vs FP16 | Accuracy |
|---|---|---:|---:|
| Qwen3-8B | FP16 baseline | 1.0000 | 0.56 |
| Qwen3-8B | KIVI K2/V2 | 0.1250 | 0.64 |
| Qwen3-8B | KIVI K4/V2 | 0.1875 | 0.60 |
| Qwen3-8B | KIVI K2/V4 | 0.1875 | 0.48 |
| Qwen3-8B | KIVI K4/V4 | 0.2500 | 0.56 |
| Llama-3.1-8B | FP16 baseline | 1.0000 | 0.64 |
| Llama-3.1-8B | KIVI K2/V2 | 0.1250 | 0.64 |
| Llama-3.1-8B | KIVI K4/V4 | 0.2500 | 0.64 |

KIVI-style residual-window quantization preserves baseline-level accuracy on this 25-sample subset. It is the baseline task before the proposal's K/V allocation comparison.

---

## Core Proposal Question: More Bits to K or V?

| Model / setting | K4/V2 acc. | K2/V4 acc. | Payload | Observed direction |
|---|---:|---:|---:|---|
| Qwen3-8B, KIVI-style | 0.60 | 0.48 | 0.1875 | K > V |
| Qwen3-8B, all-token Kpc/Vpt | 0.32 | 0.12 | 0.1875 | K > V |
| Qwen3-8B, all-token Kpt/Vpt | 0.32 | 0.08 | 0.1875 | K > V |
| Llama-3.1-8B, KIVI-style | 0.64 | 0.64 | 0.1875 | Tie on 25 samples |

Under matched payload, Qwen3-8B consistently benefits more from extra K bits than extra V bits. Since one sample changes accuracy by 0.04, this is an observed trade-off rather than a definitive statistical claim.

---

## Fine-Grained Layerwise Setup

Fixed for all layerwise granularity runs:

- Default low-bit setting: `K2/V2`
- Selected high-bit layers: layers `0,1,2,3` use `K4/V4`
- Residual window: `128`
- Group size: `32`
- Payload-bit ratio: `0.1389`

Only variable changed:

- `Kpc/Vpt`, `Kpc/Vpc`, `Kpt/Vpc`, `Kpt/Vpt`
- `pc = per-channel`, `pt = per-token`

---

## Layerwise Granularity Result

![Layerwise granularity accuracy](figures/fig2_layerwise_granularity_accuracy.png)

With the same layers, bits, and payload, `K per-channel` preserves baseline-level accuracy on this 25-sample subset.

---

## Observed Efficiency Frontier

![Efficiency frontier](figures/fig3_efficiency_frontier.png)

Selective layerwise allocation shows a better observed accuracy/payload trade-off:

| Config | Payload vs FP16 | Accuracy |
|---|---:|---:|
| Global KIVI K4/V4 Kpc/Vpt | 0.2500 | 0.56 |
| Selective layerwise K2/V2 + layers 0-3 at K4/V4, Kpc/Vpt | 0.1389 | 0.64 |

---

## Preliminary Headwise Evidence

![Headwise quality memory](figures/fig4_headwise_quality_memory.png)

Headwise runs currently support the trend through next-token quality and memory:

| Config | Memory ratio vs FP16 | Avg NLL |
|---|---:|---:|
| Headwise K4/V2 Kpc/Vpt | 0.1714 | 9.65e-06 |
| Headwise K2/V4 Kpc/Vpt | 0.1714 | 3.28e-05 |
| Headwise K4/V2 Kpt/Vpt | 0.1750 | 7.73 |

Interpretation: this is a quality/NLL proxy, not lm_eval accuracy. Treat it as preliminary appendix evidence.

---

## Takeaways

1. KIVI-style residual-window KV quantization is reproduced on Qwen3-8B and Llama-3.1-8B.
2. Under matched payload, observed Qwen3-8B results favor K4/V2 over K2/V4.
3. Residual-window mechanics matter: all-token K2/V2 collapses, while KIVI K2/V2 preserves baseline-level accuracy.
4. Layerwise allocation and granularity are advanced extensions beyond the proposal baseline.
5. Headwise results are preliminary NLL/memory evidence, not final accuracy evidence.

---

## Repro Commands

KIVI-style run:

```bash
bash run_kivi_eval.sh --model all
```

Layerwise 25-sample granularity accuracy:

```bash
bash run_layerwise_granularity_acc_25.sh
```

Headwise 25-sample follow-up:

```bash
bash run_headwise_acc_25.sh
```

---

## Appendix: Included Files

- Slide deck: `CSC591_Final_Project_KV_Cache_Quantization.pptx`
- Editable outline: `slides.md`
- Figures: `figures/*.png`
- Tables: `tables/*.csv`
- Config/scripts: `configs/`
- Full result writeup: `result_source.md`
