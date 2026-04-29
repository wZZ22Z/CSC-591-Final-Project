# KV Cache Quantization Result Summary

## Experimental Setup

All reported accuracy numbers use `ruler_qa_hotpot` with `max_seq_length=4096`, `limit=25`, `batch_size=1`, and `num_fewshot=0`.

The main comparison uses Qwen3-8B. KIVI reproduction is also checked on Llama-3.1-8B. The fine-grained comparison fixes all variables except the granularity choice:

- low-bit default: `K2/V2`
- selected high-bit layers: layers `0,1,2,3` use `K4/V4`
- residual window: `128`
- token group size: `32`
- quantization mode: `asymmetric_minmax`
- only changed variable: `K/V` granularity

## Figures

![KIVI accuracy vs payload](results_figures/fig1_kivi_accuracy_vs_payload.png)

![Layerwise granularity accuracy](results_figures/fig2_layerwise_granularity_accuracy.png)

![Efficiency frontier](results_figures/fig3_efficiency_frontier.png)

![Headwise quality memory](results_figures/fig4_headwise_quality_memory.png)

## Claim 1: KIVI Is Reproduced

The KIVI-style residual-window setup preserves task accuracy at a much smaller KV payload.

For Qwen3-8B:

| Config | KV payload ratio vs FP16 | Accuracy |
|---|---:|---:|
| FP16 baseline | 1.0000 | 0.56 |
| KIVI K2/V2 Kpc/Vpt R128 G32 | 0.1250 | 0.64 |
| KIVI K4/V2 Kpc/Vpt R128 G32 | 0.1875 | 0.60 |
| KIVI K2/V4 Kpc/Vpt R128 G32 | 0.1875 | 0.48 |
| KIVI K4/V4 Kpc/Vpt R128 G32 | 0.2500 | 0.56 |

For Llama-3.1-8B:

| Config | KV payload ratio vs FP16 | Accuracy |
|---|---:|---:|
| FP16 baseline | 1.0000 | 0.64 |
| KIVI K2/V2 Kpc/Vpt R128 G32 | 0.1250 | 0.64 |
| KIVI K4/V2 Kpc/Vpt R128 G32 | 0.1875 | 0.64 |
| KIVI K2/V4 Kpc/Vpt R128 G32 | 0.1875 | 0.64 |
| KIVI K4/V4 Kpc/Vpt R128 G32 | 0.2500 | 0.64 |

This reproduces the KIVI direction: keeping recent KV in FP16 and quantizing older KV with `K per-channel / V per-token` can reduce the KV payload to roughly `12.5%-25%` of FP16 while maintaining comparable accuracy on this 25-sample RULER subset.

The contrast with all-token quantization is also clear on Qwen3-8B: all-token `K2/V2` without residual-window mechanics achieved only `0.12` accuracy at the same payload ratio `0.125`, while KIVI-style `K2/V2` reached `0.64`.

## Claim 2: Finer Layer/Head-Aware Choices Improve Efficiency

The strongest current evidence is from the layerwise granularity sweep. It fixes the selected high-bit layers and payload, and changes only granularity:

| Config | KV payload ratio vs FP16 | Accuracy |
|---|---:|---:|
| FP16 baseline | 1.0000 | 0.56 |
| Layerwise Kpc/Vpt | 0.1389 | 0.64 |
| Layerwise Kpc/Vpc | 0.1389 | 0.60 |
| Layerwise Kpt/Vpc | 0.1389 | 0.08 |
| Layerwise Kpt/Vpt | 0.1389 | 0.08 |

Conclusion: with the same layer selection, same bits, same residual window, and same payload ratio, `K per-channel` is crucial. `Kpc/Vpt` is the best setting in this run, improving over FP16 baseline on the 25-sample subset while using only `13.89%` of FP16 KV payload.

Compared with global KIVI `K4/V4`, selective layerwise allocation is more efficient in this run:

| Config | KV payload ratio vs FP16 | Accuracy |
|---|---:|---:|
| Global KIVI K4/V4 Kpc/Vpt | 0.2500 | 0.56 |
| Selective layerwise K2/V2 with layers 0-3 at K4/V4, Kpc/Vpt | 0.1389 | 0.64 |

This supports the claim that layer-aware bit allocation can improve the accuracy/memory tradeoff: fewer high-bit positions are used, but accuracy is not worse.

Headwise results currently use the next-token quality proxy rather than 25-sample lm_eval accuracy. They still support the same direction: some headwise settings preserve low NLL at about `17%` estimated KV memory ratio, while bad granularity choices fail.

| Headwise config | Estimated memory ratio vs FP16 | Avg NLL |
|---|---:|---:|
| Headwise K4/V2 Kpc/Vpt | 0.1714 | 9.65e-06 |
| Headwise K2/V4 Kpc/Vpt | 0.1714 | 3.28e-05 |
| Headwise K4/V2 Kpc/Vpc | 0.1677 | 6.19e-05 |
| Headwise K4/V2 Kpt/Vpc | 0.1714 | 7.46 |
| Headwise K4/V2 Kpt/Vpt | 0.1750 | 7.73 |

The headwise evidence should be stated as a quality/memory result, not as final accuracy evidence, until the same 25-sample lm_eval is run for headwise configs.

## Main Takeaways

1. KIVI-style residual-window KV quantization is reproduced: it keeps accuracy comparable to baseline while reducing KV payload to `12.5%-25%` of FP16.
2. The `K per-channel / V per-token` granularity is consistently the strongest choice in the layerwise comparison.
3. Selective layerwise high-bit allocation gives a better accuracy/payload tradeoff than globally assigning high bits everywhere.
4. Headwise runs show that fine-grained selection can preserve next-token quality at about `17%` KV memory, but the headwise accuracy claim still needs a matching 25-sample lm_eval run.

## Source Files

- KIVI Qwen3-8B: `outputs/kivi_eval/qwen3_8b/lm_eval/lm_eval_metrics.csv`
- KIVI Llama-3.1-8B: `outputs/kivi_eval/llama3_1_8b/lm_eval/lm_eval_metrics.csv`
- Layerwise granularity accuracy: `outputs/granularity_compare_acc_25/qwen3_8b_layerwise/qwen3_8b/lm_eval/lm_eval_metrics.csv`
- Headwise quality: `outputs/fine_grained/qwen3_8b/headwise_*/qwen3_8b/quality/quality_results.csv`
- Headwise memory: `outputs/fine_grained/qwen3_8b/headwise_*/qwen3_8b/memory/memory_table.csv`
