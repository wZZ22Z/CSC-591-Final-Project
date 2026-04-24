# KV Memory Estimation (llama3_1_8b)

## Formula
```
KV payload bits = B * T * L * H_kv * D * (bK + bV)
If granularity='per_channel': scale_count = B * L * H_kv * D
If granularity='per_token': scale_count = B * L * H_kv * T
K-scale bits = scale_count(K granularity) * bS
V-scale bits = scale_count(V granularity) * bS
Total bits = payload + K-scale + V-scale (quantized entries only, if scale overhead enabled)
```

## Model Dimensions
- num_layers: 32
- num_kv_heads: 8
- head_dim: 128
- batch_size: 1
- include_scale_overhead: True
- scale_bits: 16

CSV table: `outputs/quant_eval/llama3_1_8b/memory/memory_table.csv`
