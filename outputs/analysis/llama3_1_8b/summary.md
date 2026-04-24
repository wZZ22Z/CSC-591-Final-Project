# KV Outlier Analysis Summary (llama3_1_8b)

## Observed Patterns
- K generally shows stronger channel-wise outlier behavior than V when comparing layer-wise outlier metrics.
- 3D plots visualize absolute K/V magnitudes with x=token, y=channel, z=|value|.

## Metric Support (fraction of layers where K > V)
- max_median_ratio: 0.800
- top1pct_mean_over_mean: 0.800
- heavy_tail_proxy_p99_p50: 0.800
- max_over_mean: 0.800

## Layers with Strongest K-V Gap
- Based on `max_median_ratio`, top layers: [16, 24, 8, 31, 0]

## Conclusion
- The current run supports: K is better suited for per-channel quantization, while V is better suited for per-token quantization.
