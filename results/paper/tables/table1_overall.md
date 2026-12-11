| Method | n | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Baseline (scratch init) | 5 | 0.760±0.027 | 0.727±0.016 | 0.785±0.009 | 0.460±0.006 |
| Baseline (matched-width pretrained init) | 5 | 0.764±0.014 (+0.003) | 0.731±0.013 (+0.004) | 0.782±0.007 (-0.003) | 0.453±0.002 (-0.008) |
| EMA (P3-P5) | 5 | 0.767±0.021 (+0.007) | 0.734±0.008 (+0.007) | 0.791±0.008 (+0.006) | 0.465±0.005 (+0.004) |
| CBAM (P3-P5) | 5 | 0.746±0.026 (-0.014) | 0.745±0.015 (+0.018) | 0.790±0.005 (+0.005) | 0.463±0.007 (+0.003) |
| CAA (P3-P5) | 3 | 0.741±0.032 (-0.020) | 0.734±0.003 (+0.007) | 0.785±0.006 (-0.000) | 0.458±0.008 (-0.002) |
| EMA-Light (P3-P4) | 3 | 0.757±0.022 (-0.003) | 0.733±0.010 (+0.006) | 0.788±0.005 (+0.003) | 0.465±0.006 (+0.004) |
| Baseline + WIoU | 3 | 0.747±0.021 (-0.013) | 0.737±0.022 (+0.010) | 0.786±0.003 (+0.001) | 0.463±0.002 (+0.003) |
| Baseline (stock COCO-pretrained, 80-ch cls branch) | 5 | 0.752±0.035 (-0.009) | 0.725±0.024 (-0.002) | 0.767±0.005 (-0.018) | 0.450±0.003 (-0.010) |

*Values in parentheses are differences from the scratch-initialized baseline. Baseline/EMA/CBAM use 5 seeds; the other rows use 3 seeds. The two pretrained rows are baseline controls, not reference methods: the matched-width variant transfers only backbone/neck weights into the same 64-channel graph.*
