| Method | Params (M) | GFLOPs | Latency (ms) | FPS |
|---|---:|---:|---:|---:|
| Baseline (scratch init) | 2.583 | 6.377 | 4.93±0.01 | 202.8 |
| Baseline (matched-width pretrained init) | 2.583 | 6.377 | 4.94±0.04 | 202.3 |
| EMA (P3-P5) | 2.597 | 6.581 | 6.82±0.04 | 146.7 |
| CBAM (P3-P5) | 2.594 | 6.380 | 5.86±0.04 | 170.6 |
| CAA (P3-P5) | 2.767 | 6.807 | 5.65±0.01 | 176.9 |
| EMA-Light (P3-P4) | 2.587 | 6.513 | 6.20±0.03 | 161.3 |
| Baseline + WIoU | 2.583 | 6.377 | 4.93±0.02 | 202.9 |
| Baseline (stock COCO-pretrained, 80-ch cls branch) | 2.598 | 6.443 | 4.99±0.02 | 200.5 |

*Latency: batch = 1 forward only, all models benchmarked interleaved on the same GPU state, median of 3×200 runs, mean±std over seeds. WIoU does not change the network structure. The per-run `latency_ms` stored in the result JSONs comes from the evaluation timer and differs from these benchmark values; use the `bench_*.json` files.*
