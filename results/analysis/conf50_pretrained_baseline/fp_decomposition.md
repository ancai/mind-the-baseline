### FP decomposition (conf=0.25, match IoU=0.5, 360 validation images)

| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crazing | baseline | 170 | 40 | 130 | 0 | 23 | 0 | 0 | 23 |
| crazing | ema | 170 | 27 | 143 | 2 | 16 | 0 | 0 | 18 |
| inclusion | baseline | 182 | 116 | 66 | 11 | 15 | 0 | 0 | 26 |
| inclusion | ema | 182 | 119 | 63 | 17 | 15 | 0 | 1 | 33 |
| patches | baseline | 196 | 166 | 30 | 6 | 11 | 0 | 2 | 19 |
| patches | ema | 196 | 173 | 23 | 4 | 15 | 0 | 0 | 19 |
| pitted_surface | baseline | 73 | 57 | 16 | 1 | 4 | 0 | 1 | 6 |
| pitted_surface | ema | 73 | 54 | 19 | 0 | 1 | 0 | 1 | 2 |
| rolled-in_scale | baseline | 127 | 72 | 55 | 1 | 20 | 0 | 0 | 21 |
| rolled-in_scale | ema | 127 | 71 | 56 | 4 | 24 | 0 | 0 | 28 |
| scratches | baseline | 86 | 74 | 12 | 5 | 6 | 0 | 1 | 12 |
| scratches | ema | 86 | 74 | 12 | 7 | 3 | 0 | 1 | 11 |
| all | baseline | 834 | 525 | 309 | 24 | 79 | 0 | 4 | 107 |
| all | ema | 834 | 518 | 316 | 34 | 74 | 0 | 3 | 111 |
