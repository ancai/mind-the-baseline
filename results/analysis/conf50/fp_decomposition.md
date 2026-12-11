### FP decomposition (conf=0.25, match IoU=0.5, 360 validation images)

| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crazing | baseline | 170 | 16 | 154 | 1 | 6 | 0 | 0 | 7 |
| crazing | ema | 170 | 27 | 143 | 2 | 16 | 0 | 0 | 18 |
| crazing | cbam | 170 | 17 | 153 | 1 | 11 | 0 | 0 | 12 |
| inclusion | baseline | 182 | 125 | 57 | 10 | 12 | 0 | 2 | 24 |
| inclusion | ema | 182 | 119 | 63 | 17 | 15 | 0 | 1 | 33 |
| inclusion | cbam | 182 | 112 | 70 | 8 | 13 | 0 | 3 | 24 |
| patches | baseline | 196 | 164 | 32 | 4 | 11 | 0 | 1 | 16 |
| patches | ema | 196 | 173 | 23 | 4 | 15 | 0 | 0 | 19 |
| patches | cbam | 196 | 163 | 33 | 3 | 9 | 0 | 1 | 13 |
| pitted_surface | baseline | 73 | 52 | 21 | 0 | 3 | 0 | 0 | 3 |
| pitted_surface | ema | 73 | 54 | 19 | 0 | 1 | 0 | 1 | 2 |
| pitted_surface | cbam | 73 | 58 | 15 | 0 | 3 | 0 | 5 | 8 |
| rolled-in_scale | baseline | 127 | 65 | 62 | 0 | 14 | 0 | 1 | 15 |
| rolled-in_scale | ema | 127 | 71 | 56 | 4 | 24 | 0 | 0 | 28 |
| rolled-in_scale | cbam | 127 | 62 | 65 | 2 | 12 | 0 | 0 | 14 |
| scratches | baseline | 86 | 69 | 17 | 3 | 2 | 0 | 0 | 5 |
| scratches | ema | 86 | 74 | 12 | 7 | 3 | 0 | 1 | 11 |
| scratches | cbam | 86 | 67 | 19 | 6 | 5 | 0 | 1 | 12 |
| all | baseline | 834 | 491 | 343 | 18 | 48 | 0 | 4 | 70 |
| all | ema | 834 | 518 | 316 | 34 | 74 | 0 | 3 | 111 |
| all | cbam | 834 | 479 | 355 | 20 | 53 | 0 | 10 | 83 |
