### FP decomposition (conf=0.25, match IoU=0.5, 360 validation images)

| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crazing | baseline | 170 | 73 | 97 | 12 | 71 | 0 | 5 | 88 |
| crazing | ema | 170 | 82 | 88 | 16 | 72 | 0 | 10 | 98 |
| crazing | cbam | 170 | 68 | 102 | 10 | 68 | 0 | 4 | 82 |
| inclusion | baseline | 182 | 144 | 38 | 51 | 33 | 0 | 9 | 93 |
| inclusion | ema | 182 | 138 | 44 | 45 | 29 | 0 | 9 | 83 |
| inclusion | cbam | 182 | 139 | 43 | 34 | 31 | 0 | 10 | 75 |
| patches | baseline | 196 | 179 | 17 | 18 | 23 | 0 | 6 | 47 |
| patches | ema | 196 | 185 | 11 | 23 | 19 | 0 | 9 | 51 |
| patches | cbam | 196 | 182 | 14 | 17 | 27 | 0 | 6 | 50 |
| pitted_surface | baseline | 73 | 60 | 13 | 2 | 6 | 0 | 6 | 14 |
| pitted_surface | ema | 73 | 60 | 13 | 0 | 7 | 0 | 6 | 13 |
| pitted_surface | cbam | 73 | 62 | 11 | 0 | 7 | 0 | 8 | 15 |
| rolled-in_scale | baseline | 127 | 91 | 36 | 12 | 47 | 0 | 6 | 65 |
| rolled-in_scale | ema | 127 | 89 | 38 | 19 | 59 | 0 | 11 | 89 |
| rolled-in_scale | cbam | 127 | 87 | 40 | 8 | 35 | 0 | 7 | 50 |
| scratches | baseline | 86 | 80 | 6 | 16 | 7 | 0 | 7 | 30 |
| scratches | ema | 86 | 79 | 7 | 14 | 7 | 0 | 4 | 25 |
| scratches | cbam | 86 | 78 | 8 | 14 | 10 | 0 | 3 | 27 |
| all | baseline | 834 | 627 | 207 | 111 | 187 | 0 | 39 | 337 |
| all | ema | 834 | 633 | 201 | 117 | 193 | 0 | 49 | 359 |
| all | cbam | 834 | 616 | 218 | 83 | 178 | 0 | 38 | 299 |
