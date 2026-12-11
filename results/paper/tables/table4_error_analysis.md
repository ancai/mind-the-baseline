### Error decomposition (conf = 0.25, match IoU = 0.5; 360 validation images; seed-42 weights)

| Model | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (scratch init) | 627 | 207 | 111 | 187 | 0 | 39 | 337 |
| EMA (P3-P5) | 633 | 201 | 117 | 193 | 0 | 49 | 359 |
| CBAM (P3-P5) | 616 | 218 | 83 | 178 | 0 | 38 | 299 |

### Per class (conf = 0.25)

| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_dup |
|---|---|---:|---:|---:|---:|---:|---:|
| crazing | Baseline (scratch init) | 170 | 73 | 97 | 12 | 71 | 5 |
| crazing | EMA (P3-P5) | 170 | 82 | 88 | 16 | 72 | 10 |
| crazing | CBAM (P3-P5) | 170 | 68 | 102 | 10 | 68 | 4 |
| inclusion | Baseline (scratch init) | 182 | 144 | 38 | 51 | 33 | 9 |
| inclusion | EMA (P3-P5) | 182 | 138 | 44 | 45 | 29 | 9 |
| inclusion | CBAM (P3-P5) | 182 | 139 | 43 | 34 | 31 | 10 |
| patches | Baseline (scratch init) | 196 | 179 | 17 | 18 | 23 | 6 |
| patches | EMA (P3-P5) | 196 | 185 | 11 | 23 | 19 | 9 |
| patches | CBAM (P3-P5) | 196 | 182 | 14 | 17 | 27 | 6 |
| pitted_surface | Baseline (scratch init) | 73 | 60 | 13 | 2 | 6 | 6 |
| pitted_surface | EMA (P3-P5) | 73 | 60 | 13 | 0 | 7 | 6 |
| pitted_surface | CBAM (P3-P5) | 73 | 62 | 11 | 0 | 7 | 8 |
| rolled-in_scale | Baseline (scratch init) | 127 | 91 | 36 | 12 | 47 | 6 |
| rolled-in_scale | EMA (P3-P5) | 127 | 89 | 38 | 19 | 59 | 11 |
| rolled-in_scale | CBAM (P3-P5) | 127 | 87 | 40 | 8 | 35 | 7 |
| scratches | Baseline (scratch init) | 86 | 80 | 6 | 16 | 7 | 7 |
| scratches | EMA (P3-P5) | 86 | 79 | 7 | 14 | 7 | 4 |
| scratches | CBAM (P3-P5) | 86 | 78 | 8 | 14 | 10 | 3 |

### High threshold check (conf = 0.5)

| Model | TP | FN | FP_bg | FP_loc | FP_total |
|---|---:|---:|---:|---:|---:|
| Baseline (scratch init) | 491 | 343 | 18 | 48 | 70 |
| EMA (P3-P5) | 518 | 316 | 34 | 74 | 111 |
| CBAM (P3-P5) | 479 | 355 | 20 | 53 | 83 |

### Confidence band decomposition (conf = 0.25 to 0.5; seed-42 weights)

| Model | ΔTP in (0.25, 0.5) | ΔFP in (0.25, 0.5) | Band precision | TP ≥ 0.5 | FP ≥ 0.5 | Max recall @0.25 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (scratch init) | 136 | 267 | 0.337 | 491 | 70 | 0.752 |
| EMA (P3-P5) | 115 | 248 | 0.317 | 518 | 111 | 0.759 |

*EMA reaches a slightly higher maximum recall at conf = 0.25 (0.759 vs. 0.752) and retains more true positives at conf ≥ 0.5 (518 vs. 491), but at the cost of more false positives; its medium-band precision is not higher (0.317 vs. 0.337). The net AP difference is small and comparable to run-to-run variability.*

*FP_bg: IoU < 0.1 with every GT; FP_loc: best same-class IoU in [0.1, 0.5); FP_cls: IoU ≥ 0.5 with a wrong class; FP_dup: duplicate detections; FN: unmatched ground truth.*

*Inference settings: FP32, imgsz = 640, NMS IoU = 0.7, max_det = 300; all models are evaluated with the same pipeline, so comparisons between models are consistent.*
