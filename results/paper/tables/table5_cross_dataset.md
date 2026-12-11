### mAP50

| Dataset | n | S scratch (64-ch) | M matched-width pretrained (64-ch) | W stock COCO-pretrained (80-ch cls branch) | EMA on scratch (64-ch) | E−S | E−W |
|---|---:|---:|---:|---:|---:|---:|---:|
| NEU-DET | 5 | 0.785±0.009 | 0.782±0.007 | 0.767±0.005 | 0.791±0.008 | +0.56 pp (0.336) | +2.33 pp (0.010) |
| GC10-DET | 3 | 0.662±0.010 | 0.684±0.007 | 0.694±0.012 | 0.676±0.017 | +1.41 pp (0.300) | -1.76 pp (0.159) |

### mAP50-95

| Dataset | n | S scratch (64-ch) | M matched-width pretrained (64-ch) | W stock COCO-pretrained (80-ch cls branch) | EMA on scratch (64-ch) | E−S | E−W |
|---|---:|---:|---:|---:|---:|---:|---:|
| NEU-DET | 5 | 0.460±0.006 | 0.453±0.002 | 0.450±0.003 | 0.465±0.005 | +0.45 pp (0.193) | +1.50 pp (0.008) |
| GC10-DET | 3 | 0.349±0.001 | 0.339±0.003 | 0.358±0.005 | 0.344±0.003 | -0.46 pp (0.115) | -1.42 pp (0.019) |

*All models share the same protocol (300 epochs, AdamW, 640 px, batch 64) and the same seeds per dataset (5 for NEU-DET, 3 for GC10-DET). E−S is the gain against the scratch baseline, E−W the gain that the conventional protocol (stock COCO-pretrained baseline) would report; parentheses give the paired t-test p-value. The sign of E−W flips between datasets because the stock baseline is 1.8 pp worse than scratch on NEU-DET but 3.2 pp better on GC10-DET.*
