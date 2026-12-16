# CNN vs ViT - 330 test images, 11 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| mobilenetv2_100 | 0.485 (0.430-0.536) | 0.471 | 2.2M | 9 MB | 20 | 33.1 |
| vit_small_patch16_224 | 0.527 (0.476-0.582) | 0.507 | 21.7M | 87 MB | 59 | 71.6 |

## Per-class F1

| class | mobilenetv2_100 | vit_small_patch16_224 |
|---|---|---|
| Ac | 0.22 | 0.29 |
| As | 0.39 | 0.42 |
| Cb | 0.61 | 0.68 |
| Cc | 0.49 | 0.47 |
| Ci | 0.44 | 0.38 |
| Cs | 0.37 | 0.50 |
| Ct | 0.90 | 0.85 |
| Cu | 0.49 | 0.37 |
| Ns | 0.45 | 0.51 |
| Sc | 0.64 | 0.70 |
| St | 0.19 | 0.40 |

## Is the gap real?

mobilenetv2_100 alone right on 36 images, vit_small_patch16_224 alone right on 50 (McNemar exact p = 0.161). The difference is **not** statistically distinguishable from chance at this test size - report it as 'comparable', not 'X wins'.
