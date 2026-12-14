# CNN vs ViT - 295 test images, 6 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| mobilenetv2_100 | 0.919 (0.885-0.949) | 0.918 | 2.2M | 9 MB | 8 | 11.6 |
| vit_small_patch16_224 | 0.854 (0.814-0.895) | 0.855 | 21.6M | 87 MB | 27 | 19.4 |

## Per-class F1

| class | mobilenetv2_100 | vit_small_patch16_224 |
|---|---|---|
| A-Clear Sky | 0.98 | 0.94 |
| B-Patterned Clouds | 0.90 | 0.73 |
| C-Thin White Clouds | 0.82 | 0.82 |
| D-Thick White Clouds | 0.84 | 0.74 |
| E-Thick Dark Clouds | 1.00 | 0.98 |
| F-Veil Clouds | 0.97 | 0.92 |

## Is the gap real?

mobilenetv2_100 alone right on 29 images, vit_small_patch16_224 alone right on 10 (McNemar exact p = 0.003). The difference is unlikely to be chance at this test size.
