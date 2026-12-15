# CNN vs ViT - 295 test images, 6 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| mobilenetv2_100 | 0.983 (0.966-0.997) | 0.983 | 2.2M | 9 MB | 18 | 27.9 |
| vit_small_patch16_224 | 0.993 (0.983-1.000) | 0.993 | 21.7M | 87 MB | 70 | 62.4 |

## Per-class F1

| class | mobilenetv2_100 | vit_small_patch16_224 |
|---|---|---|
| A-Clear Sky | 1.00 | 1.00 |
| B-Patterned Clouds | 1.00 | 1.00 |
| C-Thin White Clouds | 0.97 | 0.99 |
| D-Thick White Clouds | 0.97 | 0.98 |
| E-Thick Dark Clouds | 0.98 | 1.00 |
| F-Veil Clouds | 0.98 | 0.99 |

## Is the gap real?

mobilenetv2_100 alone right on 1 images, vit_small_patch16_224 alone right on 4 (McNemar exact p = 0.375). The difference is **not** statistically distinguishable from chance at this test size - report it as 'comparable', not 'X wins'.
