# CNN vs ViT - 295 test images, 6 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| resnet18 | 0.949 (0.922-0.973) | 0.949 | 11.2M | 45 MB | 22 | 9.5 |
| vit_tiny_patch16_224 | 0.851 (0.807-0.892) | 0.852 | 5.5M | 22 MB | 14 | 7.0 |

## Per-class F1

| class | resnet18 | vit_tiny_patch16_224 |
|---|---|---|
| A-Clear Sky | 0.99 | 0.92 |
| B-Patterned Clouds | 0.99 | 0.84 |
| C-Thin White Clouds | 0.90 | 0.79 |
| D-Thick White Clouds | 0.86 | 0.67 |
| E-Thick Dark Clouds | 1.00 | 0.98 |
| F-Veil Clouds | 0.96 | 0.91 |

## Is the gap real?

resnet18 alone right on 31 images, vit_tiny_patch16_224 alone right on 2 (McNemar exact p = 0.000). The difference is unlikely to be chance at this test size.
