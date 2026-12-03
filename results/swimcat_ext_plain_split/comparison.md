# CNN vs ViT - 310 test images, 6 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| resnet18 | 0.971 (0.952-0.987) | 0.970 | 11.2M | 45 MB | 16 | 9.2 |
| vit_tiny_patch16_224 | 0.871 (0.832-0.906) | 0.871 | 5.5M | 22 MB | 9 | 7.0 |

## Per-class F1

| class | resnet18 | vit_tiny_patch16_224 |
|---|---|---|
| A-Clear Sky | 1.00 | 0.93 |
| B-Patterned Clouds | 0.99 | 0.78 |
| C-Thin White Clouds | 0.91 | 0.86 |
| D-Thick White Clouds | 0.92 | 0.81 |
| E-Thick Dark Clouds | 1.00 | 0.97 |
| F-Veil Clouds | 1.00 | 0.88 |

## Is the gap real?

resnet18 alone right on 35 images, vit_tiny_patch16_224 alone right on 4 (McNemar exact p = 0.000). The difference is unlikely to be chance at this test size.
