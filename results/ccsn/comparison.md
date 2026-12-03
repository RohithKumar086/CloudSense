# CNN vs ViT - 379 test images, 11 classes

| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |
|---|---|---|---|---|---|---|
| resnet18 | 0.380 (0.330-0.427) | 0.359 | 11.2M | 45 MB | 11 | 20.7 |
| vit_tiny_patch16_224 | 0.372 (0.325-0.422) | 0.329 | 5.5M | 22 MB | 11 | 14.6 |

## Per-class F1

| class | resnet18 | vit_tiny_patch16_224 |
|---|---|---|
| Ac | 0.12 | 0.04 |
| As | 0.39 | 0.33 |
| Cb | 0.49 | 0.60 |
| Cc | 0.34 | 0.31 |
| Ci | 0.25 | 0.15 |
| Cs | 0.30 | 0.16 |
| Ct | 0.71 | 0.60 |
| Cu | 0.35 | 0.46 |
| Ns | 0.37 | 0.37 |
| Sc | 0.49 | 0.49 |
| St | 0.13 | 0.11 |

## Is the gap real?

resnet18 alone right on 50 images, vit_tiny_patch16_224 alone right on 47 (McNemar exact p = 0.839). The difference is **not** statistically distinguishable from chance at this test size - report it as 'comparable', not 'X wins'.
