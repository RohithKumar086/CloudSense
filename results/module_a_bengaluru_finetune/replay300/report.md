# Fine-tuning on own photos (315 photos, 33 days, 5-fold by day)

| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (trained on Cloud-ImVN only) | 0.432 | 0.285 | 0.983 |
| after fine-tuning (cross-validated) | 0.590 | 0.427 | 0.967 (mean of folds) |
| final model (all own photos) | - | - | 0.949 |

## Per class

| class | photos | F1 before | F1 after |
|---|---|---|---|
| A-Clear Sky | 68.0 | 0.20 | 0.79 |
| B-Patterned Clouds | 8.0 | 0.00 | 0.00 |
| C-Thin White Clouds | 19.0 | 0.33 | 0.37 |
| D-Thick White Clouds | 25.0 | 0.14 | 0.15 |
| E-Thick Dark Clouds | 97.0 | 0.59 | 0.69 |
| F-Veil Clouds | 98.0 | 0.45 | 0.56 |

Final model NOT registered (lost accuracy on Cloud-ImVN): runs/mobilenetv2_bengaluru/best.pt
