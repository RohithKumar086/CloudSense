# Fine-tuning on own photos (315 photos, 33 days, 5-fold by day)

| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (trained on Cloud-ImVN only) | 0.432 | 0.285 | 0.983 |
| after fine-tuning (cross-validated) | 0.660 | 0.484 | 0.982 (mean of folds) |
| final model (all own photos) | - | - | 0.986 |

## Per class

| class | photos | F1 before | F1 after |
|---|---|---|---|
| A-Clear Sky | 68.0 | 0.20 | 0.83 |
| B-Patterned Clouds | 8.0 | 0.00 | 0.17 |
| C-Thin White Clouds | 19.0 | 0.33 | 0.33 |
| D-Thick White Clouds | 25.0 | 0.14 | 0.18 |
| E-Thick Dark Clouds | 97.0 | 0.59 | 0.75 |
| F-Veil Clouds | 98.0 | 0.45 | 0.64 |

Final model registered as the app classifier: runs/mobilenetv2_bengaluru/best.pt
