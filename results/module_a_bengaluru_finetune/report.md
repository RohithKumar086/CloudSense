# Fine-tuning on own photos (320 photos, 33 days, 5-fold by day)

| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (trained on Cloud-ImVN only) | 0.466 | 0.312 | 0.983 |
| after fine-tuning (cross-validated) | 0.631 | 0.442 | 0.981 (mean of folds) |
| final model (all own photos) | - | - | 0.976 |

## Per class

| class | photos | F1 before | F1 after |
|---|---|---|---|
| A-Clear Sky | 75.0 | 0.18 | 0.82 |
| B-Patterned Clouds | 13.0 | 0.00 | 0.11 |
| C-Thin White Clouds | 17.0 | 0.38 | 0.19 |
| D-Thick White Clouds | 31.0 | 0.16 | 0.18 |
| E-Thick Dark Clouds | 105.0 | 0.66 | 0.72 |
| F-Veil Clouds | 79.0 | 0.49 | 0.63 |

Final model registered as the app classifier: runs/mobilenetv2_bengaluru/best.pt
