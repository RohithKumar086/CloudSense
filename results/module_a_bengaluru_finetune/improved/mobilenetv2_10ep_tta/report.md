# Fine-tuning on own photos (320 photos, 33 days, 5-fold by day)

| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (trained on Cloud-ImVN only) | 0.469 | 0.294 | 0.983 |
| after fine-tuning (cross-validated) | 0.647 | 0.474 | 0.982 (mean of folds) |


## Per class

| class | photos | F1 before | F1 after |
|---|---|---|---|
| A-Clear Sky | 75.0 | 0.14 | 0.85 |
| B-Patterned Clouds | 13.0 | 0.00 | 0.21 |
| C-Thin White Clouds | 17.0 | 0.35 | 0.23 |
| D-Thick White Clouds | 31.0 | 0.08 | 0.19 |
| E-Thick Dark Clouds | 105.0 | 0.69 | 0.73 |
| F-Veil Clouds | 79.0 | 0.50 | 0.65 |
