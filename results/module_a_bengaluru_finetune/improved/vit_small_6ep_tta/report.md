# Fine-tuning on own photos (320 photos, 33 days, 5-fold by day)

| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (trained on Cloud-ImVN only) | 0.497 | 0.301 | 0.993 |
| after fine-tuning (cross-validated) | 0.672 | 0.491 | 0.988 (mean of folds) |


## Per class

| class | photos | F1 before | F1 after |
|---|---|---|---|
| A-Clear Sky | 75.0 | 0.30 | 0.86 |
| B-Patterned Clouds | 13.0 | 0.00 | 0.17 |
| C-Thin White Clouds | 17.0 | 0.19 | 0.18 |
| D-Thick White Clouds | 31.0 | 0.11 | 0.27 |
| E-Thick Dark Clouds | 105.0 | 0.70 | 0.75 |
| F-Veil Clouds | 79.0 | 0.52 | 0.72 |
