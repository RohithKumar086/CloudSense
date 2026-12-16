# Bengaluru sky photos (own held-out set)

332 phone photos of the sky over Bengaluru, taken on 33 days between Sep 2024 and Dec 2026, mostly at 5-7 pm.

- `images/photo_001.jpg` ... `photo_335.jpg` - cropped to the sky with `python -m cloudsense.preprocess`
  (buildings, trees and rooftops removed; max 1024 px). All location and camera metadata was stripped.
  3 photos are missing from the numbering: 2 unreadable files and 1 night photo were skipped.
- `labels.csv` - one row per photo: `name`, `taken` (date and time from the original file name), `label`
  (one of the 6 Cloud-ImVN classes, checked by hand, or `exclude` for 12 photos that are too mixed to call),
  plus the model's first-pass prediction.
- `crops.csv` - the crop box of each photo in the original image, and why any photo was skipped.

Labelled: 320 photos - clear sky 75, patterned 13, thin white 17, thick white 31, thick dark 105, veil 79.

Used in the README section "Own Bengaluru photos": fine-tuning, cross-validated by day
(`python -m cloudsense.finetune --own data/bengaluru`).
