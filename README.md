# CloudSense

Cloud type, sky coverage and cloud build-up from ground-level sky photos, with Grad-CAM explanations.
The code follows the Review 1 design (Slides 6, 8, 9 and 10) module for module.

| Module | What it does | Model (as on Slide 9) | Code |
|---|---|---|---|
| **A** cloud type | sky photo -> one of 6 cloud classes | MobileNetV2 (ImageNet weights) -> global avg pool 1280-d -> dropout 0.3 -> Linear(1280, 6), class-weighted loss | `train.py`, `models.py` |
| **B** sky coverage | pixel-wise cloud mask -> coverage % and oktas | U-Net, input 3x256x256, 4 down blocks (32 -> 256, then 512) + 4 up blocks with skips, sigmoid mask, BCE + Dice loss | `segmentation.py` |
| **C** build-up | 8 consecutive frames -> building / steady / clearing | each frame = A's 1280-d embedding + B's coverage/100 = 1281-d -> Linear(1281, 128) + ReLU -> 2-layer LSTM (hidden 128, dropout 0.2) -> Linear(128, 3) | `buildup.py` |
| **D** ViT comparison | same input, classes and splits as A | ViT-Small/16: 196 patch tokens + CLS, 12 layers, 6 heads, embedding 384 -> Linear(384, 6), class-weighted loss | `compare.py` |
| Explainability | where the model looked | Grad-CAM on the last conv layer (MobileNetV2 `conv_head`, 7x7x1280); last block's tokens for the ViT | `gradcam.py` |

Coverage = % of valid sky pixels whose U-Net probability is at or above 0.5. Until a U-Net is trained, the app falls
back to a colour threshold (NRBR + Otsu), which only works on photos that are almost all sky.

## Architecture (Slides 8 and 9)

```
Online inference:   photo / frames -> Preprocessor -> InferenceService -> Model layer (A, B, C, D)
                                                          |-> GradCamExplainer, HintLookup -> result
Offline training:   dataset store -> train A-D, evaluate, keep the best -> ModelRegistry (runs/registry.json) + config.yaml
```

| Class (Slide 9, Fig. 3) | Methods | File |
|---|---|---|
| `DemoApp` | `run(photo or frames)` | `app.py` (Streamlit) |
| `InferenceService` | `predict_image(photo)`, `predict_sequence(frames)`, `model_info()` | `cloudsense/inference.py` |
| `Preprocessor` | `to_tensor(photo, size)` | `cloudsense/inference.py` |
| `TypeClassifier` | `classify(x) -> probs`, `embed(x) -> 1280-d`, backend CNN or ViT | `cloudsense/inference.py` |
| `CoverageEstimator` | `segment(x) -> mask`, `coverage(mask) -> %` | `cloudsense/inference.py` |
| `BuildUpTracker` | `predict(frames) -> trend` (uses embed + coverage) | `cloudsense/inference.py` |
| `GradCamExplainer` | `explain(model, x, cls) -> heat map overlay` | `cloudsense/gradcam.py` |
| `HintLookup` | `hint(type, trend) -> text` | `cloudsense/inference.py` |
| `ModelRegistry` | `load(name) -> model` | `cloudsense/registry.py` |

All settings live in `config.yaml`; any command-line flag overrides it. Every training script records its best
checkpoint in `runs/registry.json`, and `InferenceService` loads models from there, so the app needs no paths.

## 1. Setup (Windows / PowerShell)

```powershell
git clone https://github.com/RohithKumar086/CloudSense.git
cd CloudSense
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python smoke_test.py
```

`smoke_test.py` builds tiny fake-sky datasets and runs every module end to end (offline, a few minutes on CPU).
`ALL STEPS PASSED` means your install works. Its accuracy numbers mean nothing for real clouds.

PyTorch on Windows installs CPU-only by default. For an NVIDIA GPU, install the CUDA build from pytorch.org first.

## 2. Datasets (Slide 10)

| Module | Dataset | Layout |
|---|---|---|
| A, D | **Cloud-ImVN 1.0** (`Cloud-ImVN_1_0.rar`, inner folder `Swimcat-extend`) - 2,100 images, 6 classes: clear sky, patterned, thin white, thick white, thick dark, veil | one folder per class |
| A, D (optional) | **CCSN** - 2,543 images, 11 classes | one folder per class |
| B | **SWIMSEG** - 1,013 sky images + binary cloud masks (download link in the CloudSegNet repo README) | `data/SWIMSEG/images/*.png` + `data/SWIMSEG/GTmaps/*_GT.png` |
| C | your own Bengaluru time-lapse (phone or webcam pointed at the sky) | `data/seqs/<day>/frame_00001.jpg ...` |

Clean the classification data first. It removes exact duplicates (which leak between train and test) and pictures
filed under two classes:

```powershell
python -m cloudsense.prepare --src raw/Swimcat-extend --out data/Cloud-ImVN
python -m cloudsense.prepare --src raw/CCSN_v2 --out data/CCSN              # optional
```

Cloud-ImVN 2,100 -> 2,064 images (36 duplicates). CCSN 2,543 -> 2,523 (14 duplicates, 3 conflicting pairs).
About half of Cloud-ImVN is near-copies of other images (same photo re-cropped or re-coloured), so the split is
group-aware by default (`data.group_split` in `config.yaml`): all copies of a photo stay on the same side.

## 3. Run it

```powershell
# Module B - U-Net (needs SWIMSEG in data/SWIMSEG)
python -m cloudsense.segmentation train

# Modules A + D - MobileNetV2 and ViT-Small on the same split, plus the comparison report
python -m cloudsense.compare                     # -> runs/mobilenetv2, runs/vit-small, runs/compare/
#   or one at a time:  python -m cloudsense.train   /   python -m cloudsense.train --model vit-small

# Module C - build-up LSTM (uses the registered MobileNetV2 + U-Net for its features)
python -m cloudsense.buildup frames --video sky.mp4 --every-sec 30 --out data/seqs/day1
python -m cloudsense.buildup train --data data/seqs

# Use it
python -m cloudsense.predict photo.jpg --out-dir outputs        # type, coverage, hint, Grad-CAM image
python -m cloudsense.predict photo.jpg --backend vit            # same with the ViT
python -m cloudsense.gradcam photo.jpg --ckpt runs/mobilenetv2/best.pt
python -m cloudsense.registry                                   # what is trained and registered
streamlit run app.py                                            # demo app
```

Always run modules as `python -m cloudsense.<name>` from the project folder.
Slow CPU? Add `--img-size 160 --batch-size 16` to `train` / `compare`, or lower `epochs` in `config.yaml`.

## 4. Results so far

Trained in a CPU-only cloud workspace that **could not download ImageNet weights**, so both models below were
trained **from scratch at 128 px for 15 epochs** (everything else as in `config.yaml`: dropout 0.3, class-weighted
loss, group-aware split). On your machine `pretrained: true` applies, which should raise both scores, the ViT's most.
Re-run `python -m cloudsense.compare` and use those numbers for the report. Files are in `results/cloud_imvn/`.

**Modules A vs D on Cloud-ImVN (6 classes, 2,064 images, 295 test images, group-aware split)**

| model | test acc (95% CI) | macro-F1 | params | CPU ms/img |
|---|---|---|---|---|
| MobileNetV2 (A) | **91.9%** (88.5-94.9) | 0.918 | 2.2M | 8 |
| ViT-Small/16 (D) | 85.4% (81.4-89.5) | 0.855 | 21.6M | 27 |

MobileNetV2 was right on 29 images the ViT missed, the ViT on 10 the CNN missed (McNemar p = 0.003), so the gap is
real at this test size. Without pretraining that is expected: ViTs need pretraining far more than CNNs. Hardest
classes for both: thin white and thick white clouds (`results/cloud_imvn/*_confusion_matrix.png`).

Grad-CAM on the trained MobileNetV2: `results/figures/gradcam_mobilenetv2.png`. The heat sits on the cloud bodies
for patterned, thin white and thick dark clouds.

**Module B (U-Net)** and **Module C (LSTM)**: implemented and tested end to end on synthetic data only. No real
numbers yet - they need SWIMSEG masks and a real time-lapse (section 5).

## 5. Things to be upfront about in your report

- **Module B has not been trained on real masks yet.** The U-Net code is tested only on synthetic skies (where its
  masks match the truth closely, which proves the code, not real accuracy). Train it on SWIMSEG and report test
  IoU, Dice and coverage error from `runs/unet/metrics.json`. Until then the app uses the colour-threshold fallback,
  which counts ground, trees and sea as cloud and reads black-and-white photos as 100%
  (`results/figures/coverage_real_photos.png`).
- **Module C has only seen synthetic time-lapses.** Its score must be compared with the two baselines it prints
  ("always steady" and "extend the recent trend"); if it doesn't beat them, say so. Its labels mean "will coverage
  rise?", not "will it rain?".
- The weather hints are rules of thumb, not a forecast.
- `cloudsense/synthetic.py` is for tests and demos only. Do not train the real models on it.

## Layout

```
config.yaml                 all settings
app.py                      DemoApp (Streamlit)
cloudsense/
  inference.py              InferenceService, Preprocessor, TypeClassifier, CoverageEstimator, BuildUpTracker, HintLookup
  registry.py               ModelRegistry (runs/registry.json)
  config.py                 reads config.yaml
  data.py                   loaders, stratified / group-aware splits
  models.py                 MobileNetV2 / ViT-Small via timm, checkpoints
  train.py                  Module A (and the ViT for D)
  compare.py                Module D report: same split, 95% CI, McNemar test
  segmentation.py           Module B U-Net
  coverage.py               coverage % / oktas, colour-threshold fallback, validation
  buildup.py                Module C LSTM
  gradcam.py                GradCamExplainer
  prepare.py                duplicate / label-conflict cleaning
  synthetic.py              fake skies for tests
smoke_test.py               end-to-end install check
results/                    reports and figures from the runs in section 4
```
