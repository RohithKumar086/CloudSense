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

## Quick start: the dashboard

**Windows:** double-click **`CloudSense.bat`**. The first time, it creates the Python environment and installs
everything (a few minutes); after that it opens straight away. **macOS / Linux:** `./run_dashboard.sh`.
Or, inside an activated environment: `streamlit run dashboard.py`.

The dashboard opens in your browser at http://localhost:8501:

| page | what it does |
|---|---|
| **Overview** | which models are trained and registered, which datasets are in place, headline results |
| **Predict** | one photo (type, coverage, oktas, Grad-CAM, hint), many photos at once (table + CSV download), or a time-lapse |
| **Train & evaluate** | every pipeline step as a button - install check, dataset cleaning, sky-cropping your own photos, Modules A+D, B, fine-tuning on the Bengaluru photos, C - with a live log; a step is greyed out until its data is in place |
| **Results** | the reports and figures in `results/` |
| **Bengaluru labels** | browse the photos by class and fix a label from a drop-down; saving keeps a backup of `labels.csv` |

Training jobs run in the background (logs in `logs/jobs/`), so you can keep using the other pages. The simple
single-photo demo is still `streamlit run app.py`.

## Deploy online (Streamlit Community Cloud, free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> repository `RohithKumar086/CloudSense`, branch `main`, main file `app.py`
   (the photo demo; the dashboard's training buttons need the datasets and are meant for your own machine).
3. Under **Advanced settings** pick Python 3.11 or 3.12, then **Deploy**. The first build takes 5-10 minutes; you get
   a public link like `https://<name>.streamlit.app`.

Notes: `requirements.txt` installs CPU-only PyTorch, which the free server needs. The app (both classifiers, U-Net,
CCSN names) uses about 1.3 GB of memory. If it ever says "over its resource limits", set `inference.backend: cnn` in
`config.yaml` (MobileNetV2 alone, 98.3% on Cloud-ImVN) and push. Free apps go to sleep when unused and wake up on
the next visit (about a minute).

## 1. Set up on your own machine (Windows / PowerShell)

You need Python 3.10 or newer and Git. Run everything from the project folder, in the VS Code terminal or PowerShell.

```powershell
git clone https://github.com/RohithKumar086/CloudSense.git
cd CloudSense
python -m venv .venv
.venv\Scripts\activate          # your prompt now starts with (.venv)
pip install -r requirements.txt  # big download (PyTorch), give it a few minutes
python smoke_test.py             # should end with: ALL STEPS PASSED
```

- If PowerShell refuses to run `activate`, first run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.
- Every new terminal needs `.venv\Scripts\activate` again before you run anything.
- `smoke_test.py` builds tiny fake-sky datasets and runs every module end to end in a few minutes. It only checks
  that your install works. Its accuracy numbers mean nothing for real clouds, and it writes only to `smoke_out/`.
- Pretrained (ImageNet) weights download automatically the first time you train. If your network blocks that, put the
  weights file in a `weights/` folder and it is used instead, e.g. MobileNetV2:
  `weights/mobilenetv2_100_ra-b33bc2c4.pth` from timm's GitHub release `v0.1-weights`.
- PyTorch installs CPU-only by default. For an NVIDIA GPU, install the CUDA build from pytorch.org first
  (training is then several times faster). Check with `python -c "import torch; print(torch.cuda.is_available())"`.

## 2. Datasets (Slide 10)

| Module | Dataset | Layout |
|---|---|---|
| A, D | **Cloud-ImVN 1.0** (`Cloud-ImVN_1_0.rar`, inner folder `Swimcat-extend`) - 2,100 images, 6 classes: clear sky, patterned, thin white, thick white, thick dark, veil | one folder per class |
| A, D (optional) | **CCSN** - 2,543 images, 11 classes | one folder per class |
| B | **SWIMSEG** - 1,013 daytime sky images (600x600) + binary cloud masks, from vintage.winklerbros.net/swimseg.html | `data/SWIMSEG/images/*.png`, `data/SWIMSEG/GTmaps/*_GT.png`, `data/SWIMSEG/metadata.csv` |
| C | your own Bengaluru time-lapse (phone or webcam pointed at the sky) | `data/seqs/<day>/frame_00001.jpg ...` |

The Winkler datasets (SWIMSEG, SWIMCAT, SWINSEG, SWINySEG, SHWIMSEG) come as password-protected zips; the authors
email the password when you request them. Only SWIMSEG is used: night images (SWINSEG, SWINySEG) are out of scope
(Slide 6), and SHWIMSEG is a different HDR camera set-up. Keep SWIMSEG's `metadata.csv`: its 1,013 images are crops
of the sky taken at only 33 moments on 17 days, so the U-Net split puts **whole days** on one side
(`segmentation.group_by: date`). A random split would test on near-copies of training images.

Clean the classification data first. It removes exact duplicates (which leak between train and test) and pictures
filed under two classes:

```powershell
python -m cloudsense.prepare --src raw/Swimcat-extend --out data/Cloud-ImVN
python -m cloudsense.prepare --src raw/CCSN_v2 --out data/CCSN              # optional
```

Cloud-ImVN 2,100 -> 2,064 images (36 duplicates). CCSN 2,543 -> 2,523 (14 duplicates, 3 conflicting pairs).
About half of Cloud-ImVN is near-copies of other images (same photo re-cropped or re-coloured), so the split is
group-aware by default (`data.group_split` in `config.yaml`): all copies of a photo stay on the same side.

## 3. Train the models

The repo already includes the two trained models from section 6 (`runs/mobilenetv2/best.pt` for Module A and
`runs/unet/best.pt` for Module B, registered in `runs/registry.json`), so the app works straight after setup.
Retrain only if you want to change something. Each command saves
its best model in `runs/` and records it in `runs/registry.json`. The prediction script and the app read that file,
so you never have to type a model path. The first run downloads ImageNet weights, so you need internet.

```powershell
# Modules A + D: MobileNetV2 and ViT-Small on the same split + comparison report   (about 20-60 min on CPU)
python -m cloudsense.compare
#   -> runs/mobilenetv2/best.pt, runs/vit-small/best.pt, runs/compare/comparison.md and .png

# Module B: U-Net for sky coverage (needs SWIMSEG in data/SWIMSEG/images + data/SWIMSEG/GTmaps)
python -m cloudsense.segmentation train
#   -> runs/unet/best.pt, metrics.json (IoU, Dice, coverage error), examples.png

# Module C: build-up LSTM (needs A trained first; uses B if it is trained)
python -m cloudsense.buildup frames --video sky.mp4 --every-sec 30 --out data/seqs/day1   # cut a time-lapse into frames
python -m cloudsense.buildup train --data data/seqs
#   -> runs/buildup/buildup.pt

# What is trained and registered?
python -m cloudsense.registry
```

- You only need Module A to start using the app. B and C are optional: without B, coverage uses the colour-threshold
  fallback; without C, the time-lapse tab says the model isn't trained yet.
- If you see `[warn] could not load pretrained weights`, the download failed and the model trained from scratch
  (weaker). Check your internet and run it again with `--retrain`.
- Slow? Add `--img-size 160 --batch-size 16`, or lower `epochs` in `config.yaml`.
- To train on CCSN instead: `python -m cloudsense.compare --data data/CCSN --runs runs_ccsn`.

## Download results as an A4 PDF report

Every analysed photo can be saved as a printable A4 PDF: in the app and in the dashboard's Predict page click
**Download PDF report (A4)**; on the dashboard's "Many photos" tab one PDF holds all of them. From the command line
add `--pdf report.pdf`. The report has:

- a summary table (when there are several photos)
- for each photo: the photo, the cloud-coverage map and the Grad-CAM heat map; the sky category and cloud type by name
  with their top-3 probabilities, coverage % and oktas, and the hint
- "How the model got this": every step with the settings actually used (resize and normalise, which models and
  whether mirror TTA was on, U-Net or colour threshold, the 0.5 cloud threshold, Grad-CAM layer)
- the models' measured accuracy and the limitations

It is built by `cloudsense/report.py` (reportlab); in Python: `make_report([(name, pil_image, result)], service)`
returns the PDF bytes.

## 4. Use the model from the command line

```powershell
python -m cloudsense.predict photo.jpg                  # cloud type, coverage %, oktas, hint (JSON)
python -m cloudsense.predict photo.jpg --out-dir outputs   # also saves photo_coverage.png + photo_gradcam.png
python -m cloudsense.predict photo.jpg --backend vit    # use the ViT (Module D) instead of MobileNetV2
python -m cloudsense.predict photo.jpg --info           # which models are loaded (model_info())
python -m cloudsense.predict a.jpg b.jpg c.jpg --pdf report.pdf   # A4 PDF report of all three photos
python -m cloudsense.gradcam photo.jpg --ckpt runs/mobilenetv2/best.pt --out-dir outputs
python -m cloudsense.buildup predict --frames data/seqs/day1   # building / steady / clearing
```

Always run modules as `python -m cloudsense.<name>` from the project folder, not `python cloudsense/<name>.py`.

### Test on your own photos (Bengaluru held-out set, Slide 6)

```powershell
python -m cloudsense.preprocess --src "C:\Users\<you>\Pictures\sky" --out data/bengaluru
```

Rotates each photo the way the phone shows it, removes location/camera data, drops exact duplicates and night
photos, and **crops away buildings, trees and ground** (the largest square of sky above them). Output:
`data/bengaluru/images/` (small JPGs, max 1024 px), `crops.csv` and `review_sheet.jpg` - green box = fine,
orange = check it. To fix a crop, edit its row in `crops.csv` (set `status` to `manual`) and run the command again.
Then `python -m cloudsense.predict data/bengaluru/images/photo_001.jpg`, or upload them in the app.

### Use it from your own Python code

Everything goes through one object, `InferenceService`. It reads `config.yaml`, loads the registered models once,
and returns plain Python values and PIL images:

```python
from cloudsense.inference import InferenceService

svc = InferenceService()                 # or InferenceService(backend="vit")
r = svc.predict_image("photo.jpg")
print(r["types"])                        # [("D-Thick White Clouds", 0.93), ...]  top 3 with probabilities
print(r["coverage_percent"], r["oktas"]) # e.g. 64.2  5
print(r["hint"])                         # plain-language weather hint
r["gradcam"].save("gradcam.png")         # PIL image: Grad-CAM heat map on the photo
r["overlay"].save("coverage.png")        # PIL image: cloud pixels in red

trend = svc.predict_sequence(["f1.jpg", "f2.jpg", ...])   # needs Module C; at least 8 frames, time order
print(trend["label"], trend["probs"])    # "building" {"clearing": 0.1, "steady": 0.2, "building": 0.7}
print(svc.model_info())                  # which models are loaded
```

## 5. The Streamlit app

### Run it

```powershell
.venv\Scripts\activate
streamlit run app.py
```

It opens in your browser at http://localhost:8501. Stop it with Ctrl+C in the terminal. Train at least Module A
first (section 3), otherwise the app can only show coverage.

- **Sidebar:** pick the cloud-type model - "Both (best)" is the ensemble of MobileNetV2 and ViT-Small, or use one of
  them alone (MobileNetV2 is about 4x faster) - tick "Fisheye" for round all-sky camera images,
  and see which modules are ready (a green tick means trained and registered).
- **Single photo tab:** upload a sky photo to get the photo, the coverage mask, the Grad-CAM heat map, coverage %,
  oktas, the top 3 cloud types with probabilities, and a hint.
- **Time-lapse tab:** upload 8 or more frames (file names must sort in time order, like `frame_001.jpg`) and press
  "Check build-up" to get building / steady / clearing, with the coverage curve.

### How the app is wired to the models

```
streamlit (app.py) -> DemoApp.run(photo or frames) -> InferenceService -> models listed in runs/registry.json
```

1. `get_app()` builds one `InferenceService` and wraps it in a `DemoApp`. It is decorated with
   `@st.cache_resource`, so the models load **once** and stay in memory. Streamlit re-runs the whole script on every
   click, and without the cache it would reload the models each time.
2. `DemoApp.run(x)` sends a single photo to `predict_image()` and a list of frames to `predict_sequence()`.
3. The app only displays what comes back: `r["overlay"]`, `r["gradcam"]`, `r["types"]`, `r["hint"]` and so on.

So the app has no model code in it. Retrain a model and it is registered automatically. Restart the app (or press C in the app to clear its cache) and it picks up the new one.

### Using a specific model or a different config

- **A different checkpoint:** type its path in the sidebar boxes (for example `runs_ccsn/mobilenetv2/best.pt`).
  Empty boxes mean "use the registered model".
- **A different config file:** change "Config file" in the sidebar, or copy `config.yaml` and edit it.
- **Run on another port, or let other devices on your Wi-Fi open it:**
  `streamlit run app.py --server.port 8600 --server.address 0.0.0.0`, then open `http://<your-laptop-IP>:8600`.

### Adding something to the app

The pattern is always: get the result from `InferenceService`, then show it with a Streamlit widget. For example,
to show the ViT's answer next to MobileNetV2's for the same photo:

```python
@st.cache_resource
def get_vit():
    return InferenceService(backend="vit")

vit_result = get_vit().predict_image(img)
st.write("ViT says:", vit_result["types"][0])
```

Keep anything that loads a model inside a `@st.cache_resource` function, for the reason in step 1 above.

### Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognised | The virtual environment isn't active: run `.venv\Scripts\activate` |
| `ModuleNotFoundError: cloudsense` | Run `streamlit run app.py` from the project folder (the one with `app.py`) |
| "No trained classifier found" | Train Module A (`python -m cloudsense.compare`) and check `python -m cloudsense.registry` |
| Coverage says "colour threshold" | No U-Net trained yet - train Module B, then restart the app |
| A newly trained model doesn't show | Restart the app, or clear the cache from the app menu |
| Time-lapse error "need at least 8 frames" | Upload 8 or more frames; the LSTM looks at the last 8 |

## 6. Results

Trained in a CPU-only cloud workspace (2 cores, no GPU). Files are in `results/`.

### Module A - MobileNetV2 on Cloud-ImVN (as on the slides)

3x224x224, ImageNet weights, dropout 0.3, class-weighted loss, 15 epochs, group-aware split
(1,474 train / 295 val / 295 test). `results/module_a_mobilenetv2_224/`

| test accuracy | macro-F1 | errors | train time (CPU) |
|---|---|---|---|
| **98.3%** | **0.983** | 5 of 295 | 28 min |

Per-class F1: clear sky 1.00, patterned 1.00, thin white 0.97, thick white 0.97, thick dark 0.98, veil 0.98.
The 5 mistakes: 3 thick white read as thin white, 2 veil read as thick dark.
Grad-CAM on unseen test photos (`results/figures/gradcam_mobilenetv2.png`) puts the heat on the cloud bodies.

### Module B - U-Net on SWIMSEG

3x256x256, 4 down + 4 up blocks (7.8M parameters), BCE + Dice, **10 epochs** (CPU time limit; `config.yaml` says
40, use that on a GPU). Split by day: 673 train / 181 val / **159 test images from 6 days never seen in training**.
`results/module_b_unet_swimseg/`

| method (same 159 test images) | IoU | Dice | pixel acc | coverage error | within ±2 oktas |
|---|---|---|---|---|---|
| **U-Net** | **0.843** | **0.915** | 0.890 | 9.7 pp | **93.1%** |
| colour threshold (NRBR + Otsu) | 0.842 | 0.914 | 0.886 | 10.7 pp | 87.4% |

For reference, SegCloud (paper [8] on Slide 4) reports 90.9% within ±2 oktas on its own data.

What to take from it:
- On SWIMSEG, the U-Net is only slightly better than the colour threshold per pixel, but clearly better on the
  number that matters for oktas (93% vs 87% within ±2 oktas). SWIMSEG is all sky, which is the easy case for colour.
- It is a little conservative on faint, wispy cloud (it reads 4 percentage points high on average overall, but misses
  thin edges in some images: `results/module_b_unet_swimseg/examples.png`).
- **Both methods count ground as cloud** on ordinary photos with a horizon
  (`results/figures/unet_vs_colour_on_ordinary_photos.png`). SWIMSEG contains no ground, so the U-Net never learnt
  it. Use sky-only photos (camera pointed up, or crop to the sky).

### Module D - CNN vs ViT (as on the slides)

Both with ImageNet weights, 3x224x224, dropout 0.3, class-weighted loss, 15 epochs, **identical** Cloud-ImVN split.
`results/module_d_cnn_vs_vit_pretrained_224/`

| model | Cloud-ImVN test acc (95% CI) | macro-F1 | own Bengaluru photos acc (95% CI) | params | file | CPU ms/img | train (CPU) |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 98.3% (96.6-99.7) | 0.983 | 46.6% (41.2-52.2) | 2.2M | 9 MB | 18 | 28 min |
| ViT-Small/16 | **99.3%** (98.3-100) | **0.993** | 49.7% (44.4-55.0) | 21.7M | 87 MB | 70 | 62 min |

(Own photos = the 320 labelled Bengaluru photos, labels checked by hand; neither model fine-tuned on them.)

What to take from it:
- **On Cloud-ImVN they are comparable.** The ViT was right on 4 images the CNN missed and the CNN on 1 the ViT
  missed (McNemar p = 0.375) - not distinguishable from chance with 295 test images.
- **On real Bengaluru photos they are also comparable:** 49.7% vs 46.6%. The ViT was right on 41 photos the CNN
  missed and the CNN on 31 the ViT missed (McNemar p = 0.289). (With the first-pass labels the ViT looked clearly
  better, 54% vs 43%; checking the labels by hand removed most of that gap.)
- **The price:** 10x the parameters, 10x the file size and about 4x slower per image on CPU.
- Pretraining matters far more for the ViT: from scratch at 128 px it reached only 85.4% (vs 91.9% for MobileNetV2,
  `results/module_d_cnn_vs_vit_scratch_128px/`); pretrained it is the best model.
- In practice the two work best **together**: the app's default is an ensemble of both, fine-tuned on the Bengaluru
  photos (see the next section).

### Own Bengaluru photos (held-out set, Slide 6) and fine-tuning

335 phone photos from 33 days (Sep 2024 - Dec 2026), mostly taken at 5-7 pm. `cloudsense.preprocess` cropped away
buildings, trees and rooftops (332 kept; 2 unreadable files and 1 night photo skipped). Each crop was labelled with the
6 Cloud-ImVN classes and the labels were then **checked and corrected by hand** (38 changed); 12 truly mixed crops are
excluded, leaving **320** (`results/module_a_bengaluru_finetune/labels.csv`).

Fine-tuning used 5-fold cross-validation **by day**: each day's photos are tested by a model fine-tuned on the other
days, so no test photo shares a day with a training photo. Each fine-tune starts from the Cloud-ImVN MobileNetV2 and
replays all 1,474 Cloud-ImVN training images so the model keeps what it learnt there (6 epochs, lr 1e-4,
class-weighted loss).

| | own photos acc | macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| before (Cloud-ImVN only) | 46.6% | 0.312 | 98.3% |
| **after fine-tuning** (cross-validated) | **63.1%** | **0.442** | **98.1%** (mean of folds) |
| final model on all 320 own photos | - | - | 97.6% |

Per fold (each = 5-8 unseen days): 69.6%, 45.9%, 63.9%, 75.0%, 58.2%.

**Pushing it further** (same 5 folds by day, so the numbers are directly comparable; `results/module_a_bengaluru_finetune/improved/`):

| model (cross-validated by day) | own photos acc | macro-F1 | Cloud-ImVN test acc |
|---|---|---|---|
| MobileNetV2, 6 epochs (above) | 63.1% | 0.442 | 98.1% |
| MobileNetV2, 10 epochs + mirror-image averaging (TTA) | 64.7% | 0.474 | 98.2% |
| ViT-Small/16, 6 epochs + TTA | 67.2% | 0.491 | 98.8% |
| **ensemble: MobileNetV2 + ViT-Small, probabilities averaged (equal weights)** | **69.4%** | **0.509** | - |

Ensemble per fold: 75.9%, 59.0%, 65.6%, 70.3%, 74.5%. Per-class F1: clear sky 0.88, veil 0.76, thick dark 0.75,
thin white 0.28, thick white 0.22, patterned 0.17. The weights are equal on purpose: choosing them by looking at these
results would tune on the test photos.

```powershell
python -m cloudsense.finetune --own data/bengaluru --base runs/mobilenetv2/best.pt --epochs 10 --tta --no-final --out runs/ft_mnv2_e10
python -m cloudsense.finetune --own data/bengaluru --base runs/vit-small/best.pt --epochs 6 --tta --no-final --out runs/ft_vit_e6
python -m cloudsense.ensemble --runs runs/ft_mnv2_e10 runs/ft_vit_e6
```

Where the remaining errors are: the three rare classes (patterned 13 photos, thin white 17, thick white 31) are still
mostly wrong, and thick white / thick dark / veil blur into each other in evening light. More photos of the rare
classes are the main thing that would raise the score further.

| class | photos | F1 before | F1 after |
|---|---|---|---|
| clear sky | 75 | 0.18 | **0.82** |
| patterned | 13 | 0.00 | 0.11 |
| thin white | 17 | 0.38 | 0.19 |
| thick white | 31 | 0.16 | 0.18 |
| thick dark | 105 | 0.66 | 0.72 |
| veil | 79 | 0.49 | 0.63 |

What to take from it:
- **Big domain gap:** 98.3% on Cloud-ImVN but 43% on real Bengaluru phone photos. Cloud-ImVN's "clear sky" is always
  blue, so an evening clear sky (grey, orange) was read as veil or thick dark. Fine-tuning fixed most of that.
- **Replay matters:** with the first-pass labels, replaying only 300 Cloud-ImVN images during fine-tuning cost 1.6
  points on Cloud-ImVN (98.3% -> 96.7%); replaying all of them cost nothing (`first_pass_labels/`).
- **The app uses the ensemble** (`inference.backend: ensemble` in `config.yaml`): both models were retrained on all
  320 photos (MobileNetV2 10 epochs, ViT-Small 6 epochs, full replay) and their probabilities, each averaged over the
  photo and its mirror image, are averaged. On the Cloud-ImVN test split the final models score MobileNetV2 98.3% and
  ViT-Small 98.0%, and **the ensemble of the two 98.3%** - the same as the original model. Both files are in the repo: `runs/mobilenetv2_bengaluru/best.pt` (9 MB) and
  `runs/vit_bengaluru/best.pt` (87 MB). The original Cloud-ImVN-only MobileNetV2 is still at `runs/mobilenetv2/best.pt`.
- Patterned (13 photos), thin white (17) and thick white (31) are too rare in the photos to learn well; thin white
  even got worse. More examples of these are the main thing that would help. Accuracy varies a lot by day.
- The cropped photos and their labels are in `data/bengaluru/` (see its README); per-photo results are in
  `results/module_a_bengaluru_finetune/per_photo.csv` (runs with the first-pass labels are in `first_pass_labels/`).

To redo it after correcting labels: edit `data/bengaluru/labels.csv` (column `label`; use `exclude` to drop a photo)
and run `python -m cloudsense.finetune --own data/bengaluru --replay 5000`.

### CCSN - 11 cloud types (a harder second benchmark)

The Kaggle version of CCSN: 2,323 labelled training photos (2,309 after `prepare`: 8 duplicates and 3 pairs filed
under two classes removed) and 220 unlabelled test photos. Same recipe as Modules A and D: ImageNet weights,
224x224, dropout 0.3, class-weighted loss, 15 epochs, group-aware split of the training photos
(1,649 train / 330 val / 330 test). `results/ccsn_11_classes/`

| model | held-out test acc (95% CI) | macro-F1 | Kaggle test, 220 photos | without the 6 leaked |
|---|---|---|---|---|
| MobileNetV2 | 48.5% (43.0-53.6) | 0.471 | 49.5% | 48.1% |
| ViT-Small/16 | 52.7% (47.6-58.2) | 0.507 | 50.5% | 49.5% |
| **ensemble (both, TTA)** | - | - | **51.4%** | **50.0%** |

- The two are **comparable** (McNemar p = 0.161 on the held-out test).
- CCSN is far harder than Cloud-ImVN (98%): 11 look-alike types from photos all over the world. Easiest: contrail
  (F1 0.85-0.90), stratocumulus and cumulonimbus; hardest: altocumulus vs cirrocumulus and stratus.
- The 220 Kaggle test photos were scored against their real CCSN labels, which were never used for training. 6 of
  them are exact copies of training photos (a leak in the Kaggle data), so both numbers are given.
- `results/ccsn_11_classes/submission.csv` is the ensemble's Kaggle submission:
  `python -m cloudsense.predict_folder --images test --ckpt runs_ccsn/mobilenetv2/best.pt runs_ccsn/vit-small/best.pt --template submission.csv --out submission.csv`
- These models are trained on 70% of the training photos (the rest is for validation and testing); retraining on all
  of them would likely add a little for a real submission.
- **In the app:** every photo gets the 6-class sky category (the main result) **and** the cloud type by name from
  these two CCSN models (e.g. "Nimbostratus (Ns)"), shown as a suggestion because it is right about half the time.
  When the main model says clear sky, the app shows "No cloud" instead, because CCSN has no clear-sky class.
  Both files are in the repo: `runs/ccsn_mobilenetv2/best.pt`, `runs/ccsn_vit/best.pt`.

### Module C - LSTM (skipped in this release)

The build-up model is fully implemented as on Slide 9 (8 frames x 1281-d -> Linear(1281, 128) -> 2-layer LSTM,
hidden 128 -> building / steady / clearing) and passes the end-to-end test on synthetic time-lapses, but it has
**not been trained on real data**: it needs fixed-camera time-lapse sequences, and none are available yet (the
Bengaluru gallery photos are handheld and point in different directions; SWIMSEG has at most 5 shots of a view per
day). It is skipped in this release; the app's time-lapse tab says so. To add it later: record a time-lapse with a
fixed phone (1 photo every 30 s, 1-2 h, several days), then `python -m cloudsense.buildup frames ...` and
`python -m cloudsense.buildup train --data data/seqs`.

## 7. Things to be upfront about in your report

- **Coverage on evening photos is unreliable.** The U-Net learnt from SWIMSEG's daytime skies, so a plain grey or
  orange dusk sky can read as close to 100% cloud even when the 6-class model correctly says "clear sky".
- **Module C is skipped in this release** (implemented, not trained on real data - see above). If you add it, record a
  fixed-camera Bengaluru sky time-lapse, train it, and compare its
  score with the two baselines it prints ("always steady" and "extend the recent trend"). If it doesn't beat them,
  say so. Its labels mean "will coverage rise?", not "will it rain?".
- **Module B counts ground as cloud** on photos with a horizon (SWIMSEG has no ground). Use sky-only photos.
- The U-Net was trained for 10 epochs, not 40, because of CPU time. More epochs on a GPU may help a little.
- Cloud-ImVN is a curated, mostly-midday dataset; on real evening phone photos accuracy falls to 46.6% (63.1% after
  fine-tuning). Report both.
- The weather hints are rules of thumb, not a forecast.
- `cloudsense/synthetic.py` is for tests and demos only. Do not train the real models on it.

## Layout

```
config.yaml                 all settings
dashboard.py                control panel for the whole project (Streamlit)
CloudSense.bat / run_dashboard.sh   double-click launchers
app.py                      DemoApp (Streamlit)
cloudsense/
  inference.py              InferenceService, Preprocessor, TypeClassifier, CoverageEstimator, BuildUpTracker, HintLookup
  registry.py               ModelRegistry (runs/registry.json)
  config.py                 reads config.yaml
  data.py                   loaders, stratified / group-aware splits
  models.py                 MobileNetV2 / ViT-Small via timm, checkpoints
  train.py                  Module A (and the ViT for D)
  compare.py                Module D report: same split, 95% CI, McNemar test
  report.py                 A4 PDF report of results and the steps the models took
  segmentation.py           Module B U-Net
  coverage.py               coverage % / oktas, colour-threshold fallback, validation
  buildup.py                Module C LSTM
  gradcam.py                GradCamExplainer
  prepare.py                duplicate / label-conflict cleaning
  preprocess.py             crop own photos to the sky
  finetune.py               fine-tune on own photos, cross-validated by day
  ensemble.py               average cross-validated runs
  predict_folder.py         predict a whole folder to CSV (e.g. a Kaggle submission)
  synthetic.py              fake skies for tests
smoke_test.py               end-to-end install check
results/                    reports and figures from the runs in section 6
```
