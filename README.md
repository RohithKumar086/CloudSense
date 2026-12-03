# CloudSense

Point it at a ground-level photo of the sky and it tells you:

1. **Cloud type** (cirrus, cumulus, cumulonimbus, ...) - CNN classifier
2. **Cloud coverage** (% of sky and oktas, 0-8) - colour-based, no training needed
3. **Build-up check** - from a time-lapse, is the sky clearing / steady / building? - LSTM
4. **CNN vs Vision Transformer** comparison on the same test images, with a fair read-out

## 1. Setup (Windows / PowerShell)

```powershell
cd cloudsense
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python smoke_test.py
```

`smoke_test.py` builds a tiny fake-sky dataset and runs every step end to end (offline, about a minute on CPU).
If it prints `ALL STEPS PASSED`, your install is good. Its accuracy numbers mean nothing for real clouds.

The default PyTorch wheel on Windows is CPU-only. That is fine for resnet18 / vit-tiny on a few thousand
images (minutes per epoch). For a GPU, install the CUDA build from pytorch.org first.

## 2. Datasets

| What | Dataset | Notes |
|---|---|---|
| Cloud type (needed) | **CCSN** - 2,543 images, 256x256, 11 classes (Ac, As, Cb, Cc, Ci, Cs, Ct, Cu, Ns, Sc, St) | Best fit. The authors' GitHub page (`upuil/CCSN-Database`) says you fill in a form to get the download instructions. Cite Zhang et al. 2018, *CloudNet*, GRL. |
| Cloud type (quick start) | **SWIMCAT** - 784 images, 125x125, 5 classes (clear, patterned, thick dark, thick white, veil) | Small and easy; good for a first run. **SWIMCAT-ext** (2,100 images, 6 classes) is on Mendeley Data, DOI 10.17632/vwdd9grvdp.1 |
| Coverage check (optional) | **SWIMSEG** - 1,013 sky images with binary cloud masks | Lets you measure the coverage error on real photos (see below) |
| Build-up LSTM | Your own time-lapse | A phone or webcam pointed at the sky works. No labels needed. |

Put the type dataset in **one folder per class**, then clean it (removes exact duplicate images, which would
otherwise leak between train and test, and images filed under two different classes):

```powershell
python -m cloudsense.prepare --src raw/CCSN_v2 --out data/CCSN
python -m cloudsense.prepare --src raw/Swimcat-extend --out data/SWIMCAT_ext   # optional second dataset
```

On the copies we checked: CCSN 2,543 -> 2,523 images (14 duplicates, plus 3 pairs where the same picture is labelled
as two classes: Ac/As, Ac/As, Cc/Cs); SWIMCAT-ext 2,100 -> 2,064 (36 duplicates). Near-duplicates are not detected.

## 3. Run it

```powershell
# train (ImageNet-pretrained by default; first run downloads weights)
python -m cloudsense.train --data data/CCSN --model cnn --epochs 15 --group-split   # -> runs/cnn/
python -m cloudsense.train --data data/CCSN --model vit --epochs 15 --group-split   # -> runs/vit/

# CNN vs ViT on the identical test split -> runs/compare/comparison.md / .png / .csv
python -m cloudsense.compare --data data/CCSN --models cnn vit --epochs 15 --group-split

# one photo: type + coverage + hint
python -m cloudsense.predict photo.jpg --ckpt runs/cnn/best.pt

# coverage only (no model needed), saves a red-overlay image
python -m cloudsense.coverage run photo.jpg --out-dir outputs
python -m cloudsense.coverage validate --images-dir swimseg/images --masks-dir swimseg/GTmaps

# time-lapse build-up
python -m cloudsense.buildup frames --video sky.mp4 --every-sec 30 --out data/seqs/day1
python -m cloudsense.buildup train  --data data/seqs --clf runs/cnn/best.pt --out runs/buildup
python -m cloudsense.buildup predict --frames data/seqs/day1 --model runs/buildup/buildup.pt

# demo app
streamlit run app.py
```

Other models: `--model effnet`, `vit-small`, or any [timm](https://github.com/huggingface/pytorch-image-models) name.
Smaller GPU/CPU: `--img-size 160 --batch-size 16`.

## 4. How it works (short)

- **Classifier** - timm models, pretrained then fine-tuned. Augmentation avoids hue jitter and vertical flips
  because colour and "up" matter for clouds. The best epoch is picked on validation macro-F1; the test split is
  used once, at the end.
- **Coverage** - clear sky is much bluer than red, clouds are white/grey. NRBR = (B-R)/(B+R) per pixel, split with
  Otsu's threshold (capped so a still-blue pixel is never cloud; fixed fallback when the image has only one kind
  of pixel). Use `--fisheye` for all-sky cameras. **It only suits images that are (nearly) all sky** - see section 5.
- **Build-up** - per frame: coverage, blue-ness, brightness (+ optional CNN type probabilities). LSTM looks at the
  last 8 frames and says whether coverage 4 frames later will be up / down / flat by more than `--delta`.
  Labels come from the time-lapse itself. Validation is never shuffled and is compared against two dumb baselines.
- **Compare** - same split for every model, 95% bootstrap interval on accuracy, McNemar test on the disagreements.

## 5. Results so far (real data, trained in a CPU-only cloud workspace)

**Read this first:** the workspace had no GPU and could not download ImageNet weights, so every model below was
trained **from scratch at 128 px**, 25 epochs (CCSN) / 15 epochs (SWIMCAT-ext). That is a floor, not what you will get
on your machine, where `train`/`compare` start from pretrained weights by default. Expect CCSN to improve a lot;
re-run `compare` there and use those numbers in your report. Files for each run are in `results/`.

| dataset (after cleaning) | split | test images | CNN (resnet18) | ViT (vit-tiny) | CNN vs ViT |
|---|---|---|---|---|---|
| CCSN, 11 classes (2,523 imgs) | stratified | 379 | 38.0% (33.0-42.7) | 37.2% (32.5-42.2) | tied (McNemar p = 0.84) |
| SWIMCAT-ext, 6 classes (2,064 imgs) | stratified | 310 | 97.1% | 87.1% | CNN better (p < 0.001) |
| SWIMCAT-ext, 6 classes | **group-aware** | 295 | **94.9%** (92.2-97.3) | **85.1%** (80.7-89.2) | CNN better (p < 0.001) |

What to take from it:

- **CCSN from scratch is weak (~38%)** - 1.7k training images is too few without pretraining. Errors are the classic
  look-alikes (Ns vs Sc, St vs Sc, Ac vs Cc); see `results/ccsn/cnn_confusion_matrix.png`.
- **SWIMCAT-ext is easy, and partly memorised.** 52% of its images (1,076 of 2,064) share a photo with at least one
  other image - only about 1,490 distinct photos - the same photo re-cropped or re-coloured (`results/figures/swimcat_ext_near_duplicates.png`). With a normal random
  split these leak from train to test, so the honest number is the **group-aware** row (`--group-split`), about 2
  points lower here. Report that one.
- **"CNN beats ViT" here is mostly a no-pretraining effect.** ViTs need pretraining far more than CNNs. On CCSN
  they tie; do not generalise the SWIMCAT gap. Re-run `compare` with pretrained weights for the real comparison.
- CCSN may leak a little too: by a coarse image hash, up to 4% of test images have an identical twin in train and up to
  9% a close one (the coarse hash over-counts plain skies, so treat these as upper bounds). Small next to a 38%
  score, but use `--group-split` for the final CCSN run too.

## 6. Things to be upfront about in your report

- **Coverage % is not reliable on ordinary photos.** Checked by eye on real CCSN images
  (`results/figures/coverage_real_photos.png`): ground, sea, trees and
  buildings get counted as cloud, black-and-white photos read as 100%, and thin contrails and dark storm clouds are
  under-counted. It does work on sky-only images (a lone white cumulus on blue read ~20%, which looks right). On
  synthetic skies the error is about 1 percentage point, but that only proves the code, not real accuracy. CCSN has no
  masks, so there is no real number yet: run `validate` on SWIMSEG (images + masks) and report that. For photos with a
  horizon you need a trained segmentation model (CloudSegNet-style, trained on SWIMSEG). The CloudSegNet GitHub repo
  is code only; its README links to the SWIMSEG / SWINSEG downloads.
- CCSN is small (2.5k images): expect noisy test scores and a CNN/ViT gap that may sit inside the noise.
  `compare` tells you when that is the case.
- Public cloud datasets contain duplicates and label conflicts (CCSN: 3 pictures filed under two classes). Always run
  `prepare` first and use `--group-split`.
- The build-up LSTM has only been run on synthetic time-lapses (where it beat the two baselines on held-out sequences,
  but not in the tiny smoke test). It has not seen a real time-lapse yet.
- The build-up labels are defined from measured coverage, so this is "will coverage rise?", not "will it rain?".
  The weather hints in `predict.py` are rules of thumb, not a forecast.
- `cloudsense/synthetic.py` is for testing and demos only. Do not train the real model on it.

## Layout

```
cloudsense/
  data.py      loaders, splits, near-dup groups  models.py    timm model zoo + checkpoints
  prepare.py   remove duplicates/label conflicts train.py     classifier training
  compare.py   CNN vs ViT report                 coverage.py  coverage %, oktas, validate
  buildup.py   time-lapse LSTM                   predict.py   one photo -> everything
  synthetic.py fake skies for tests
app.py         Streamlit demo
smoke_test.py  end-to-end install check
results/       reports, confusion matrices and figures from the runs above
```
