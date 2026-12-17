"""Black-and-white system pipeline figure for the paper: python results/figures/make_pipeline_bw.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
OUT = Path(__file__).parent

W, H = 10.4, 5.0
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, title, body, lw=1.1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", lw=lw, ls=ls,
                                ec="black", fc="white"))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(x + w / 2, y + (h - 0.36) / 2, body, ha="center", va="center", fontsize=7.8, linespacing=1.3)
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def arrow(p, q, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.0, color="black", ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def panel(y, h, title):
    ax.add_patch(Rectangle((0.1, y), W - 0.2, h, fill=False, ec="black", lw=0.8, ls=(0, (5, 3))))
    ax.text(0.25, y + h - 0.12, title, fontsize=10.5, fontweight="bold", va="top")


# ---- online inference ---------------------------------------------------------------------------------------
panel(2.32, 2.6, "Online Inference Pipeline (Dashboard / App / CLI → InferenceService)")
bw, bh, gap, x0, yt = 2.2, 0.82, 0.33, 0.3, 3.62
X = [x0 + i * (bw + gap) for i in range(4)]
inp = box(X[0], yt, bw, bh, "Input Sky Media", "single photo, batch, or\n8-frame time-lapse window (opt.)")
pre = box(X[1], yt, bw, bh, "Preprocessor", "RGB check (≥ 32 px per side)\nresize + ImageNet normalise")
svc = box(X[2], yt, bw, bh, "InferenceService", "orchestrates all modules\nensemble (A + D), mirror TTA", lw=1.8)
mdl = box(X[3], yt, bw, bh, "Model Layer", "A/D: 6-class + CCSN 11-class\nB: U-Net  |  C: BuildUpTracker (n/t)")
yb = 2.48
out = box(X[2], yb, bw, bh, "Outputs & A4 PDF", "type, genus, cover %, oktas,\nGrad-CAM, report.py PDF")
exp = box(X[3], yb, bw, bh, "Explainability & Hints", "GradCamExplainer (CNN / ViT)\nHintLookup (17 cloud keys)")
arrow((inp["r"], inp["cy"]), (pre["l"], pre["cy"]))
arrow((pre["r"], pre["cy"]), (svc["l"], svc["cy"]))
arrow((svc["r"], svc["cy"]), (mdl["l"], mdl["cy"]))
arrow((mdl["cx"], mdl["b"]), (exp["cx"], exp["t"]))
arrow((exp["l"], exp["cy"]), (out["r"], out["cy"]))
arrow((svc["cx"], svc["b"]), (out["cx"], out["t"]))

# ---- offline pipeline ---------------------------------------------------------------------------------------
panel(0.1, 2.05, "Offline Data Hygiene, Training, Replay Adaptation & Evaluation Pipeline")
yo = 0.32
cur = box(X[0], yo, bw, 1.2, "Data Curation", "prepare.py: MD5 dedup & label conflicts\n"
          "data.py: dHash + detail groups\npreprocess.py: EXIF & sky crop")
trn = box(X[1], yo, bw, 1.2, "Training & Adaptation", "train.py (A / D)\nsegmentation.py (B)\n"
          "finetune.py: 5-fold, full replay\nbuildup.py (C)")
evl = box(X[2], yo, bw, 1.2, "Evaluation Suite", "compare.py: 95% CI & McNemar\n"
          "segmentation.py: IoU, Dice, ±2 oktas\nensemble.py: probability average\npredict_folder.py: batch + TTA")
reg = box(X[3], yo, bw, 1.2, "ModelRegistry", "runs/registry.json\nclassifier, vit, segmenter,\n"
          "buildup, genus_cnn, genus_vit", lw=1.8)
arrow((cur["r"], cur["cy"]), (trn["l"], trn["cy"]))
arrow((trn["r"], trn["cy"]), (evl["l"], evl["cy"]))
arrow((evl["r"], evl["cy"]), (reg["l"], reg["cy"]))

# registry -> InferenceService, routed through the gap between the boxes
xg = X[3] - gap / 2
for (a, b) in [((reg["cx"], reg["t"]), (reg["cx"], 2.2)), ((reg["cx"], 2.2), (xg, 2.2)),
               ((xg, 2.2), (xg, svc["cy"] - 0.22))]:
    ax.plot(*zip(a, b), color="black", lw=1.0, ls=(0, (4, 3)))
arrow((xg, svc["cy"] - 0.22), (svc["r"], svc["cy"] - 0.22), ls=(0, (4, 3)))
ax.text(reg["cx"] + 0.08, (reg["t"] + 2.15) / 2, "checkpoints loaded\nat startup", fontsize=7.5,
        style="italic", va="center")

ax.text(W - 0.25, 0.16, "n/t = implemented, not trained", fontsize=7, ha="right", va="center", style="italic")

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"pipeline_bw.{ext}", dpi=600 if ext == "png" else None, facecolor="white",
                bbox_inches="tight", pad_inches=0.05)
print("saved", *(OUT / f"pipeline_bw.{e}" for e in ("png", "pdf", "svg")))
