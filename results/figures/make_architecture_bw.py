"""Black-and-white architecture figure for the paper: python results/figures/make_architecture_bw.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
OUT = Path(__file__).parent

W, H = 10.35, 4.85
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

BX, BW, BH, GAP = 0.35, 2.15, 0.78, 0.29
xs = [BX + i * (BW + GAP) for i in range(4)]
FILL = ["white"] * 4  # pure black and white

modules = [
    ("Module A: Cloud-Type CNN (Cloud-ImVN + Bengaluru fine-tuning with full replay)", "-", [
        ("Input", "RGB sky photo\n3×224×224 (+ flip TTA)"),
        ("MobileNetV2", "ImageNet-pretrained\n7×7×1280 feature map"),
        ("GAP + Dropout", "global average pool\n1280-d, dropout 0.3"),
        ("Linear Head", "1280 → 6 (or 11) classes\nclass-weighted CE")]),
    ("Module B: Sky-Coverage U-Net (SWIMSEG, date-grouped split; NRBR fallback)", "-", [
        ("Input", "RGB sky photo\n3×256×256"),
        ("U-Net Encoder", "4 down blocks 32→64→128→256\n+ 512 bottleneck"),
        ("U-Net Decoder", "4 up blocks\n+ skip connections"),
        ("Mask & Oktas", "1×256×256 sigmoid, BCE + Dice\ncloud if p ≥ 0.5 → cover %, oktas")]),
    ("Module C: Build-Up Trend LSTM (implemented, not trained: no time-lapse data)", "--", [
        ("Frame Window", "8 frames × 1281-d\n(1280-d A embed. + B cover)"),
        ("Projection", "Linear(1281 → 128)\n+ ReLU"),
        ("2-Layer LSTM", "hidden 128\ndropout 0.2"),
        ("Trend Head", "128 → 3 classes\nclearing / steady / building")]),
    ("Module D: ViT-Small/16 Comparison (224 pretrained, 128 scratch, CCSN; ensemble with A)", "-", [
        ("Input", "same splits as A\n3×224×224 / 3×128×128"),
        ("Patch Embed", "16×16 patches\n196 or 64 tokens + CLS"),
        ("Transformer", "12 layers, 6 heads\n384-d embedding"),
        ("Head & Fusion", "384 → 6 (or 11) classes\nprob. average with A; McNemar")]),
]

ROW_TOP = [4.48, 3.28, 2.08, 0.88]
centers = {}
for r, (title, ls, boxes) in enumerate(modules):
    y = ROW_TOP[r] - BH
    ax.text(BX, ROW_TOP[r] + 0.1, title, fontsize=10.5, fontweight="bold", va="bottom")
    for c, (name, sub) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((xs[c], y), BW, BH, boxstyle="round,pad=0,rounding_size=0.08",
                                    lw=1.1, ls=ls, ec="black", fc=FILL[c]))
        ax.text(xs[c] + BW / 2, y + BH - 0.19, name, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(xs[c] + BW / 2, y + 0.29, sub, ha="center", va="center", fontsize=7.8, linespacing=1.25)
        centers[(r, c)] = (xs[c], y, BW, BH)
        if c:
            ax.add_patch(FancyArrowPatch((xs[c - 1] + BW, y + BH / 2), (xs[c], y + BH / 2),
                                         arrowstyle="-|>", mutation_scale=11, lw=1.0, color="black"))


def dashed(points, lw=0.9):
    for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
        ax.plot([x0, x1], [y0, y1], color="black", lw=lw, ls=(0, (4, 3)))
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=10, lw=lw,
                                 color="black", ls=(0, (4, 3))))


# A (GAP, 1280-d embedding) -> C frame window (left side)
gx, gy, _, _ = centers[(0, 2)]
fx, fy, fw, fh = centers[(2, 0)]
yA = gy - 0.12
dashed([(gx + BW / 2, gy), (gx + BW / 2, yA), (0.2, yA), (0.2, fy + fh / 2), (fx, fy + fh / 2)])
# B (coverage) -> C frame window (bottom), routed down the right side
mx, my, mw, mh = centers[(1, 3)]
yC = fy - 0.14
dashed([(mx + mw, my + mh / 2), (W - 0.33, my + mh / 2), (W - 0.33, yC), (fx + fw / 2, yC), (fx + fw / 2, fy)])
# labels sit beside the vertical runs, clear of the module titles
ax.text(0.1, (yA + fy + fh / 2) / 2, "1280-d embedding (A → C)", rotation=90, fontsize=7.5, ha="center",
        va="center", style="italic")
ax.text(W - 0.21, (my + mh / 2 + yC) / 2, "coverage / 100 (B → C)", rotation=-90, fontsize=7.5, ha="center",
        va="center", style="italic")

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"architecture_bw.{ext}", dpi=600 if ext == "png" else None, facecolor="white",
                bbox_inches="tight", pad_inches=0.05)
print("saved", *(OUT / f"architecture_bw.{e}" for e in ("png", "pdf", "svg")))
