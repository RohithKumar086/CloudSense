"""Module B - cloud coverage (%) and oktas.

Two ways to find the cloud pixels:
  1. U-Net (segmentation.py) - the main method. Trained on sky images with cloud masks (SWIMSEG). Pass --unet <ckpt>,
     or let InferenceService pick the registered one.
  2. Colour threshold (below) - the fallback when no U-Net is trained yet. Needs no training data.

Idea (plain-language): clear sky is much bluer than red; clouds are white/grey so red ~ blue.
So we look at NRBR = (B - R) / (B + R). Low NRBR -> cloud, high NRBR -> blue sky.
Threshold = Otsu's automatic split between the two groups of pixels; if the image has only one
group (all clear / all overcast) we fall back to a fixed threshold (R/B ~ 0.6, a classic value).

WHERE IT WORKS: images that are (almost) all sky - upward-facing or all-sky cameras, e.g. SWIMSEG. Use --fisheye
for round all-sky images.

WHERE IT FAILS (seen on real CCSN photos, which are ordinary photos, not sky-camera frames):
  - ground, sea, trees, buildings in the picture are counted as cloud (they are not blue)
  - black-and-white photos read as 100% cloud (no colour to go on)
  - thin contrails/cirrus against deep blue are under-counted, dark blue-grey storm cloud too
  - sunset/sunrise colours, sun glare, haze near the horizon
A rough "skip ground-coloured pixels" filter was tried and dropped: it fixed beaches and silhouettes but wrongly removed
warm-tinted white clouds. For photos with a horizon you need a trained segmentation model (e.g. CloudSegNet-style, trained on
SWIMSEG). Check any numbers with `validate` on labelled images before trusting them.

    python -m cloudsense.coverage run photo1.jpg photo2.jpg --out-dir outputs
    python -m cloudsense.coverage validate --images-dir data/synth --truth data/synth/coverage_truth.csv
    python -m cloudsense.coverage validate --images-dir swimseg/images --masks-dir swimseg/GTmaps
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

FIXED_NRBR_THR = 0.25    # R/B = 0.6
MAX_NRBR_THR = 0.30      # upper cap for the automatic threshold (R/B = 0.54)
MIN_SEPARATION = 0.15    # Otsu only trusted when the two pixel groups are this far apart
MAX_SIDE = 256           # work on a downsized copy: faster, and thresholds don't need 4K


def load_rgb(src, max_side=MAX_SIDE):
    img = src if isinstance(src, Image.Image) else Image.open(src)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    return np.asarray(img)


def nrbr(rgb):
    r, b = rgb[..., 0].astype(np.float32), rgb[..., 2].astype(np.float32)
    return (b - r) / (b + r + 1e-6)


def sky_circle(h, w):
    """Inscribed circle - for fisheye / all-sky cameras where the corners are trees, buildings, black."""
    yy, xx = np.ogrid[:h, :w]
    return (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2 <= (min(h, w) / 2) ** 2


def otsu_threshold(vals, bins=128, lo=-1.0, hi=1.0):
    hist, edges = np.histogram(vals, bins=bins, range=(lo, hi))
    p = hist / max(hist.sum(), 1)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m = np.cumsum(p * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    t = float(c[int(np.argmax(np.nan_to_num(between)))])
    below, above = vals[vals < t], vals[vals >= t]
    sep = float(above.mean() - below.mean()) if len(below) and len(above) else 0.0
    return t, sep


def cloud_mask(rgb, method="otsu", fisheye=False):
    v = nrbr(rgb)
    sky = sky_circle(*v.shape) if fisheye else np.ones(v.shape, bool)
    thr, used = FIXED_NRBR_THR, "fixed"
    if method == "otsu":
        t, sep = otsu_threshold(v[sky])
        if sep >= MIN_SEPARATION:
            # Cap: a pixel that is still clearly blue (R/B < ~0.54) is never cloud. Without this, the normal
            # blue-to-pale gradient towards the horizon of a CLEAR sky gets split in half and called cloud.
            thr, used = float(np.clip(t, 0.05, MAX_NRBR_THR)), "otsu"
    return (v < thr) & sky, sky, {"threshold": thr, "method": used}


def to_oktas(cov):
    if cov <= 0.005:
        return 0
    if cov >= 0.995:
        return 8
    return int(np.clip(round(cov * 8), 1, 7))


def analyze_coverage(src, method="otsu", fisheye=False, segmenter=None):
    """`segmenter`: a segmentation.Segmenter. If given, the U-Net decides which pixels are cloud."""
    rgb = load_rgb(src)
    if segmenter is not None:
        sky = sky_circle(*rgb.shape[:2]) if fisheye else np.ones(rgb.shape[:2], bool)
        mask = segmenter.predict_mask(rgb) & sky
        info = {"threshold": segmenter.threshold, "method": "unet"}
    else:
        mask, sky, info = cloud_mask(rgb, method, fisheye)
    cov = float(mask.sum() / max(sky.sum(), 1))
    return {"coverage": cov, "percent": round(100 * cov, 1), "oktas": to_oktas(cov), "mask": mask, "rgb": rgb, **info}


def overlay(rgb, mask, alpha=0.5):
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1 - alpha) + np.array([255, 60, 60], np.float32) * alpha
    return Image.fromarray(out.astype(np.uint8))


def _find_mask(masks_dir, stem):
    for suf in ("", "_GT", "_gt", "_mask"):
        for ext in (".png", ".jpg", ".bmp", ".tif"):
            p = masks_dir / f"{stem}{suf}{ext}"
            if p.exists():
                return p
    return None


def validate(images_dir, truth=None, masks_dir=None, invert=False, method="otsu", fisheye=False, segmenter=None):
    images_dir = Path(images_dir)
    pairs = []
    if truth:
        with open(truth, newline="") as f:
            pairs = [(images_dir / r["path"], float(r["true_cov"])) for r in csv.DictReader(f)]
    elif masks_dir:
        for p in sorted(images_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                mp = _find_mask(Path(masks_dir), p.stem)
                if mp is not None:
                    m = np.asarray(Image.open(mp).convert("L")) > 127
                    pairs.append((p, float((~m if invert else m).mean())))
    if not pairs:
        raise SystemExit("No (image, ground-truth) pairs found - check --truth / --masks-dir.")
    err, groups = [], {}
    for p, t in pairs:
        e = analyze_coverage(p, method, fisheye, segmenter)["coverage"] - t
        err.append(e)
        groups.setdefault(p.parent.name, []).append(e)
    err = np.array(err)
    print(f"{len(err)} images | mean abs error {100 * np.abs(err).mean():.1f} pp | bias {100 * err.mean():+.1f} pp | "
          f"worst {100 * np.abs(err).max():.1f} pp  (pp = percentage points of sky)")
    if len(groups) > 1 and len(groups) < 30:
        for g, e in sorted(groups.items()):
            e = np.array(e)
            print(f"  {g:<14} MAE {100 * np.abs(e).mean():5.1f} pp   bias {100 * e.mean():+5.1f} pp   n={len(e)}")
    return {"mae": float(np.abs(err).mean()), "bias": float(err.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="coverage of one or more photos")
    r.add_argument("images", nargs="+")
    r.add_argument("--out-dir", default=None, help="save red-overlay images here")
    r.add_argument("--fisheye", action="store_true", help="ignore everything outside the inscribed circle")
    r.add_argument("--method", choices=["otsu", "fixed"], default="otsu")
    r.add_argument("--unet", default=None, help="U-Net checkpoint (runs/unet/best.pt); overrides --method")
    v = sub.add_parser("validate", help="compare against ground truth")
    v.add_argument("--images-dir", required=True)
    v.add_argument("--truth", help="CSV with columns path,true_cov (0-1)")
    v.add_argument("--masks-dir", help="folder of binary masks (white = cloud), matched to images by file name")
    v.add_argument("--invert", action="store_true", help="masks where black = cloud")
    v.add_argument("--fisheye", action="store_true")
    v.add_argument("--method", choices=["otsu", "fixed"], default="otsu")
    v.add_argument("--unet", default=None, help="validate a U-Net checkpoint instead of the colour threshold")
    a = ap.parse_args()
    seg = None
    if a.unet:
        from .segmentation import Segmenter
        seg = Segmenter(a.unet)
    if a.cmd == "run":
        for path in a.images:
            res = analyze_coverage(path, a.method, a.fisheye, seg)
            print(f"{path}: {res['percent']}% cloud ({res['oktas']}/8 oktas, {res['method']} thr={res['threshold']:.2f})")
            if a.out_dir:
                Path(a.out_dir).mkdir(parents=True, exist_ok=True)
                overlay(res["rgb"], res["mask"]).save(Path(a.out_dir) / f"{Path(path).stem}_coverage.png")
    else:
        validate(a.images_dir, a.truth, a.masks_dir, a.invert, a.method, a.fisheye, seg)


if __name__ == "__main__":
    main()
