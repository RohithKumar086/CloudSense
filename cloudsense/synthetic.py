"""Procedural sky images.

Only for smoke-testing the pipeline (and for a demo when no real dataset is at hand).
They prove the code runs and can learn *something*; they say nothing about real-world accuracy.
Because the true cloud fraction is known by construction, they also let us sanity-check coverage.py.

    python -m cloudsense.synthetic classify  --out data/synth     --per-class 60
    python -m cloudsense.synthetic segment   --out data/synth_seg --n 120
    python -m cloudsense.synthetic timelapse --out data/synth_seq --n-seq 6 --frames 60
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["clear", "cirrus", "cumulus", "stratus", "cumulonimbus"]


def _fbm(size, rng, scales, aniso=(1.0, 1.0)):
    """Fractal noise in [0, 1]. `aniso` stretches the grid (x, y) -> streaks for cirrus."""
    out = np.zeros((size, size), dtype=np.float32)
    for i, s in enumerate(scales):
        gx, gy = max(2, int(s * aniso[0])), max(2, int(s * aniso[1]))
        grid = rng.random((gy, gx)).astype(np.float32)
        up = Image.fromarray(grid).resize((size, size), Image.BICUBIC)
        out += np.asarray(up, dtype=np.float32) / (i + 1)
    out -= out.min()
    return out / (out.max() + 1e-8)


def _sky_base(size, rng):
    g = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    top = np.array([50, 115, 215], np.float32) + rng.uniform(-10, 10, 3)
    hor = np.array([110, 170, 230], np.float32) + rng.uniform(-10, 10, 3)
    return np.broadcast_to(top * (1 - g) + hor * g, (size, size, 3)).copy()


def _alpha(field, cov, soft, amax):
    """Cloud opacity so that `cov` of the pixels are cloud."""
    if cov <= 0.0:
        return np.zeros_like(field)
    if cov >= 0.999:
        return np.full_like(field, amax)
    thr = np.quantile(field, 1.0 - cov)
    return np.clip((field - thr) / soft + 0.5, 0.0, 1.0) * amax


def _compose(base, a, shade, rng):
    cloud = shade[..., None] * 255.0 * np.array([1.0, 1.0, 1.02], np.float32)
    img = base * (1 - a[..., None]) + cloud * a[..., None]
    img = img * rng.uniform(0.92, 1.08) + rng.normal(0, 3.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_sky(cls, size=224, rng=None):
    """Return (uint8 HxWx3 image, true cloud fraction)."""
    img, cov, _ = make_sky_with_mask(cls, size, rng)
    return img, cov


def make_sky_with_mask(cls, size=224, rng=None):
    """Return (uint8 HxWx3 image, true cloud fraction, bool cloud mask)."""
    rng = rng or np.random.default_rng()
    base = _sky_base(size, rng)
    if cls == "clear":
        cov = rng.uniform(0.0, 0.04)
        f = _fbm(size, rng, (6, 12, 24, 48))
        a, shade = _alpha(f, cov, 0.05, 1.0), np.ones_like(f)
    elif cls == "cirrus":
        cov = rng.uniform(0.25, 0.6)
        f = _fbm(size, rng, (4, 8, 16, 32), aniso=(0.25, 1.5))
        a, shade = _alpha(f, cov, 0.15, 0.55), np.full_like(f, 0.96)
    elif cls == "cumulus":
        cov = rng.uniform(0.3, 0.55)
        f = _fbm(size, rng, (3, 6, 12, 24, 48))
        a, shade = _alpha(f, cov, 0.05, 1.0), 0.78 + 0.22 * f
    elif cls == "stratus":
        cov = 1.0
        f = _fbm(size, rng, (2, 4, 8))
        a, shade = _alpha(f, cov, 0.1, 0.92), 0.62 + 0.15 * f
    elif cls == "cumulonimbus":
        cov = rng.uniform(0.65, 0.9)
        f = _fbm(size, rng, (2, 4, 8, 16, 32))
        a, shade = _alpha(f, cov, 0.06, 1.0), 0.32 + 0.5 * f
    else:
        raise ValueError(f"unknown class {cls!r}; pick from {CLASSES}")
    mask = a >= 0.5 * a.max() if a.max() > 0 else np.zeros_like(a, bool)
    return _compose(base, a, shade, rng), float(mask.mean()), mask


def make_dataset(out, per_class=60, size=224, seed=0):
    out, rng = Path(out), np.random.default_rng(seed)
    rows = []
    for cls in CLASSES:
        (out / cls).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img, cov = make_sky(cls, size, rng)
            rel = f"{cls}/{cls}_{i:04d}.jpg"
            Image.fromarray(img).save(out / rel, quality=92)
            rows.append((rel, f"{cov:.4f}"))
    _write_truth(out, rows)
    return out


def make_seg_dataset(out, n=120, size=256, seed=0):
    """SWIMSEG-style layout for the U-Net: images/0001.png + GTmaps/0001_GT.png (white = cloud)."""
    out, rng = Path(out), np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "GTmaps").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, _, mask = make_sky_with_mask(CLASSES[i % len(CLASSES)], size, rng)
        Image.fromarray(img).save(out / "images" / f"{i:04d}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "GTmaps" / f"{i:04d}_GT.png")
    return out


def make_timelapse(out, n_seq=6, n_frames=60, size=160, seed=0):
    """Cumulus field drifting with the wind while its coverage rises and falls (sinusoid)."""
    out, rng = Path(out), np.random.default_rng(seed)
    rows = []
    for s in range(n_seq):
        d = out / f"seq_{s:03d}"
        d.mkdir(parents=True, exist_ok=True)
        base = _sky_base(size, rng)
        field = _fbm(size, rng, (3, 6, 12, 24, 48))
        dx = int(rng.integers(1, 4))
        c0, amp = rng.uniform(0.3, 0.6), rng.uniform(0.2, 0.38)
        period, phi = rng.uniform(28, 55), rng.uniform(0, 2 * np.pi)
        for t in range(n_frames):
            cov = float(np.clip(c0 + amp * np.sin(2 * np.pi * t / period + phi), 0.03, 0.97))
            f = np.roll(field, dx * t, axis=1)
            img = _compose(base, _alpha(f, cov, 0.05, 1.0), 0.78 + 0.22 * f, rng)
            rel = f"seq_{s:03d}/frame_{t:03d}.jpg"
            Image.fromarray(img).save(out / rel, quality=92)
            rows.append((rel, f"{cov:.4f}"))
    _write_truth(out, rows)
    return out


def _write_truth(out, rows):
    with open(Path(out) / "coverage_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true_cov"])
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify", help="class folders for the type classifier")
    c.add_argument("--out", default="data/synth")
    c.add_argument("--per-class", type=int, default=60)
    c.add_argument("--size", type=int, default=224)
    c.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("segment", help="images + cloud masks for the U-Net")
    g.add_argument("--out", default="data/synth_seg")
    g.add_argument("--n", type=int, default=120)
    g.add_argument("--size", type=int, default=256)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("timelapse", help="frame sequences for the build-up LSTM")
    t.add_argument("--out", default="data/synth_seq")
    t.add_argument("--n-seq", type=int, default=6)
    t.add_argument("--frames", type=int, default=60)
    t.add_argument("--size", type=int, default=160)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "classify":
        print("wrote", make_dataset(a.out, a.per_class, a.size, a.seed))
    elif a.cmd == "segment":
        print("wrote", make_seg_dataset(a.out, a.n, a.size, a.seed))
    else:
        print("wrote", make_timelapse(a.out, a.n_seq, a.frames, a.size, a.seed))


if __name__ == "__main__":
    main()
