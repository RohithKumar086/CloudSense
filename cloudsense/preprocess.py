"""Prepare your own sky photos (e.g. a phone gallery) for testing - the "Bengaluru held-out set" on Slide 6.

    python -m cloudsense.preprocess --src my_photos --out data/bengaluru

For every photo:
  1. read it (JPG / PNG / HEIC), rotate it the way the phone shows it (EXIF orientation)
  2. drop GPS / camera metadata - only the pixels are saved
  3. skip exact duplicates and night photos (night is out of scope, Slide 6)
  4. CROP TO THE SKY: buildings, trees, wires and ground are cut away. Both models count anything that is not sky as
     cloud, so this matters. Ground = green, brown/brick, much darker than the sky, or textured-but-not-cloud regions
     that are connected to the BOTTOM edge (clouds never are). The crop is the largest square above all of it.
  5. save a square JPG (max 1024 px; the models resize to 224 / 256 themselves)

Outputs in --out:
  images/<name>.jpg      cropped photos, ready for the models
  crops.csv              crop box per photo + status (ok / check / skipped and why) - edit a box and re-run to override
  review_sheet.jpg       every photo with its crop box (green = ok, orange = please check, red = skipped)

To fix a bad crop: change left,top,right,bottom for that row in crops.csv (pixel coordinates of the rotated original),
set status to "manual", and run the same command again. Manual rows are never recomputed.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
WORK = 400            # analyse at this width
MIN_SKY_SIDE = 0.30   # crop side must be at least 30% of the photo's shorter side, else "check"
MAX_OUT = 1024


def open_photo(path):
    if Path(path).suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            raise SystemExit("HEIC photo found: pip install pillow-heif")
    img = Image.open(path)
    if img.format == "JPEG":
        img.draft("RGB", (2400, 2400))      # decode big phone JPEGs at reduced size: much faster, still > 1024 px
    img = ImageOps.exif_transpose(img)      # phone rotation
    return img.convert("RGB")               # new image: no EXIF / GPS carried over


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def ground_mask(rgb):
    """bool mask of ground / buildings / trees: non-sky regions connected to the BOTTOM edge of the photo.

    Non-sky = green (trees), warm (soil, brick, roofs), much darker than the sky (silhouettes), or textured without
    being blue or bright white/grey. Clouds are not connected to the bottom edge, so they are kept even when textured.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = (hsv[..., i].astype(int) for i in range(3))
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    texture = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 2)
    top = val[: max(1, val.shape[0] // 4)]
    sky_v = float(np.median(top))                          # typical sky brightness (top quarter of the photo)
    blue = (b > r + 8) & (hue >= 85) & (hue <= 135)
    bright_neutral = (sat < 45) & (val > 0.75 * sky_v)
    green = (g > r + 8) & (g > b + 3)
    warm = (r > b + 20) & (sat > 60) & (val < 0.9 * sky_v)
    dark = val < 0.45 * sky_v
    textured = (texture > 35) & ~blue & ~bright_neutral
    ground = (green | warm | dark | textured).astype(np.uint8)
    ground = cv2.morphologyEx(ground, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ground = cv2.morphologyEx(ground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(ground)
    bottom = set(np.unique(lab[-1])) - {0}
    return np.isin(lab, list(bottom)) if bottom else np.zeros(ground.shape, bool)


def sky_heights(ground, margin=0.03):
    """For each column, how far down from the top the photo is free of ground (minus a small safety margin)."""
    H = ground.shape[0]
    has = ground.any(axis=0)
    first = np.where(has, ground.argmax(axis=0), H)
    first = cv2.erode(first.astype(np.float32)[None], np.ones((1, 9), np.uint8))[0]   # widen thin poles/wires
    return np.clip(first - int(margin * H), 0, H).astype(int)


def top_square(heights):
    """Largest square touching the top edge that stays above the ground in every column it covers."""
    W = len(heights)
    for side in range(min(int(heights.max()), W), 0, -2):
        ok = (heights >= side).astype(int)
        cs = np.concatenate([[0], np.cumsum(ok)])
        hit = np.where(cs[side:] - cs[:-side] == side)[0]
        if len(hit):
            # among fitting positions, prefer the one closest to the centre
            mid = hit[np.argmin(np.abs(hit + side / 2 - W / 2))]
            return int(mid), 0, int(mid + side), int(side)
    return 0, 0, 0, 0


def analyse(img):
    W, H = img.size
    k = WORK / W
    small = np.asarray(img.resize((WORK, max(1, round(H * k))), Image.BILINEAR))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    info = {"sharpness": sharpness(gray), "brightness": float(gray.mean())}
    m = ground_mask(small)
    info["sky_fraction"] = float(1 - m.mean())
    l, t, r, b = top_square(sky_heights(m))
    box = tuple(int(round(x / k)) for x in (l, t, r, b))
    return box, info, m


def preprocess(src, out, min_sharpness=0.0, min_brightness=45.0):
    src, out = Path(src), Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    manual = {}
    if (out / "crops.csv").exists():
        with open(out / "crops.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["status"] == "manual":
                    manual[row["source"]] = tuple(int(row[c]) for c in ("left", "top", "right", "bottom"))
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no photos found in {src}")
    seen, rows, thumbs = {}, [], []
    for i, p in enumerate(files):
        rel = str(p.relative_to(src))
        name = f"photo_{i + 1:03d}"
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        row = {"name": name, "source": rel, "left": "", "top": "", "right": "", "bottom": "", "status": "", "note": ""}
        try:
            img = open_photo(p)
        except Exception as e:  # unreadable file
            row.update(status="skipped", note=f"unreadable ({type(e).__name__})")
            rows.append(row)
            continue
        if digest in seen:
            row.update(status="skipped", note=f"duplicate of {seen[digest]}")
            rows.append(row)
            continue
        seen[digest] = name
        box, info, _ = analyse(img)
        W, H = img.size
        if rel in manual:
            box, status, note = manual[rel], "manual", "your crop"
        elif info["brightness"] < min_brightness:
            status, note = "skipped", f"too dark / night (brightness {info['brightness']:.0f})"
        elif min_sharpness > 0 and info["sharpness"] < min_sharpness:
            status, note = "check", f"may be blurry (sharpness {info['sharpness']:.0f}) - a plain sky is naturally smooth"
        elif box[2] - box[0] < MIN_SKY_SIDE * min(W, H):
            status, note = "check", f"little clear sky found (sky {info['sky_fraction']:.0%}); set a manual crop"
        else:
            status, note = "ok", f"sky {info['sky_fraction']:.0%} of photo"
        row.update(left=box[0], top=box[1], right=box[2], bottom=box[3], status=status, note=note)
        if status in ("ok", "manual", "check") and box[2] > box[0]:
            crop = img.crop(box)
            if max(crop.size) > MAX_OUT:
                crop = crop.resize((MAX_OUT, round(crop.height * MAX_OUT / crop.width)), Image.LANCZOS)
            crop.save(out / "images" / f"{name}.jpg", quality=92)   # pixels only: no EXIF / GPS
        rows.append(row)
        k = 240 / max(img.size)                     # keep only a thumbnail in memory
        thumbs.append((name, img.resize((max(1, round(img.width * k)), max(1, round(img.height * k)))),
                       tuple(round(c * k) for c in box), status))

    with open(out / "crops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _review_sheet(thumbs, out / "review_sheet.jpg")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "manual", "check", "skipped")}
    print(f"{len(files)} photos -> {counts}  |  cropped photos in {out / 'images'}  |  look at review_sheet*.jpg in {out}")
    for r in rows:
        if r["status"] in ("check", "skipped"):
            print(f"  {r['status']:<8} {r['source']}: {r['note']}")
    return rows


def _review_sheet(thumbs, path, tw=240, cols=5, per_page=40):
    """review_sheet.jpg, or review_sheet_01.jpg, _02 ... when there are more than `per_page` photos."""
    if len(thumbs) > per_page:
        for k in range(0, len(thumbs), per_page):
            _review_page(thumbs[k:k + per_page], path.with_name(f"{path.stem}_{k // per_page + 1:02d}{path.suffix}"), tw, cols)
    else:
        _review_page(thumbs, path, tw, cols)


def _review_page(thumbs, path, tw=240, cols=5):
    colour = {"ok": (0, 200, 0), "manual": (0, 150, 255), "check": (255, 150, 0), "skipped": (230, 0, 0)}
    tiles = []
    for name, img, box, status in thumbs:
        k = tw / max(img.size)
        t = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))))
        d = ImageDraw.Draw(t)
        if box[2] > box[0]:
            d.rectangle([round(c * k) for c in box], outline=colour[status], width=3)
        tile = Image.new("RGB", (tw, tw + 18), "white")
        tile.paste(t, ((tw - t.width) // 2, 18 + (tw - t.height) // 2))
        ImageDraw.Draw(tile).text((3, 3), f"{name} {status}", fill=colour[status])
        tiles.append(tile)
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * min(cols, len(tiles)), (tw + 18) * rows), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * (tw + 18)))
    sheet.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of your photos (sub-folders are fine)")
    ap.add_argument("--out", default="data/bengaluru")
    ap.add_argument("--min-sharpness", type=float, default=0.0,
                    help="flag photos below this sharpness for checking (0 = off; plain skies are naturally smooth)")
    ap.add_argument("--min-brightness", type=float, default=45.0, help="0-255; darker photos count as night")
    a = ap.parse_args()
    preprocess(a.src, a.out, a.min_sharpness, a.min_brightness)


if __name__ == "__main__":
    main()
