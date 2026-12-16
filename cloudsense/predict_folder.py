"""Predict the cloud type of every photo in a folder and write a CSV (e.g. a Kaggle submission).

    python -m cloudsense.predict_folder --images test --ckpt runs_ccsn/mobilenetv2/best.pt runs_ccsn/vit-small/best.pt \\
        --template submission.csv --out submission.csv

--ckpt takes one checkpoint or several; several are averaged (an ensemble). --tta also averages each photo with its
mirror image. With --template, rows come out in the template's order and with its column names (first column = file
name without extension, second = class). Without it, every image in the folder is listed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .inference import Preprocessor, TypeClassifier

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def predict_folder(images, ckpts, tta=True, template=None, out="predictions.csv", short_names=True):
    images = Path(images)
    members = [TypeClassifier(c) for c in ckpts]
    classes = members[0].classes
    if any(m.classes != classes for m in members):
        raise SystemExit("the checkpoints have different classes")
    if template:
        tpl = pd.read_csv(template, dtype=str)
        id_col, cls_col = tpl.columns[:2]
        by_stem = {p.stem: p for p in images.iterdir() if p.suffix.lower() in IMG_EXT}
        missing = [i for i in tpl[id_col] if i not in by_stem]
        if missing:
            raise SystemExit(f"{len(missing)} ids in the template have no image, e.g. {missing[:3]}")
        files = [by_stem[i] for i in tpl[id_col]]
    else:
        id_col, cls_col = "image", "class"
        files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    probs = []
    for f in files:
        img = Image.open(f).convert("RGB")
        probs.append(np.mean([m.classify(Preprocessor.to_tensor(img, m.img_size), tta)[0] for m in members], axis=0))
    probs = np.array(probs)
    names = [c.split("-", 1)[-1] if short_names else c for c in classes]
    df = pd.DataFrame({id_col: [f.stem for f in files], cls_col: [names[i] for i in probs.argmax(1)]})
    df.to_csv(out, index=False)
    full = pd.DataFrame(probs.round(4), columns=names)
    full.insert(0, id_col, df[id_col])
    full.to_csv(Path(out).with_name(Path(out).stem + "_probs.csv"), index=False)
    print(f"{len(df)} photos -> {out}  ({'ensemble of ' + str(len(members)) if len(members) > 1 else members[0].arch}"
          f"{', TTA' if tta else ''})")
    try:
        print(df[cls_col].value_counts().to_string())
    except BrokenPipeError:  # output piped into e.g. `head`
        pass
    return df, probs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--template", default=None, help="CSV whose first column lists the image ids, e.g. submission.csv")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--no-tta", action="store_true")
    a = ap.parse_args()
    predict_folder(a.images, a.ckpt, not a.no_tta, a.template, a.out)


if __name__ == "__main__":
    main()
