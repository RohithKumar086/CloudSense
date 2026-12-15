"""Combine cross-validated fine-tuning runs (e.g. MobileNetV2 + ViT-Small) by averaging their class probabilities.

    python -m cloudsense.ensemble --runs runs/ft_mnv2_e10 runs/ft_vit_e6 --out runs/ensemble

Each run must come from cloudsense.finetune on the same photos with the same folds (same --seed), so every photo's
probabilities in every run come from models that never saw that photo's day. The runs are averaged with EQUAL
weights: picking weights by looking at these results would tune on the test photos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .train import plot_confusion


def ensemble(runs, out="runs/ensemble"):
    runs = [Path(r) for r in runs]
    probs = [pd.read_csv(r / "probs_after_cv.csv").set_index("name") for r in runs]
    meta = pd.read_csv(runs[0] / "per_photo.csv").set_index("name")
    classes = list(probs[0].columns)
    for r, p in zip(runs, probs):
        if list(p.columns) != classes or set(p.index) != set(meta.index):
            raise SystemExit(f"{r} does not match {runs[0]} (different classes or photos)")
        folds = pd.read_csv(r / "per_photo.csv").set_index("name")["fold"]
        if not folds.reindex(meta.index).equals(meta["fold"]):
            raise SystemExit(f"{r} used different folds from {runs[0]} - re-run with the same --seed")
    y = meta["label"].map(classes.index).to_numpy()
    avg = np.mean([p.reindex(meta.index).to_numpy() for p in probs], axis=0)
    pred = avg.argmax(1)

    def score(p):
        return {"acc": float((p == y).mean()),
                "macro_f1": float(f1_score(y, p, average="macro", labels=range(len(classes)), zero_division=0))}

    res = {"runs": [str(r) for r in runs], "n_photos": int(len(y)),
           "single": {str(r): score(p.reindex(meta.index).to_numpy().argmax(1)) for r, p in zip(runs, probs)},
           "ensemble": score(pred),
           "per_fold": {int(f): float((pred[meta["fold"].to_numpy() == f] == y[meta["fold"].to_numpy() == f]).mean())
                        for f in sorted(meta["fold"].unique())},
           "per_class_f1": dict(zip(classes, f1_score(y, pred, average=None, labels=range(len(classes)),
                                                      zero_division=0).round(3).tolist()))}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"name": meta.index, "label": meta["label"], "ensemble": [classes[i] for i in pred],
                  "confidence": avg.max(1).round(3), "fold": meta["fold"]}).to_csv(out / "per_photo.csv", index=False)
    plot_confusion(confusion_matrix(y, pred, labels=range(len(classes))), [c.split("-", 1)[-1] for c in classes],
                   out / "confusion.png", f"Ensemble (cross-validated) - acc {res['ensemble']['acc']:.3f}")
    for r, s in res["single"].items():
        print(f"{r:<28} acc {s['acc']:.3f}  macro-F1 {s['macro_f1']:.3f}")
    print(f"{'ENSEMBLE (equal weights)':<28} acc {res['ensemble']['acc']:.3f}  macro-F1 {res['ensemble']['macro_f1']:.3f}")
    print("per fold:", {k: round(v, 3) for k, v in res["per_fold"].items()})
    print("per class F1:", res["per_class_f1"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="runs/ensemble")
    a = ap.parse_args()
    ensemble(a.runs, a.out)


if __name__ == "__main__":
    main()
