"""Module D - CNN (MobileNetV2) vs Vision Transformer (ViT-Small/16) on the SAME split, with an honest read-out.

    python -m cloudsense.compare                                   # models + data from config.yaml
    python -m cloudsense.compare --data data/CCSN --models mobilenetv2 vit-small --epochs 15

Trains each model (skips ones already in runs/<name>/best.pt unless --retrain), then evaluates all on the identical
test images and writes runs/compare/comparison.md, comparison.csv, comparison.png.

Reading the result: with a few hundred test images, a 1-3 point gap is inside the noise. The report gives a 95%
bootstrap interval per model and, for two models, a McNemar test on the images where they disagree.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import load_config, pick  # noqa: E402
from .data import make_loaders  # noqa: E402
from .models import count_params, load_checkpoint, pick_device  # noqa: E402
from .train import predict_loader, train_run  # noqa: E402


def bootstrap_ci(correct, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    accs = correct[rng.integers(0, len(correct), (n, len(correct)))].mean(1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def cpu_latency_ms(model, img_size, reps=20):
    model = model.to("cpu").eval()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
    return (time.perf_counter() - t) / reps * 1000


def compare(data, models=("mobilenetv2", "vit-small"), runs="runs", epochs=15, retrain=False, batch_size=32,
            img_size=224, lr=3e-4, workers=0, seed=42, pretrained=True, val_frac=0.15, test_frac=0.15, device=None,
            group_split=True, dropout=0.3, class_weighted=True, label_smoothing=0.0, weight_decay=1e-2):
    runs = Path(runs)
    dev = pick_device(device)
    rows, preds, y_ref, classes = [], {}, None, None
    for name in models:
        out = runs / name
        if retrain or not (out / "best.pt").exists():
            train_run(data, name, out, epochs, batch_size, img_size, lr, workers, seed, pretrained, val_frac,
                      test_frac, device, group_split, dropout, class_weighted, label_smoothing, weight_decay,
                      role="vit" if "vit" in name else "classifier", registry_dir=str(runs))
        model, ck = load_checkpoint(out / "best.pt", dev)
        loaders, classes, _ = make_loaders(data, ck["img_size"], batch_size, val_frac, test_frac, seed, workers, group_split)
        y, p = predict_loader(model, loaders["test"], dev)
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y_ref, y):
            raise SystemExit("Test splits differ between models - use the same --seed/--val-frac/--test-frac.")
        correct = (y == p).astype(float)
        lo, hi = bootstrap_ci(correct)
        m_path = out / "metrics.json"
        train_min = float("nan")
        if m_path.exists():
            train_min = json.loads(m_path.read_text()).get("train_seconds", float("nan")) / 60
        preds[name] = p
        rows.append({
            "model": ck["arch"], "name": name, "acc": correct.mean(), "ci_lo": lo, "ci_hi": hi,
            "macro_f1": f1_score(y, p, average="macro", labels=range(len(classes)), zero_division=0),
            "params_m": count_params(model) / 1e6, "size_mb": (out / "best.pt").stat().st_size / 1e6,
            "cpu_ms": cpu_latency_ms(model, ck["img_size"]), "train_min": train_min,
            "per_class_f1": f1_score(y, p, average=None, labels=range(len(classes)), zero_division=0),
        })

    cmp_dir = runs / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{"model": r["model"], "test_acc": r["acc"], "ci95_lo": r["ci_lo"], "ci95_hi": r["ci_hi"],
                           "macro_f1": r["macro_f1"], "params_M": r["params_m"], "size_MB": r["size_mb"],
                           "cpu_ms_per_img": r["cpu_ms"], "train_min": r["train_min"]} for r in rows])
    table.round(4).to_csv(cmp_dir / "comparison.csv", index=False)
    pd.DataFrame({r["model"]: r["per_class_f1"] for r in rows}, index=classes).round(4).to_csv(cmp_dir / "per_class_f1.csv")

    md = [f"# CNN vs ViT - {len(y_ref)} test images, {len(classes)} classes\n",
          "| model | test acc (95% CI) | macro-F1 | params | file | CPU ms/img | train min |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['acc']:.3f} ({r['ci_lo']:.3f}-{r['ci_hi']:.3f}) | {r['macro_f1']:.3f} | "
                  f"{r['params_m']:.1f}M | {r['size_mb']:.0f} MB | {r['cpu_ms']:.0f} | {r['train_min']:.1f} |")
    md += ["", "## Per-class F1", "", "| class | " + " | ".join(r["model"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for i, c in enumerate(classes):
        md.append(f"| {c} | " + " | ".join(f"{r['per_class_f1'][i]:.2f}" for r in rows) + " |")
    if len(rows) == 2:
        from scipy.stats import binomtest
        a, b = (preds[r["name"]] == y_ref for r in rows)
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        pval = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        md += ["", "## Is the gap real?", "",
               f"{rows[0]['model']} alone right on {only_a} images, {rows[1]['model']} alone right on {only_b} (McNemar exact p = {pval:.3f}). "
               + ("The difference is **not** statistically distinguishable from chance at this test size - report it as 'comparable', not 'X wins'."
                  if pval >= 0.05 else "The difference is unlikely to be chance at this test size.")]
    (cmp_dir / "comparison.md").write_text("\n".join(md) + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(rows))
    ax[0].bar(x - 0.18, [r["acc"] for r in rows], 0.36, label="accuracy",
              yerr=[[r["acc"] - r["ci_lo"] for r in rows], [r["ci_hi"] - r["acc"] for r in rows]], capsize=4)
    ax[0].bar(x + 0.18, [r["macro_f1"] for r in rows], 0.36, label="macro-F1")
    ax[0].set_xticks(x, [r["model"] for r in rows])
    ax[0].set_ylim(0, 1.2)
    ax[0].legend(loc="upper left", ncol=2)
    ax[0].set_title("Test performance (bars: 95% bootstrap CI)")
    cx = np.arange(len(classes))
    for k, r in enumerate(rows):
        ax[1].bar(cx + (k - (len(rows) - 1) / 2) * 0.8 / len(rows), r["per_class_f1"], 0.8 / len(rows), label=r["model"])
    ax[1].set_xticks(cx, classes, rotation=45, ha="right")
    ax[1].set_ylim(0, 1.2)
    ax[1].legend(loc="upper left", ncol=2)
    ax[1].set_title("Per-class F1")
    fig.tight_layout()
    fig.savefig(cmp_dir / "comparison.png", dpi=140)
    plt.close(fig)
    print("\n".join(md))
    print(f"\nsaved to {cmp_dir}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data")
    ap.add_argument("--models", nargs="+", default=None, help="default: classifier.model and vit.model from config")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-group-split", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    d, c = cfg["data"], cfg["classifier"]
    compare(pick(a.data, d["dir"]), a.models or [c["model"], cfg["vit"]["model"]], pick(a.runs, cfg["registry"]["dir"]),
            pick(a.epochs, c["epochs"]), a.retrain, pick(a.batch_size, c["batch_size"]), pick(a.img_size, d["img_size"]),
            pick(a.lr, c["lr"]), pick(a.workers, d["workers"]), pick(a.seed, d["seed"]),
            c["pretrained"] and not a.no_pretrained, d["val_frac"], d["test_frac"], a.device,
            d["group_split"] and not a.no_group_split, c["dropout"], c["class_weighted_loss"], c["label_smoothing"],
            c["weight_decay"])


if __name__ == "__main__":
    main()
