"""Fine-tune Module A on your own labelled photos (the Bengaluru set), and measure it honestly.

    python -m cloudsense.finetune --own data/bengaluru

`--own` must contain images/ (from cloudsense.preprocess) and labels.csv with columns name, taken, label
(label = one of the 6 class folder names, or "exclude").

What it does:
 1. BEFORE: the current classifier (runs/registry.json) is tested on all your labelled photos.
 2. AFTER, k-fold cross-validation BY DAY: your photos are split into k groups of whole days. For each group, the
    classifier is fine-tuned on the other days and tested on this one, so every photo is tested exactly once by a model
    that never saw a photo from that day. Each fine-tune also replays some Cloud-ImVN training images, so the model
    does not forget the original data; that is checked on the Cloud-ImVN test split.
 3. FINAL: one model fine-tuned on all your photos -> runs/mobilenetv2_bengaluru/best.pt. It is registered as the app's
    classifier only if it does not lose more than 1 point on the Cloud-ImVN test split.

Writes runs/finetune/report.md, results.json, before/after confusion matrices, and per-photo predictions.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from .config import load_config
from .data import eval_tf, make_loaders, train_tf
from .models import load_checkpoint, pick_device, save_checkpoint
from .registry import ModelRegistry
from .train import class_weights, plot_confusion, predict_loader


class LabelledImages(Dataset):
    def __init__(self, paths, targets, tf):
        self.paths, self.targets, self.tf = list(paths), list(targets), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.targets[i]


@torch.no_grad()
def predict_probs(model, paths, size, dev, tta=False, batch_size=32):
    """Softmax probabilities per photo. tta=True averages the photo and its mirror image."""
    model.eval()
    loader = DataLoader(LabelledImages(paths, [0] * len(paths), eval_tf(size)), batch_size)
    out = []
    for x, _ in loader:
        x = x.to(dev)
        p = torch.softmax(model(x), 1)
        if tta:
            p = (p + torch.softmax(model(x.flip(-1)), 1)) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def scores(y, p, n):
    return {"acc": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro", labels=range(n), zero_division=0))}


def targets_of(ds):
    """Labels of a dataset, following nested Subsets down to the underlying ImageFolder / LabelledImages."""
    if isinstance(ds, Subset):
        parent = targets_of(ds.dataset)
        return np.asarray(parent)[np.asarray(ds.indices)]
    return np.asarray(ds.targets)


def finetune_once(base, train_sets, dev, epochs, lr, batch_size, n_classes, seed):
    torch.manual_seed(seed)
    model, ck = load_checkpoint(base, dev)
    ds = ConcatDataset(train_sets)
    targets = np.concatenate([targets_of(s) for s in train_sets])
    crit = nn.CrossEntropyLoss(weight=class_weights(np.bincount(targets, minlength=n_classes)).to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            crit(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        sched.step()
    return model.eval(), ck


def train_final(own, base, epochs=6, lr=1e-4, replay=5000, batch_size=32, seed=42, registry_dir="runs", device=None,
                config="config.yaml", final_dir=None, register=True, role=None):
    """Only the final model on ALL labelled own photos (use after the cross-validation has been reported)."""
    dev = pick_device(device)
    reg = ModelRegistry(registry_dir)
    _, ck = load_checkpoint(base, "cpu")
    classes, size = ck["classes"], ck["img_size"]
    cfg_data = load_config(config)["data"]
    lab = pd.read_csv(Path(own) / "labels.csv", dtype=str)
    lab = lab[lab["label"].isin(classes)].reset_index(drop=True)
    paths = [Path(own) / "images" / f"{n}.jpg" for n in lab["name"]]
    y = np.array([classes.index(c) for c in lab["label"]])
    loaders, _, _ = make_loaders(cfg_data["dir"], size, batch_size, cfg_data["val_frac"], cfg_data["test_frac"],
                                 cfg_data["seed"], 0, cfg_data["group_split"])
    train_aug = Subset(type(loaders["train"].dataset.dataset)(cfg_data["dir"], transform=train_tf(size)),
                       loaders["train"].dataset.indices)
    rng = np.random.default_rng(seed)
    replay_set = Subset(train_aug, rng.choice(len(train_aug), min(replay, len(train_aug)), replace=False))
    base_model, _ = load_checkpoint(base, dev)
    yi, pi = predict_loader(base_model, loaders["test"], dev)
    before = scores(yi, pi, len(classes))
    t0 = time.time()
    model, _ = finetune_once(base, [LabelledImages(paths, y, train_tf(size)), replay_set], dev, epochs, lr, batch_size,
                             len(classes), seed)
    yi, pi = predict_loader(model, loaders["test"], dev)
    after = scores(yi, pi, len(classes))
    fdir = Path(final_dir or Path(registry_dir) / f"{ck['arch'].split('_')[0]}_bengaluru")
    fdir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(fdir / "best.pt", model, ck["arch"], classes, size, dropout=ck.get("dropout", 0.0))
    keep = register and after["acc"] >= before["acc"] - 0.01
    print(f"final model on {len(y)} own photos, {epochs} epochs, {(time.time() - t0) / 60:.0f} min | Cloud-ImVN test acc "
          f"{before['acc']:.3f} -> {after['acc']:.3f} | saved {fdir / 'best.pt'} | {'registered' if keep else 'NOT registered'}")
    if keep:
        reg.register(role or ("vit" if "vit" in ck["arch"] else "classifier"), fdir / "best.pt",
                     {"test_acc": after["acc"], "test_macro_f1": after["macro_f1"]}, arch=ck["arch"],
                     data=f"{cfg_data['dir']} + {own}")
    return after


def run(own, base=None, imvn=None, folds=5, epochs=6, lr=1e-4, replay=5000, batch_size=32, seed=42, out="runs/finetune",
        registry_dir="runs", device=None, config="config.yaml", tta=False, final=True, final_dir=None, register=True):
    dev = pick_device(device)
    reg = ModelRegistry(registry_dir)
    base = base or reg.get("classifier")
    _, ck = load_checkpoint(base, "cpu")
    classes, size = ck["classes"], ck["img_size"]
    cfg_data = load_config(config)["data"]
    imvn = imvn or cfg_data["dir"]

    own = Path(own)
    lab = pd.read_csv(own / "labels.csv", dtype=str)
    lab = lab[lab["label"].isin(classes)].reset_index(drop=True)
    bad = set(pd.read_csv(own / "labels.csv", dtype=str)["label"]) - set(classes) - {"exclude"}
    if bad:
        print(f"[warn] ignoring unknown labels {bad}; use one of {classes} or 'exclude'")
    paths = [own / "images" / f"{n}.jpg" for n in lab["name"]]
    y = np.array([classes.index(c) for c in lab["label"]])
    days = lab["taken"].str[:10].to_numpy()
    print(f"{len(y)} labelled photos from {len(set(days))} days | per class: "
          f"{dict(zip(classes, np.bincount(y, minlength=len(classes)).tolist()))}")

    # Cloud-ImVN: the SAME split as the original training run; replay comes from its train part only
    loaders, imvn_classes, _ = make_loaders(imvn, size, batch_size, cfg_data["val_frac"], cfg_data["test_frac"],
                                            cfg_data["seed"], 0, cfg_data["group_split"])
    assert list(imvn_classes) == list(classes), "class names differ between the checkpoint and the dataset"
    imvn_train_aug = Subset(type(loaders["train"].dataset.dataset)(imvn, transform=train_tf(size)),
                            loaders["train"].dataset.indices)
    rng = np.random.default_rng(seed)
    replay_set = Subset(imvn_train_aug, rng.choice(len(imvn_train_aug), min(replay, len(imvn_train_aug)), replace=False))
    imvn_test = loaders["test"]

    base_model, _ = load_checkpoint(base, dev)
    prob_before = predict_probs(base_model, paths, size, dev, tta)
    p_before = prob_before.argmax(1)
    yi, pi = predict_loader(base_model, imvn_test, dev)
    before = {"own": scores(y, p_before, len(classes)), "cloud_imvn_test": scores(yi, pi, len(classes))}
    print(f"BEFORE  own photos acc {before['own']['acc']:.3f} macroF1 {before['own']['macro_f1']:.3f} | "
          f"Cloud-ImVN test acc {before['cloud_imvn_test']['acc']:.3f}")

    prob_after = np.zeros((len(y), len(classes)), dtype=np.float32)
    p_after = np.full(len(y), -1)
    fold_of = np.full(len(y), -1)
    imvn_after = []
    t0 = time.time()
    k = min(folds, len(set(days)))
    for f, (tr, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(paths, y, days)):
        model, _ = finetune_once(base, [LabelledImages([paths[i] for i in tr], y[tr], train_tf(size)), replay_set],
                                 dev, epochs, lr, batch_size, len(classes), seed + f)
        prob_after[te] = predict_probs(model, [paths[i] for i in te], size, dev, tta)
        p = prob_after[te].argmax(1)
        p_after[te], fold_of[te] = p, f
        yi, pi = predict_loader(model, imvn_test, dev)
        imvn_after.append(scores(yi, pi, len(classes)))
        print(f"fold {f + 1}/{k}: {len(tr)} train / {len(te)} test photos ({len(set(days[te]))} days) | "
              f"fold acc {(p == y[te]).mean():.3f} | Cloud-ImVN test acc {imvn_after[-1]['acc']:.3f} | "
              f"{(time.time() - t0) / 60:.1f} min")
    after = {"own": scores(y, p_after, len(classes)),
             "cloud_imvn_test": {m: float(np.mean([d[m] for d in imvn_after])) for m in ("acc", "macro_f1")}}

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    short = [c.split("-", 1)[-1] for c in classes]
    plot_confusion(confusion_matrix(y, p_before, labels=range(len(classes))), short, out / "confusion_before.png",
                   f"Before fine-tuning - own photos acc {before['own']['acc']:.3f}")
    plot_confusion(confusion_matrix(y, p_after, labels=range(len(classes))), short, out / "confusion_after.png",
                   f"After fine-tuning ({k}-fold by day) - acc {after['own']['acc']:.3f}")
    pd.DataFrame({"name": lab["name"], "taken": lab["taken"], "label": lab["label"],
                  "before": [classes[i] for i in p_before], "after_cv": [classes[i] for i in p_after],
                  "fold": fold_of + 1}).to_csv(out / "per_photo.csv", index=False)
    # class probabilities (cross-validated) - lets runs of different models be averaged into an ensemble
    probs = pd.DataFrame(prob_after, columns=classes)
    probs.insert(0, "name", lab["name"])
    probs.to_csv(out / "probs_after_cv.csv", index=False)
    f1b = f1_score(y, p_before, average=None, labels=range(len(classes)), zero_division=0)
    f1a = f1_score(y, p_after, average=None, labels=range(len(classes)), zero_division=0)
    per_class = pd.DataFrame({"photos": np.bincount(y, minlength=len(classes)), "F1 before": f1b.round(2),
                              "F1 after": f1a.round(2)}, index=classes)

    # final model on all own photos
    final_imvn, keep, fdir = None, False, None
    if final:
        final_model, _ = finetune_once(base, [LabelledImages(paths, y, train_tf(size)), replay_set], dev, epochs, lr,
                                       batch_size, len(classes), seed)
        yi, pi = predict_loader(final_model, imvn_test, dev)
        final_imvn = scores(yi, pi, len(classes))
        fdir = Path(final_dir or Path(registry_dir) / f"{ck['arch'].split('_')[0]}_bengaluru")
        fdir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(fdir / "best.pt", final_model, ck["arch"], classes, size, dropout=ck.get("dropout", 0.0))
        keep = register and final_imvn["acc"] >= before["cloud_imvn_test"]["acc"] - 0.01
        if keep:
            role = "vit" if "vit" in ck["arch"] else "classifier"
            reg.register(role, fdir / "best.pt",
                         {"test_acc": final_imvn["acc"], "test_macro_f1": final_imvn["macro_f1"],
                          "own_cv_acc": after["own"]["acc"]}, arch=ck["arch"], data=f"{imvn} + {own}")
    results = {"base": str(base), "arch": ck["arch"], "tta": tta, "n_photos": int(len(y)), "n_days": int(len(set(days))),
               "folds": k, "epochs": epochs, "lr": lr, "replay": replay, "before": before, "after_cv": after, "final_model_cloud_imvn_test": final_imvn,
               "final_registered": bool(keep), "per_class": per_class.reset_index().to_dict("records")}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    md = [f"# Fine-tuning on own photos ({len(y)} photos, {len(set(days))} days, {k}-fold by day)\n",
          "| | own photos acc | own photos macro-F1 | Cloud-ImVN test acc |", "|---|---|---|---|",
          f"| before (trained on Cloud-ImVN only) | {before['own']['acc']:.3f} | {before['own']['macro_f1']:.3f} | {before['cloud_imvn_test']['acc']:.3f} |",
          f"| after fine-tuning (cross-validated) | {after['own']['acc']:.3f} | {after['own']['macro_f1']:.3f} | {after['cloud_imvn_test']['acc']:.3f} (mean of folds) |",
          f"| final model (all own photos) | - | - | {final_imvn['acc']:.3f} |" if final_imvn else "", "",
          "## Per class", "", "| class | photos | F1 before | F1 after |", "|---|---|---|---|"]
    md += [f"| {c} | {r['photos']} | {r['F1 before']:.2f} | {r['F1 after']:.2f} |" for c, r in per_class.iterrows()]
    if final:
        md += ["", f"Final model {'registered' if keep else 'NOT registered'}: {fdir / 'best.pt'}"]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--own", required=True, help="folder with images/ and labels.csv")
    ap.add_argument("--base", default=None, help="classifier to start from (default: registered)")
    ap.add_argument("--imvn", default=None, help="Cloud-ImVN folder (default: data.dir in config.yaml)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--replay", type=int, default=5000,
                    help="Cloud-ImVN training images mixed into each fine-tune (default: all of them; 300 forgets more)")
    ap.add_argument("--out", default=None, help="default: <registry dir>/finetune")
    ap.add_argument("--tta", action="store_true", help="average each prediction over the photo and its mirror image")
    ap.add_argument("--no-final", action="store_true", help="only the cross-validation, no final model")
    ap.add_argument("--final-dir", default=None, help="where to save the final model (default: runs/<arch>_bengaluru)")
    ap.add_argument("--no-register", action="store_true", help="do not register the final model")
    ap.add_argument("--final-only", action="store_true", help="skip the cross-validation; only train the final model")
    a = ap.parse_args()
    reg_dir = load_config(a.config)["registry"]["dir"]
    if a.final_only:
        base = a.base or ModelRegistry(reg_dir).get("classifier")
        train_final(a.own, base, a.epochs, a.lr, a.replay, registry_dir=reg_dir, config=a.config,
                    final_dir=a.final_dir, register=not a.no_register)
        return
    run(a.own, a.base, a.imvn, a.folds, a.epochs, a.lr, a.replay, out=a.out or f"{reg_dir}/finetune",
        registry_dir=reg_dir, config=a.config, tta=a.tta, final=not a.no_final, final_dir=a.final_dir,
        register=not a.no_register)


if __name__ == "__main__":
    main()
