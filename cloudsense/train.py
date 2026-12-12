"""Module A - train the cloud-type classifier (MobileNetV2 by default; also used for the ViT in Module D).

    python -m cloudsense.train                          # everything from config.yaml
    python -m cloudsense.train --data data/CCSN --model vit --out runs/vit

Writes <out>/best.pt, history.csv, metrics.json, confusion_matrix.png and registers the model in runs/registry.json.
Loss: cross-entropy with class weights n / (k * n_c) from the TRAIN split (so rare classes count more).
Best epoch is picked on validation macro-F1; the test split is only touched once, at the end.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import load_config, pick  # noqa: E402
from .data import make_loaders  # noqa: E402
from .models import build_model, count_params, pick_device, save_checkpoint  # noqa: E402
from .registry import ModelRegistry  # noqa: E402


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def evaluate(model, loader, device, n_classes):
    y, p = predict_loader(model, loader, device)
    return {
        "acc": float((y == p).mean()),
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(n_classes), zero_division=0)),
        "y_true": y, "y_pred": p,
    }


def class_weights(counts):
    """n / (k * n_c); a class missing from train gets weight 0."""
    c = np.asarray(counts, dtype=np.float32)
    w = np.where(c > 0, c.sum() / (len(c) * np.maximum(c, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def plot_confusion(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(classes), 1 + 0.7 * len(classes)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_run(data, model="mobilenetv2", out="runs/cnn", epochs=15, batch_size=32, img_size=224, lr=3e-4,
              workers=0, seed=42, pretrained=True, val_frac=0.15, test_frac=0.15, device=None, group_split=True,
              dropout=0.3, class_weighted=True, label_smoothing=0.0, weight_decay=1e-2,
              role="classifier", registry_dir="runs"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)

    loaders, classes, sizes = make_loaders(data, img_size, batch_size, val_frac, test_frac, seed, workers, group_split)
    net, arch = build_model(model, len(classes), pretrained, img_size, dropout)
    net.to(dev)
    weights = class_weights(sizes["train_class_counts"]) if class_weighted else None
    print(f"{arch} | {count_params(net) / 1e6:.2f}M params | dropout {dropout} | device={dev} | classes={len(classes)} | "
          f"split train/val/test={sizes['train']}/{sizes['val']}/{sizes['test']}")
    if weights is not None:
        print("class weights:", {c: round(float(w), 2) for c, w in zip(classes, weights)})

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(dev), label_smoothing=label_smoothing)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history, best_f1, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        run_loss, n = 0.0, 0
        for x, y in tqdm(loaders["train"], desc=f"epoch {ep}/{epochs}", leave=False):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                loss = crit(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(y)
            n += len(y)
        sched.step()
        val = evaluate(net, loaders["val"], dev, len(classes))
        history.append({"epoch": ep, "train_loss": run_loss / max(n, 1), "val_acc": val["acc"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {ep:>2}: loss {history[-1]['train_loss']:.4f} | val acc {val['acc']:.3f} | val macroF1 {val['macro_f1']:.3f}")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    train_sec = time.time() - t0

    net.load_state_dict(best_state)
    save_checkpoint(out / "best.pt", net, arch, classes, img_size, dropout=dropout)
    test = evaluate(net, loaders["test"], dev, len(classes))
    cm = confusion_matrix(test["y_true"], test["y_pred"], labels=range(len(classes)))
    report = classification_report(test["y_true"], test["y_pred"], labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    metrics = {
        "arch": arch, "classes": classes, "split_sizes": sizes, "img_size": img_size, "epochs": epochs,
        "dropout": dropout, "class_weighted_loss": class_weighted, "pretrained": pretrained,
        "params_m": count_params(net) / 1e6, "train_seconds": train_sec, "best_val_macro_f1": best_f1,
        "test_acc": test["acc"], "test_macro_f1": test["macro_f1"],
        "confusion_matrix": cm.tolist(), "per_class": {c: report[c] for c in classes},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    plot_confusion(cm, classes, out / "confusion_matrix.png", f"{arch} - test acc {test['acc']:.3f}")
    print(f"TEST: acc {test['acc']:.3f} | macroF1 {test['macro_f1']:.3f} | saved to {out}")
    if role:
        ModelRegistry(registry_dir).register(role, out / "best.pt", {"test_acc": test["acc"], "test_macro_f1": test["macro_f1"]},
                                             arch=arch, data=str(data))
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data", help="folder with one sub-folder per cloud class")
    ap.add_argument("--model", help="mobilenetv2 | vit-small | vit-tiny | resnet18 | any timm name")
    ap.add_argument("--out", help="default: runs/<model>")
    ap.add_argument("--role", default=None, help="registry role (default: 'vit' for ViT models, else 'classifier')")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet weights")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--no-group-split", action="store_true", help="plain stratified split")
    ap.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d, c = cfg["data"], cfg["classifier"]
    model = pick(a.model, c["model"])
    role = a.role or ("vit" if "vit" in model else "classifier")
    train_run(pick(a.data, d["dir"]), model, a.out or f"{cfg['registry']['dir']}/{model}",
              pick(a.epochs, c["epochs"]), pick(a.batch_size, c["batch_size"]), pick(a.img_size, d["img_size"]),
              pick(a.lr, c["lr"]), pick(a.workers, d["workers"]), pick(a.seed, d["seed"]),
              c["pretrained"] and not a.no_pretrained, d["val_frac"], d["test_frac"], a.device,
              d["group_split"] and not a.no_group_split, pick(a.dropout, c["dropout"]),
              c["class_weighted_loss"] and not a.no_class_weights, c["label_smoothing"], c["weight_decay"],
              role, cfg["registry"]["dir"])


if __name__ == "__main__":
    main()
