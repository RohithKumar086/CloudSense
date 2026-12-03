"""Train the cloud-type classifier.

    python -m cloudsense.train --data data/CCSN --model cnn --epochs 15 --out runs/cnn
    python -m cloudsense.train --data data/CCSN --model vit --epochs 15 --out runs/vit

Writes <out>/best.pt, history.json, metrics.json, confusion_matrix.png.
Best epoch is picked on validation macro-F1; the test split is only touched once, at the end.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import make_loaders  # noqa: E402
from .models import build_model, count_params, pick_device, save_checkpoint  # noqa: E402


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


def train_run(data, model="cnn", out="runs/cnn", epochs=15, batch_size=32, img_size=224, lr=3e-4,
              workers=0, seed=42, pretrained=True, val_frac=0.15, test_frac=0.15, device=None, group_split=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)

    loaders, classes, sizes = make_loaders(data, img_size, batch_size, val_frac, test_frac, seed, workers, group_split)
    net, arch = build_model(model, len(classes), pretrained, img_size)
    net.to(dev)
    print(f"{arch} | {count_params(net) / 1e6:.2f}M params | device={dev} | classes={len(classes)} | split={sizes}")

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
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
    save_checkpoint(out / "best.pt", net, arch, classes, img_size)
    test = evaluate(net, loaders["test"], dev, len(classes))
    cm = confusion_matrix(test["y_true"], test["y_pred"], labels=range(len(classes)))
    report = classification_report(test["y_true"], test["y_pred"], labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    metrics = {
        "arch": arch, "classes": classes, "split_sizes": sizes, "img_size": img_size, "epochs": epochs,
        "params_m": count_params(net) / 1e6, "train_seconds": train_sec, "best_val_macro_f1": best_f1,
        "test_acc": test["acc"], "test_macro_f1": test["macro_f1"],
        "confusion_matrix": cm.tolist(), "per_class": {c: report[c] for c in classes},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    plot_confusion(cm, classes, out / "confusion_matrix.png", f"{arch} - test acc {test['acc']:.3f}")
    print(f"TEST: acc {test['acc']:.3f} | macroF1 {test['macro_f1']:.3f} | saved to {out}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with one sub-folder per cloud class")
    ap.add_argument("--model", default="cnn", help="cnn | effnet | vit | vit-small | any timm name")
    ap.add_argument("--out", default=None, help="default: runs/<model>")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0, help="keep 0 on Windows unless you know you need more")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet weights")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    ap.add_argument("--group-split", action="store_true",
                    help="keep near-duplicate images (same photo, different crop/colour) in the same split - use for web-scraped sets like SWIMCAT-ext")
    a = ap.parse_args()
    train_run(a.data, a.model, a.out or f"runs/{a.model}", a.epochs, a.batch_size, a.img_size, a.lr,
              a.workers, a.seed, not a.no_pretrained, a.val_frac, a.test_frac, a.device, a.group_split)


if __name__ == "__main__":
    main()
