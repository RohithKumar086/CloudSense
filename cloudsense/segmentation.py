"""Module B - U-Net cloud segmentation -> cloud coverage %.

Input 3 x 256 x 256, 4 down blocks + 4 up blocks with skip connections, 1-channel output (cloud probability).
Loss = BCE + Dice (weights in config.yaml). Coverage % = cloud pixels / sky pixels of the predicted mask.

Data layout (SWIMSEG): <dir>/images/0001.png and <dir>/GTmaps/0001_GT.png, white = cloud.

    python -m cloudsense.segmentation train                         # uses config.yaml -> segmentation
    python -m cloudsense.segmentation train --data data/SWIMSEG --epochs 40
    python -m cloudsense.segmentation predict photo.jpg --ckpt runs/unet/best.pt --out-dir outputs

Writes runs/unet/best.pt, history.csv, metrics.json, examples.png and registers role 'segmenter'.
Test metrics: IoU, Dice, pixel accuracy and coverage error in percentage points.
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import load_config, pick  # noqa: E402
from .coverage import _find_mask, load_rgb, overlay, to_oktas  # noqa: E402
from .data import MEAN, STD  # noqa: E402
from .models import count_params, pick_device  # noqa: E402
from .registry import ModelRegistry  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------- model ----------------
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """depth=4, base=32: encoder 32-64-128-256, bottleneck 512, decoder 256-128-64-32."""

    def __init__(self, in_ch=3, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.downs = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.downs.append(DoubleConv(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chs[-1], chs[-1] * 2)
        self.ups, self.up_convs = nn.ModuleList(), nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.ups.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.up_convs.append(DoubleConv(ch * 2, ch))
            c = ch
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = conv(torch.cat([skip, x], 1))
        return self.head(x)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.w = bce_weight

    def forward(self, logits, target):
        return self.w * F.binary_cross_entropy_with_logits(logits, target) + (1 - self.w) * dice_loss(logits, target)


# ---------------- data ----------------
def find_pairs(data_dir, invert=False):
    data_dir = Path(data_dir)
    img_dir = data_dir / "images" if (data_dir / "images").is_dir() else data_dir
    mask_dir = next((data_dir / d for d in ("GTmaps", "masks", "gt", "GT") if (data_dir / d).is_dir()), None)
    if mask_dir is None:
        raise SystemExit(f"no mask folder (GTmaps/ or masks/) in {data_dir}")
    pairs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            m = _find_mask(mask_dir, p.stem)
            if m is not None:
                pairs.append((p, m))
    if not pairs:
        raise SystemExit(f"no image/mask pairs found in {img_dir} + {mask_dir}")
    return pairs


def _to_tensor(img, size):
    x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class SegDataset(Dataset):
    """Images and masks are resized once and kept in memory (1,000 images at 256 px is about 200 MB)."""

    def __init__(self, pairs, size=256, train=False, invert=False):
        self.size, self.train = size, train
        self.x = [_to_tensor(Image.open(ip), size) for ip, _ in pairs]
        self.y = []
        for _, mp in pairs:
            m = np.asarray(Image.open(mp).convert("L").resize((size, size), Image.NEAREST)) > 127
            self.y.append(torch.from_numpy((~m if invert else m).astype(np.float32))[None])

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.train:
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            x = x * (0.85 + 0.3 * torch.rand(1))  # brightness jitter (image only)
        return x, y


# ---------------- train / evaluate ----------------
@torch.no_grad()
def seg_metrics(model, loader, device, thr=0.5):
    model.eval()
    inter = union = dice_n = dice_d = correct = total = 0.0
    cov_err = []
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(device))) >= thr).float().cpu()
        inter += (p * y).sum().item()
        union += ((p + y) > 0).float().sum().item()
        dice_n += 2 * (p * y).sum().item()
        dice_d += (p.sum() + y.sum()).item()
        correct += (p == y).float().sum().item()
        total += y.numel()
        cov_err += (p.flatten(1).mean(1) - y.flatten(1).mean(1)).tolist()
    e = np.array(cov_err)
    return {"iou": inter / max(union, 1), "dice": dice_n / max(dice_d, 1), "pixel_acc": correct / max(total, 1),
            "coverage_mae_pp": float(100 * np.abs(e).mean()), "coverage_bias_pp": float(100 * e.mean())}


def split_groups(pairs, data_dir, group_by="date"):
    """One group id per image. SWIMSEG's metadata.csv gives the date/time of each shot; many images are crops of the
    same sky at the same moment, so a random split would leak. group_by: date | timestamp | none."""
    meta = Path(data_dir) / "metadata.csv"
    if group_by == "none" or not meta.exists():
        return np.arange(len(pairs)), "random (no metadata.csv)" if group_by != "none" else "random"
    m = pd.read_csv(meta, dtype=str)
    m["key"] = m["Date"] + (m["Time"] if group_by == "timestamp" else "")
    num = {r.Number.zfill(4): r.key for r in m.itertuples()}
    groups = [num.get(Path(ip).stem.zfill(4), Path(ip).stem) for ip, _ in pairs]
    return np.array(groups), f"grouped by {group_by} ({len(set(groups))} groups)"


def _group_split(groups, val_frac, test_frac, seed):
    """Whole groups go to test, then val, until each reaches its share of images; the rest is train."""
    uniq = np.array(sorted(set(groups)))
    np.random.default_rng(seed).shuffle(uniq)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    n, te, va, tr = len(groups), [], [], []
    for g in uniq:
        if sum(sizes[x] for x in te) < test_frac * n:
            te.append(g)
        elif sum(sizes[x] for x in va) < val_frac * n:
            va.append(g)
        else:
            tr.append(g)
    pick = lambda gs: np.where(np.isin(groups, gs))[0]  # noqa: E731
    return pick(tr), pick(va), pick(te)


def train_unet(data, out="runs/unet", img_size=256, base=32, depth=4, bce_weight=0.5, epochs=40, batch_size=8,
               lr=1e-3, val_frac=0.15, test_frac=0.15, seed=42, invert=False, device=None, registry_dir="runs",
               group_by="date"):
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    pairs = find_pairs(data)
    groups, how = split_groups(pairs, data, group_by)
    tr, va, te = _group_split(groups, val_frac, test_frac, seed)
    print(f"split {how}: train/val/test = {len(tr)}/{len(va)}/{len(te)} images; "
          f"test groups {sorted(map(str, set(groups[te])))}")
    sel = lambda ix: [pairs[i] for i in ix]  # noqa: E731
    loaders = {
        "train": DataLoader(SegDataset(sel(tr), img_size, True, invert), batch_size, shuffle=True),
        "val": DataLoader(SegDataset(sel(va), img_size, False, invert), batch_size),
        "test": DataLoader(SegDataset(sel(te), img_size, False, invert), batch_size),
    }
    net = UNet(3, base, depth).to(dev)
    print(f"U-Net depth {depth}, base {base} | {count_params(net) / 1e6:.2f}M params | input 3x{img_size}x{img_size} | "
          f"device={dev} | train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    crit = BCEDiceLoss(bce_weight)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(net(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()
        m = seg_metrics(net, loaders["val"], dev)
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), **{f"val_{k}": v for k, v in m.items()}})
        print(f"epoch {ep:>2}: loss {tot / max(n, 1):.4f} | val IoU {m['iou']:.3f} | Dice {m['dice']:.3f} | "
              f"coverage MAE {m['coverage_mae_pp']:.1f} pp")
        if m["iou"] > best:
            best, best_state = m["iou"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    meta = {"img_size": img_size, "base": base, "depth": depth, "threshold": 0.5, "invert": invert}
    torch.save({"state_dict": net.state_dict(), "meta": meta}, out / "best.pt")
    test = seg_metrics(net, loaders["test"], dev)
    metrics = {**meta, "train_seconds": time.time() - t0, "best_val_iou": best, "epochs": epochs, "split": how,
               "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
               "test_groups": sorted(map(str, set(groups[te]))), "test": test}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    _examples(net, sel(te)[:4], img_size, dev, invert, out / "examples.png")
    print(f"TEST: IoU {test['iou']:.3f} | Dice {test['dice']:.3f} | pixel acc {test['pixel_acc']:.3f} | "
          f"coverage MAE {test['coverage_mae_pp']:.1f} pp (bias {test['coverage_bias_pp']:+.1f}) | saved to {out}")
    ModelRegistry(registry_dir).register("segmenter", out / "best.pt",
                                         {"test_iou": test["iou"], "test_dice": test["dice"],
                                          "coverage_mae_pp": test["coverage_mae_pp"]}, arch="unet", data=str(data))
    return metrics


@torch.no_grad()
def _examples(net, pairs, size, dev, invert, path):
    if not pairs:
        return
    net.eval()
    fig, ax = plt.subplots(len(pairs), 3, figsize=(7.5, 2.5 * len(pairs)), squeeze=False)
    for r, (ip, mp) in enumerate(pairs):
        img = Image.open(ip).convert("RGB").resize((size, size))
        gt = np.asarray(Image.open(mp).convert("L").resize((size, size), Image.NEAREST)) > 127
        gt = ~gt if invert else gt
        pr = torch.sigmoid(net(_to_tensor(img, size)[None].to(dev)))[0, 0].cpu().numpy() > 0.5
        for c, (im, t) in enumerate([(img, "photo"), (gt, f"truth {100 * gt.mean():.0f}%"), (pr, f"U-Net {100 * pr.mean():.0f}%")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(t, fontsize=9)
            ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------- inference ----------------
class Segmenter:
    """Loads a trained U-Net; predict_mask(rgb uint8 HxWx3) -> bool HxW cloud mask at the same size."""

    def __init__(self, ckpt, device=None):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.meta = ck["meta"]
        self.device = pick_device(device)
        self.model = UNet(3, self.meta["base"], self.meta["depth"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.threshold = self.meta.get("threshold", 0.5)

    @torch.no_grad()
    def predict_prob(self, rgb):
        x = _to_tensor(Image.fromarray(rgb), self.meta["img_size"])[None].to(self.device)
        p = torch.sigmoid(self.model(x))
        p = F.interpolate(p, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return p[0, 0].cpu().numpy()

    def predict_mask(self, rgb):
        return self.predict_prob(rgb) >= self.threshold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data")
    t.add_argument("--out", default=None)
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--img-size", type=int)
    t.add_argument("--lr", type=float)
    t.add_argument("--invert", action="store_true", help="masks where black = cloud")
    t.add_argument("--group-by", choices=["date", "timestamp", "none"], default=None)
    t.add_argument("--device", default=None)
    p = sub.add_parser("predict")
    p.add_argument("images", nargs="+")
    p.add_argument("--ckpt", default="runs/unet/best.pt")
    p.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    s = cfg["segmentation"]
    if a.cmd == "train":
        train_unet(pick(a.data, s["data_dir"]), a.out or f"{cfg['registry']['dir']}/unet", pick(a.img_size, s["img_size"]),
                   s["base_channels"], s["depth"], s["bce_weight"], pick(a.epochs, s["epochs"]),
                   pick(a.batch_size, s["batch_size"]), pick(a.lr, s["lr"]), s["val_frac"], s["test_frac"],
                   cfg["data"]["seed"], a.invert, a.device, cfg["registry"]["dir"], pick(a.group_by, s["group_by"]))
    else:
        seg = Segmenter(a.ckpt)
        for path in a.images:
            rgb = load_rgb(path)
            m = seg.predict_mask(rgb)
            print(f"{path}: {100 * m.mean():.1f}% cloud ({to_oktas(m.mean())}/8 oktas)")
            if a.out_dir:
                Path(a.out_dir).mkdir(parents=True, exist_ok=True)
                overlay(rgb, m).save(Path(a.out_dir) / f"{Path(path).stem}_unet.png")


if __name__ == "__main__":
    main()
