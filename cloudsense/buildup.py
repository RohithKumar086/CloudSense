"""Module C - time-lapse build-up check with an LSTM.

Per frame, a 1281-d feature vector = MobileNetV2 embedding (1280-d, from the trained Module A classifier)
+ cloud coverage (1 number, from the U-Net if one is registered, else the colour threshold).

    window of `win` frames (win x 1281) -> Linear(1281, 128) + ReLU -> 2-layer LSTM (hidden 128)
    -> Dropout -> Linear(128, 3) -> clearing / steady / building, `horizon` frames ahead

Labels need NO manual annotation: they come from the time-lapse itself (coverage at frame t+horizon minus coverage
now, compared against `delta`). Any ordered folder of frames works.

Folder layout: one folder of frames, or a folder of sub-folders (one per sequence/day), ordered by file name.

    python -m cloudsense.buildup frames  --video sky.mp4 --every-sec 30 --out data/seqs/day1
    python -m cloudsense.buildup train   --data data/seqs            # classifier/U-Net taken from the registry
    python -m cloudsense.buildup predict --frames data/seqs/day1

Honest scoring: with 4+ sequences the last ~30% of them are held out entirely (a "new day"); with fewer, val windows
come from the LATER part of each sequence. Nothing is shuffled, and the LSTM is compared with two dumb baselines
("always steady" and "extend the recent coverage trend"). If it can't beat those, it isn't adding value.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score

from .config import load_config, pick
from .coverage import analyze_coverage
from .data import eval_tf
from .models import embed, load_checkpoint, pick_device
from .registry import ModelRegistry

LABELS = ["clearing", "steady", "building"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------- files ----------
def _nat(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def list_frames(d):
    return sorted([p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT], key=_nat)


def list_sequences(root):
    root = Path(root)
    subs = sorted([d for d in root.iterdir() if d.is_dir() and list_frames(d)], key=_nat)
    return subs if subs else [root]


def extract_frames(video, out, every_sec=30.0):
    import cv2  # lazy: only needed for this sub-command
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_sec)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    i = saved = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                cv2.imwrite(str(out / f"frame_{saved:05d}.jpg"), frame)
                saved += 1
        i += 1
    cap.release()
    print(f"saved {saved} frames to {out} (1 every {every_sec}s)")


# ---------- features ----------
class FrameFeaturizer:
    """frame -> [1280-d MobileNetV2 embedding, coverage]  (1281-d)."""

    def __init__(self, clf_path, seg_path=None, fisheye=False, device=None):
        if not clf_path or not Path(clf_path).exists():
            raise SystemExit("Module C needs the trained classifier for its embeddings: train Module A first "
                             "(python -m cloudsense.train) or pass --clf runs/mobilenetv2/best.pt")
        self.dev = pick_device(device)
        self.clf, meta = load_checkpoint(clf_path, self.dev)
        self.tf = eval_tf(meta["img_size"])
        self.seg = None
        if seg_path and Path(seg_path).exists():
            from .segmentation import Segmenter
            self.seg = Segmenter(seg_path, device)
        self.fisheye = fisheye

    @torch.no_grad()
    def __call__(self, paths, bs=32):
        embs = []
        for i in range(0, len(paths), bs):
            x = torch.stack([self.tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(self.dev)
            embs.append(embed(self.clf, x).cpu().numpy())
        cov = np.array([analyze_coverage(p, fisheye=self.fisheye, segmenter=self.seg)["coverage"] for p in paths],
                       dtype=np.float32)
        return np.concatenate([np.concatenate(embs), cov[:, None]], axis=1).astype(np.float32), cov


def make_windows(feats, cov, win, horizon, delta):
    X, y = [], []
    for i in range(len(cov) - win - horizon + 1):
        d = cov[i + win - 1 + horizon] - cov[i + win - 1]
        X.append(feats[i:i + win])
        y.append(2 if d > delta else 0 if d < -delta else 1)
    return np.array(X, np.float32), np.array(y, np.int64)


# ---------- model ----------
class BuildupLSTM(nn.Module):
    def __init__(self, in_dim=1281, proj_dim=128, hidden=128, num_layers=2, dropout=0.2, n_cls=3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.ReLU())
        self.lstm = nn.LSTM(proj_dim, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_cls)

    def forward(self, x):
        _, (h, _) = self.lstm(self.proj(x))
        return self.fc(self.drop(h[-1]))


def _trend_baseline(X_raw, horizon, delta):
    cov = X_raw[:, :, -1]                       # coverage is the last feature
    k = min(4, cov.shape[1])
    slope = (cov[:, -1] - cov[:, -k]) / max(k - 1, 1)
    d = slope * horizon
    return np.where(d > delta, 2, np.where(d < -delta, 0, 1))


def _scores(y, p):
    return float((y == p).mean()), float(f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0))


# ---------- train / predict ----------
def train_buildup(data, out="runs/buildup", clf=None, seg=None, win=8, horizon=4, delta=0.10, epochs=80, lr=3e-3,
                  proj_dim=128, hidden=128, num_layers=2, dropout=0.2, val_frac=0.3, fisheye=False, seed=0,
                  device=None, registry_dir="runs"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    featurize = FrameFeaturizer(clf, seg, fisheye, device)
    print(f"features per frame: {featurize.clf.num_features}-d embedding + coverage "
          f"({'U-Net' if featurize.seg else 'colour threshold'})")
    seqs = list_sequences(data)
    per_seq = []
    for s in seqs:
        paths = list_frames(s)
        feats, cov = featurize(paths)
        X, y = make_windows(feats, cov, win, horizon, delta)
        if len(X) < 4:
            print(f"[skip] {s.name}: only {len(paths)} frames, need more than {win + horizon}")
            continue
        per_seq.append((X, y))
    if not per_seq:
        raise SystemExit("Not enough frames to build any training windows.")

    if len(per_seq) >= 4:
        n_val = max(1, int(round(len(per_seq) * val_frac)))
        Xtr, ytr = (np.concatenate(a) for a in zip(*per_seq[:-n_val]))
        Xva, yva = (np.concatenate(a) for a in zip(*per_seq[-n_val:]))
        how = f"held out the last {n_val} of {len(per_seq)} sequences"
    else:
        gap, parts = win + horizon, ([], [], [], [])
        for X, y in per_seq:
            cut = int(len(X) * (1 - val_frac))
            for dst, src in zip(parts, (X[:cut], y[:cut], X[cut + gap:], y[cut + gap:])):
                dst.append(src)
        Xtr, ytr, Xva, yva = map(np.concatenate, parts)
        how = "validated on the later part of each sequence"
    if len(Xva) == 0 or len(Xtr) == 0:
        raise SystemExit("No validation windows left after the time-split; use longer / more sequences or a smaller val_frac.")
    print(f"{len(per_seq)} sequence(s), {how} | train windows {len(Xtr)} | val windows {len(Xva)} | "
          f"train label counts {dict(zip(LABELS, np.bincount(ytr, minlength=3).tolist()))}")
    if len(Xva) < 30:
        print(f"[warn] only {len(Xva)} validation windows - the scores below are very noisy.")

    in_dim = Xtr.shape[-1]
    mu = Xtr.reshape(-1, in_dim).mean(0)
    sd = Xtr.reshape(-1, in_dim).std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd), torch.tensor(ytr)
    va = torch.tensor((Xva - mu) / sd), torch.tensor(yva)

    net = BuildupLSTM(in_dim, proj_dim, hidden, num_layers, dropout)
    print(f"model: Linear({in_dim}, {proj_dim}) -> {num_layers}-layer LSTM(hidden {hidden}) -> Linear({hidden}, 3)")
    counts = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (3 * np.maximum(counts, 1)), 0.0), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(tr[0]))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            crit(net(tr[0][b]), tr[1][b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(va[0]).argmax(1).numpy()
        acc, f1 = _scores(yva, pv)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == epochs:
            print(f"epoch {ep:>3}: val acc {acc:.3f} | val macroF1 {f1:.3f}")
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pv = net(va[0]).argmax(1).numpy()
    res = {"lstm": _scores(yva, pv),
           "always_steady": _scores(yva, np.ones_like(yva)),
           "trend_baseline": _scores(yva, _trend_baseline(Xva, horizon, delta))}
    print("\n   method           val acc   val macroF1")
    for k, (a, f) in res.items():
        print(f"   {k:<16} {a:7.3f}   {f:9.3f}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"win": win, "horizon": horizon, "delta": delta, "in_dim": int(in_dim), "proj_dim": proj_dim,
            "hidden": hidden, "num_layers": num_layers, "dropout": dropout, "mu": mu.tolist(), "sd": sd.tolist(),
            "clf": str(clf), "seg": str(seg) if featurize.seg else None, "fisheye": fisheye}
    torch.save({"state_dict": net.state_dict(), "meta": meta}, out / "buildup.pt")
    (out / "metrics.json").write_text(json.dumps({"val": {k: {"acc": a, "macro_f1": f} for k, (a, f) in res.items()},
                                                   "n_train": int(len(Xtr)), "n_val": int(len(Xva))}, indent=2))
    print(f"saved {out / 'buildup.pt'}")
    ModelRegistry(registry_dir).register("buildup", out / "buildup.pt",
                                         {"val_macro_f1": res["lstm"][1], "trend_baseline_f1": res["trend_baseline"][1]},
                                         arch="linear+lstm", data=str(data))
    return res


def load_buildup(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    net = BuildupLSTM(m["in_dim"], m["proj_dim"], m["hidden"], m["num_layers"], m["dropout"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), m


def predict_sequence(frames, model_path, device=None, featurizer=None):
    """`frames`: folder or list of image paths (time ordered). Uses the last `win` frames."""
    net, m = load_buildup(model_path)
    paths = list_frames(frames) if isinstance(frames, (str, Path)) else [Path(p) for p in frames]
    if len(paths) < m["win"]:
        raise ValueError(f"need at least {m['win']} frames, got {len(paths)}")
    paths = paths[-m["win"]:]
    featurizer = featurizer or FrameFeaturizer(m["clf"], m["seg"], m["fisheye"], device)
    feats, cov = featurizer(paths)
    x = torch.tensor(((feats - np.array(m["mu"])) / np.array(m["sd"]))[None], dtype=torch.float32)
    with torch.no_grad():
        probs = torch.softmax(net(x), 1)[0].numpy()
    return {"label": LABELS[int(probs.argmax())], "probs": dict(zip(LABELS, probs.round(3).tolist())),
            "coverage_series": [round(float(c), 3) for c in cov], "horizon_frames": m["horizon"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames", help="cut a time-lapse video into evenly spaced frames")
    f.add_argument("--video", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--every-sec", type=float, default=30.0)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--clf", default=None, help="Module A checkpoint (default: registered classifier)")
    t.add_argument("--unet", default=None, help="Module B checkpoint (default: registered segmenter, if any)")
    t.add_argument("--epochs", type=int)
    t.add_argument("--fisheye", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--frames", required=True, help="folder of time-ordered frames")
    p.add_argument("--model", default=None, help="default: registered buildup model")
    a = ap.parse_args()
    cfg = load_config(a.config)
    reg = ModelRegistry(cfg["registry"]["dir"])
    if a.cmd == "frames":
        extract_frames(a.video, a.out, a.every_sec)
    elif a.cmd == "train":
        b = cfg["buildup"]
        train_buildup(a.data, a.out or f"{cfg['registry']['dir']}/buildup", a.clf or reg.get("classifier"),
                      a.unet or reg.get("segmenter"), b["win"], b["horizon"], b["delta"], pick(a.epochs, b["epochs"]),
                      b["lr"], b["proj_dim"], b["hidden"], b["num_layers"], b["dropout"], b["val_frac"], a.fisheye,
                      registry_dir=cfg["registry"]["dir"])
    else:
        model = a.model or reg.get("buildup")
        if not model:
            raise SystemExit("no build-up model registered - train one first")
        print(json.dumps(predict_sequence(a.frames, model), indent=2))


if __name__ == "__main__":
    main()
