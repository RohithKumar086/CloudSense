"""Data loading: one folder per class (torchvision ImageFolder layout), stratified train/val/test split."""
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def train_tf(size):
    # No hue jitter and no vertical flip: colour (blue vs white vs grey) and "up" both carry meaning for clouds.
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_tf(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _split(idx, y, test_size, seed):
    try:
        return train_test_split(idx, test_size=test_size, stratify=y[idx], random_state=seed)
    except ValueError:  # a class too small to stratify
        return train_test_split(idx, test_size=test_size, random_state=seed)


def near_duplicate_groups(paths, hash_bits=16, min_corr=0.8):
    """Group images that are copies of the same photo (re-cropped, re-coloured, re-sized variants).

    Two images are linked when BOTH their 256-bit difference-hash is close AND their fine detail (thumbnail with the
    smooth brightness gradient removed) is strongly correlated. The detail test stops plain blue / plain grey skies
    from being linked just because they share the same smooth gradient. Returns one group id per image.
    """
    hashes, details = [], []
    for p in paths:
        im = Image.open(p).convert("L")
        g = np.asarray(im.resize((17, 16), Image.LANCZOS), dtype=np.int16)
        hashes.append((g[:, 1:] > g[:, :-1]).ravel())
        t = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float32)
        low = np.asarray(Image.fromarray(t).resize((4, 4), Image.BILINEAR).resize((32, 32), Image.BILINEAR), dtype=np.float32)
        d = (t - low).ravel()
        details.append(d / (np.linalg.norm(d) + 1e-6))
    h = np.array(hashes, dtype=np.float32)
    dist = h.sum(1)[:, None] + h.sum(1)[None, :] - 2 * h @ h.T          # Hamming distance, all pairs
    corr = np.array(details, dtype=np.float32) @ np.array(details, dtype=np.float32).T
    ii, jj = np.where(np.triu((dist <= hash_bits) & (corr >= min_corr), k=1))
    parent = list(range(len(paths)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(ii, jj):
        parent[find(a)] = find(b)
    return np.array([find(i) for i in range(len(paths))])


def _group_split(groups, y, val_frac, test_frac, seed):
    """Stratified, group-aware split: all variants of one photo land in the same split."""
    k = max(3, round(1 / test_frac))
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    train_idx = np.concatenate([f[1] for f in folds[2:]])
    return train_idx, val_idx, test_idx


def make_loaders(data_dir, img_size=224, batch_size=32, val_frac=0.15, test_frac=0.15, seed=42, workers=0,
                 group_split=False):
    """Deterministic for a given seed, so every model sees the same test images (needed for compare.py).

    group_split=True keeps near-duplicate images (same photo, different crop/colour) together so none leak from
    train into test. Recommended for datasets scraped from the web (e.g. SWIMCAT-ext)."""
    full = datasets.ImageFolder(data_dir)
    if len(full.classes) < 2:
        raise SystemExit(f"Need >=2 class sub-folders in {data_dir}, found {full.classes}")
    y = np.array(full.targets)
    idx = np.arange(len(y))
    if group_split:
        groups = near_duplicate_groups([p for p, _ in full.samples])
        print(f"group-aware split: {len(y)} images in {len(set(groups))} photo groups "
              f"({len(y) - len(set(groups))} images are near-copies of another)")
        train_idx, val_idx, test_idx = _group_split(groups, y, val_frac, test_frac, seed)
    else:
        train_idx, rest = _split(idx, y, val_frac + test_frac, seed)
        val_idx, test_idx = _split(rest, y, test_frac / (val_frac + test_frac), seed)

    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin)
    ds_train = datasets.ImageFolder(data_dir, transform=train_tf(img_size))
    ds_eval = datasets.ImageFolder(data_dir, transform=eval_tf(img_size))
    loaders = {
        "train": DataLoader(Subset(ds_train, train_idx), shuffle=True, drop_last=len(train_idx) > batch_size, **kw),
        "val": DataLoader(Subset(ds_eval, val_idx), shuffle=False, **kw),
        "test": DataLoader(Subset(ds_eval, test_idx), shuffle=False, **kw),
    }
    sizes = {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx),
             "train_class_counts": np.bincount(y[train_idx], minlength=len(full.classes)).tolist()}
    return loaders, full.classes, sizes
