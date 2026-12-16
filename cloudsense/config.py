"""Reads config.yaml. Command-line flags win over the file, and the file wins over the built-in defaults."""
import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "data": {"dir": "data/Cloud-ImVN", "img_size": 224, "val_frac": 0.15, "test_frac": 0.15,
             "group_split": True, "seed": 42, "workers": 0},
    "classifier": {"model": "mobilenetv2", "pretrained": True, "dropout": 0.3, "class_weighted_loss": True,
                   "label_smoothing": 0.0, "epochs": 15, "batch_size": 32, "lr": 3e-4, "weight_decay": 1e-2},
    "vit": {"model": "vit-small"},
    "segmentation": {"data_dir": "data/SWIMSEG", "img_size": 256, "base_channels": 32, "depth": 4,
                     "bce_weight": 0.5, "epochs": 40, "batch_size": 8, "lr": 1e-3,
                     "val_frac": 0.15, "test_frac": 0.15, "group_by": "date"},
    "buildup": {"win": 8, "horizon": 4, "delta": 0.10, "proj_dim": 128, "hidden": 128, "num_layers": 2,
                "dropout": 0.2, "epochs": 80, "lr": 3e-3, "val_frac": 0.3},
    "inference": {"backend": "ensemble", "tta": True},
    "gradcam": {"alpha": 0.45},
    "registry": {"dir": "runs"},
}


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path="config.yaml"):
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else None
    if p and p.exists():
        _merge(cfg, yaml.safe_load(p.read_text()) or {})
    return cfg


def pick(arg, cfg_value):
    """Flag value if the user gave one, else the config value."""
    return cfg_value if arg is None else arg
