"""One photo in -> cloud type + coverage + a short plain-language hint.

    python -m cloudsense.predict photo.jpg --ckpt runs/cnn/best.pt
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from .coverage import analyze_coverage, overlay
from .data import eval_tf
from .models import load_checkpoint, pick_device

ABBR = {"ci": "cirrus", "cs": "cirrostratus", "cc": "cirrocumulus", "ac": "altocumulus", "as": "altostratus",
        "cu": "cumulus", "cb": "cumulonimbus", "ns": "nimbostratus", "sc": "stratocumulus", "st": "stratus",
        "ct": "contrail"}

# Rules of thumb, deliberately hedged - not a forecast.
HINTS = {
    "cumulonimbus": "Tall storm cloud - heavy showers, thunder and gusty wind are possible.",
    "nimbostratus": "Thick grey rain layer - steady rain or snow is likely.",
    "stratocumulus": "Low lumpy layer - usually dry, sometimes light drizzle.",
    "altocumulus": "Mid-level patches - can mean changing weather on warm, humid days.",
    "altostratus": "Mid-level veil that thickens - rain often follows within hours.",
    "cirrostratus": "High thin veil (halo round the sun/moon) - a weather change often follows within about a day.",
    "cirrocumulus": "High small ripples - usually fair and short-lived.",
    "cirrus": "High ice wisps - fair for now; can run ahead of an approaching front.",
    "cumulus": "Fair-weather puffs - can grow taller on warm, humid days.",
    "stratus": "Low grey blanket - overcast, with mist or drizzle possible.",
    "contrail": "Aircraft trail - long-lasting ones point to humid air high up.",
    "clear": "Little or no cloud.",
}
_KEYS = sorted(HINTS, key=len, reverse=True)


def canon(name):
    n = re.sub(r"^[\d_\-\s]+", "", name).lower().strip()
    n = ABBR.get(n, n)
    return next((k for k in _KEYS if n.startswith(k)), n)


@lru_cache(maxsize=4)
def _load(ckpt, device):
    return load_checkpoint(ckpt, torch.device(device))


def analyze(src, ckpt=None, topk=3, fisheye=False, device=None):
    """Returns dict: types (top-k [(name, prob)] or None), coverage fields, hint, overlay (PIL image)."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    img = img.convert("RGB")
    cov = analyze_coverage(img, fisheye=fisheye)
    res = {"coverage_percent": cov["percent"], "oktas": cov["oktas"], "overlay": overlay(cov["rgb"], cov["mask"]),
           "types": None, "hint": None}
    if ckpt and Path(ckpt).exists():
        dev = str(pick_device(device))
        model, ck = _load(str(ckpt), dev)
        x = eval_tf(ck["img_size"])(img).unsqueeze(0).to(dev)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].cpu()
        top = p.topk(min(topk, len(ck["classes"])))
        res["types"] = [(ck["classes"][i], round(float(v), 4)) for v, i in zip(top.values, top.indices)]
        res["hint"] = HINTS.get(canon(res["types"][0][0]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--ckpt", default="runs/cnn/best.pt")
    ap.add_argument("--fisheye", action="store_true")
    a = ap.parse_args()
    r = analyze(a.image, a.ckpt, fisheye=a.fisheye)
    r.pop("overlay")
    if r["types"] is None:
        r["note"] = f"no classifier at {a.ckpt} - showing coverage only (train one with cloudsense.train)"
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
