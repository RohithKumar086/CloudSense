"""Explainability - Grad-CAM heat maps: which part of the sky made the model pick that cloud type.

How it works (plain-language): run the photo through the model, then ask "if this feature map got stronger, how much
would the score for the chosen class go up?" (the gradient). Feature maps that push the score up are weighted up,
summed, and the result is a coarse heat map over the image.

Target layer: the LAST CONV LAYER of the CNN (for MobileNetV2 that is conv_head, 1280 channels at 7x7).
For a ViT there is no conv layer, so the last transformer block's tokens are reshaped into a 14x14 grid instead.

    python -m cloudsense.gradcam photo.jpg --ckpt runs/mobilenetv2/best.pt --out-dir outputs
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from .data import eval_tf
from .models import load_checkpoint, pick_device


def last_conv_layer(model):
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("model has no Conv2d layer")
    return convs[-1]


class GradCamExplainer:
    """explain(model, x, cls) -> heat map (or a heat-map overlay when `image` is given).

    Hooks are attached to each model once and reused. Target layer: last Conv2d (CNN) or last block's tokens (ViT).
    After a call, `last_class` and `last_probs` hold the class explained and the softmax probabilities.
    """

    def __init__(self, alpha=0.45):
        self.alpha = alpha
        self._hooked = {}
        self.last_class = self.last_probs = None

    @staticmethod
    def target_layer(model):
        if hasattr(model, "patch_embed") and hasattr(model, "blocks"):
            return model.blocks[-1].norm1
        return last_conv_layer(model)

    def _hook(self, model):
        key = id(model)
        if key not in self._hooked:
            store = {"act": None, "grad": None}

            def save(_m, _i, out):
                store["act"] = out
                if out.requires_grad:
                    out.register_hook(lambda g: store.__setitem__("grad", g))

            self.target_layer(model).register_forward_hook(save)
            self._hooked[key] = store
        return self._hooked[key]

    @staticmethod
    def _to_map(model, t):
        if t.dim() == 4:
            return t
        # ViT tokens (B, N, C): drop class/register tokens, reshape the patch tokens into a square grid
        t = t[:, getattr(model, "num_prefix_tokens", 1):]
        side = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], side, side, t.shape[2]).permute(0, 3, 1, 2)

    def explain(self, model, x, cls=None, image=None):
        """x: (1, 3, H, W) normalised tensor. cls: class index to explain (default: the predicted one)."""
        model.eval()
        store = self._hook(model)
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(x)
            probs = torch.softmax(logits, 1)[0].detach()
            idx = int(probs.argmax()) if cls is None else int(cls)
            logits[0, idx].backward()
        act, grad = self._to_map(model, store["act"].detach()), self._to_map(model, store["grad"].detach())
        weights = grad.mean(dim=(2, 3), keepdim=True)               # one weight per feature map
        cam = F.relu((weights * act).sum(1, keepdim=True))          # weighted sum, keep positive evidence
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / cam.max()).cpu().numpy() if cam.max() > 0 else cam.cpu().numpy()
        self.last_class, self.last_probs = idx, probs.cpu().numpy()
        return heat_overlay(image, cam, self.alpha) if image is not None else cam


def heat_overlay(img, cam, alpha=0.45):
    """img: PIL image; cam: HxW in [0, 1]. Returns PIL image with a jet heat map blended on top."""
    img = img.convert("RGB")
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    heat = colormaps["jet"](cam)[..., :3] * 255
    out = np.asarray(img, np.float32) * (1 - alpha) + heat * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def explain_image(src, ckpt, alpha=0.45, device=None):
    dev = pick_device(device)
    model, ck = load_checkpoint(ckpt, dev)
    img = src if isinstance(src, Image.Image) else Image.open(src)
    x = eval_tf(ck["img_size"])(img.convert("RGB"))[None].to(dev)
    gc = GradCamExplainer(alpha)
    ov = gc.explain(model, x, image=img)
    return ov, ck["classes"][gc.last_class], float(gc.last_probs[gc.last_class])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--alpha", type=float, default=0.45)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for p in a.images:
        ov, cls, prob = explain_image(p, a.ckpt, a.alpha)
        dest = Path(a.out_dir) / f"{Path(p).stem}_gradcam.png"
        ov.save(dest)
        print(f"{p}: {cls} ({prob:.0%}) -> {dest}")


if __name__ == "__main__":
    main()
