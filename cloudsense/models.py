"""Model zoo (via timm) + checkpoint helpers.

Short names:
  cnn / mobilenetv2 -> mobilenetv2_100        (Module A: 1280-d features, dropout 0.3)
  vit / vit-small   -> vit_small_patch16_224  (Module D: ViT-Small/16, 384-d embedding)
  vit-tiny          -> vit_tiny_patch16_224
  resnet18, effnet (efficientnet_b0), or any other timm model name.
"""
from pathlib import Path

import timm
import torch

WEIGHTS_DIR = Path("weights")


def local_weights(arch):
    """A weights file you downloaded yourself, e.g. weights/mobilenetv2_100_ra-b33bc2c4.pth.
    Used only when timm cannot download the weights itself (offline or blocked network)."""
    if WEIGHTS_DIR.is_dir():
        for f in sorted(WEIGHTS_DIR.iterdir()):
            if f.suffix in {".pth", ".pt", ".bin", ".safetensors", ".npz"} and f.name.startswith(arch.split(".")[0]):
                return f
    return None

ALIASES = {
    "cnn": "mobilenetv2_100",
    "mobilenetv2": "mobilenetv2_100",
    "vit": "vit_small_patch16_224",
    "vit-small": "vit_small_patch16_224",
    "vit-tiny": "vit_tiny_patch16_224",
    "effnet": "efficientnet_b0",
}


def resolve(name):
    return ALIASES.get(name, name)


def build_model(name, num_classes, pretrained=True, img_size=224, dropout=0.3):
    arch = resolve(name)
    kw = {"drop_rate": dropout}
    if "vit" in arch or "deit" in arch:
        kw["img_size"] = img_size
    if pretrained and local_weights(arch):
        f = local_weights(arch)
        print(f"loading ImageNet weights for {arch} from {f}")
        return timm.create_model(arch, pretrained=True, num_classes=num_classes,
                                 pretrained_cfg_overlay={"file": str(f)}, **kw), arch
    try:
        model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kw)
    except Exception as e:  # offline / weights unavailable
        if not pretrained:
            raise
        print(f"[warn] could not load pretrained weights for {arch} ({type(e).__name__}); training from scratch instead. "
              f"Fix: download the weights file into weights/ (see README)")
        model = timm.create_model(arch, pretrained=False, num_classes=num_classes, **kw)
    return model, arch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, arch, classes, img_size, **extra):
    torch.save({"state_dict": model.state_dict(), "arch": arch, "classes": list(classes),
                "img_size": img_size, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model, _ = build_model(ck["arch"], len(ck["classes"]), pretrained=False, img_size=ck["img_size"],
                           dropout=ck.get("dropout", 0.0))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


@torch.no_grad()
def embed(model, x):
    """Penultimate-layer features: 1280-d for MobileNetV2, 384-d for ViT-Small."""
    return model.forward_head(model.forward_features(x), pre_logits=True)


def pick_device(pref=None):
    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
