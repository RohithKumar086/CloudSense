"""Model zoo (via timm) + checkpoint helpers.

Short names:  cnn -> resnet18 | effnet -> efficientnet_b0 | vit -> vit_tiny_patch16_224 | vit-small -> vit_small_patch16_224
Any other timm model name also works, e.g. --model convnext_tiny.
"""
import timm
import torch

ALIASES = {
    "cnn": "resnet18",
    "effnet": "efficientnet_b0",
    "vit": "vit_tiny_patch16_224",
    "vit-small": "vit_small_patch16_224",
}


def build_model(name, num_classes, pretrained=True, img_size=224):
    arch = ALIASES.get(name, name)
    kw = {"img_size": img_size} if "vit" in arch or "deit" in arch else {}
    try:
        model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kw)
    except Exception as e:  # offline / weights unavailable
        if not pretrained:
            raise
        print(f"[warn] could not load pretrained weights for {arch} ({type(e).__name__}); training from scratch instead")
        model = timm.create_model(arch, pretrained=False, num_classes=num_classes, **kw)
    return model, arch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, arch, classes, img_size, **extra):
    torch.save({"state_dict": model.state_dict(), "arch": arch, "classes": list(classes),
                "img_size": img_size, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model, _ = build_model(ck["arch"], len(ck["classes"]), pretrained=False, img_size=ck["img_size"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


@torch.no_grad()
def embed(model, x):
    """Penultimate-layer features (before the classifier head)."""
    return model.forward_head(model.forward_features(x), pre_logits=True)


def pick_device(pref=None):
    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
