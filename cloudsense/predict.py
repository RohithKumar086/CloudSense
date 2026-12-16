"""One photo in -> cloud type, coverage, hint, Grad-CAM (via InferenceService).

    python -m cloudsense.predict photo.jpg                       # models from runs/registry.json
    python -m cloudsense.predict photo.jpg --ckpt runs/mobilenetv2/best.pt --out-dir outputs
"""
import argparse
import json
from pathlib import Path

from .inference import InferenceService


def analyze(src, ckpt=None, topk=3, fisheye=False, device=None, unet=None):
    return InferenceService(device=device, classifier=ckpt, segmenter=unet, fisheye=fisheye).predict_image(src, topk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default=None, help="classifier checkpoint (default: registered)")
    ap.add_argument("--unet", default=None, help="U-Net checkpoint (default: registered)")
    ap.add_argument("--backend", choices=["cnn", "vit", "ensemble"], default=None,
                    help="Module A (cnn), Module D (vit), or both averaged (ensemble, the default in config.yaml)")
    ap.add_argument("--fisheye", action="store_true")
    ap.add_argument("--info", action="store_true", help="print model_info() and exit")
    ap.add_argument("--out-dir", default=None, help="save coverage overlay + Grad-CAM images here")
    a = ap.parse_args()
    svc = InferenceService(a.config, classifier=a.ckpt, segmenter=a.unet, backend=a.backend, fisheye=a.fisheye)
    if a.info:
        print(json.dumps(svc.model_info(), indent=2))
        return
    r = svc.predict_image(a.image)
    ov, cam = r.pop("overlay"), r.pop("gradcam")
    if a.out_dir:
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(a.image).stem
        ov.save(Path(a.out_dir) / f"{stem}_coverage.png")
        if cam is not None:
            cam.save(Path(a.out_dir) / f"{stem}_gradcam.png")
    if r["types"] is None:
        r["note"] = "no classifier found - showing coverage only (train one with python -m cloudsense.train)"
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
