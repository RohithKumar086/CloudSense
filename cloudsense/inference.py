"""Inference layer - the classes in the LLD class diagram (Slide 9, Fig. 3).

    DemoApp ──calls──> InferenceService ──calls──> Preprocessor, TypeClassifier, CoverageEstimator, BuildUpTracker,
                                                     GradCamExplainer, HintLookup
                       InferenceService ──uses───> ModelRegistry (models are loaded once, at start-up)

    Preprocessor        to_tensor(photo, size)
    TypeClassifier      classify(x) -> probs,  embed(x) -> 1280-d,  backend: CNN or ViT        (Modules A / D)
    CoverageEstimator   segment(x) -> mask,  coverage(mask) -> %                                (Module B)
    BuildUpTracker      predict(frames) -> trend   (uses embed + coverage)                      (Module C)
    GradCamExplainer    explain(model, x, cls) -> heat map overlay                              (gradcam.py)
    HintLookup          hint(type, trend) -> text
    InferenceService    predict_image(photo),  predict_sequence(frames),  model_info()
    ModelRegistry       load(name) -> model                                                     (registry.py)

    from cloudsense.inference import InferenceService
    svc = InferenceService()                  # reads config.yaml, loads registered models
    result = svc.predict_image("photo.jpg")
"""
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import load_config
from .coverage import cloud_mask, load_rgb, overlay, sky_circle, to_oktas
from .data import eval_tf
from .gradcam import GradCamExplainer
from .models import embed, load_checkpoint, pick_device
from .registry import ModelRegistry

MIN_SIDE = 32


class Preprocessor:
    """Checks the image, resizes and normalises it."""

    @staticmethod
    def check(photo):
        img = photo if isinstance(photo, Image.Image) else Image.open(photo)
        img = img.convert("RGB")
        if min(img.size) < MIN_SIDE:
            raise ValueError(f"image is too small ({img.size[0]}x{img.size[1]}); need at least {MIN_SIDE} px per side")
        return img

    @classmethod
    def to_tensor(cls, photo, size):
        return eval_tf(size)(cls.check(photo)).unsqueeze(0)


class TypeClassifier:
    """Module A (backend CNN = MobileNetV2) or Module D (backend ViT = ViT-Small/16)."""

    def __init__(self, ckpt, device=None):
        self.device = pick_device(device)
        self.model, ck = load_checkpoint(ckpt, self.device)
        self.classes, self.img_size, self.arch = ck["classes"], ck["img_size"], ck["arch"]
        self.backend = "ViT" if "vit" in self.arch else "CNN"
        self.checkpoint = str(ckpt)

    @torch.no_grad()
    def classify(self, x, tta=False):
        """Class probabilities. tta=True averages the photo and its mirror image."""
        x = x.to(self.device)
        p = torch.softmax(self.model(x), 1)
        if tta:
            p = (p + torch.softmax(self.model(x.flip(-1)), 1)) / 2
        return p.cpu().numpy()

    @torch.no_grad()
    def embed(self, x):
        return embed(self.model, x.to(self.device)).cpu().numpy()


class CoverageEstimator:
    """Module B. Coverage = % of valid sky pixels whose U-Net probability is >= 0.5.
    Falls back to the colour threshold (NRBR + Otsu) when no U-Net is registered."""

    def __init__(self, segmenter=None, fisheye=False):
        self.segmenter, self.fisheye = segmenter, fisheye
        self.method = "unet" if segmenter is not None else "colour threshold"

    def segment(self, x):
        """x: PIL image or uint8 HxWx3 array -> (bool cloud mask, bool valid-sky mask, rgb used)."""
        rgb = x if isinstance(x, np.ndarray) else load_rgb(x)
        sky = sky_circle(*rgb.shape[:2]) if self.fisheye else np.ones(rgb.shape[:2], bool)
        if self.segmenter is not None:
            mask = self.segmenter.predict_mask(rgb) & sky
        else:
            mask, sky, _ = cloud_mask(rgb, "otsu", self.fisheye)
        return mask, sky, rgb

    @staticmethod
    def coverage(mask, sky=None):
        sky = np.ones_like(mask, bool) if sky is None else sky
        return round(100.0 * mask[sky].sum() / max(sky.sum(), 1), 1)


class BuildUpTracker:
    """Module C. predict(frames) -> clearing / steady / building, using embed() and coverage()."""

    def __init__(self, model_path, device=None):
        from .buildup import FrameFeaturizer, load_buildup
        self.model_path = str(model_path)
        self.net, self.meta = load_buildup(model_path)
        self.featurizer = FrameFeaturizer(self.meta["clf"], self.meta["seg"], self.meta["fisheye"], device)

    def predict(self, frames):
        from .buildup import predict_sequence
        return predict_sequence(frames, self.model_path, featurizer=self.featurizer)


class HintLookup:
    """Rules of thumb, deliberately hedged - not a forecast. Covers CCSN (11 types) and Cloud-ImVN (6 classes)."""

    ABBR = {"ci": "cirrus", "cs": "cirrostratus", "cc": "cirrocumulus", "ac": "altocumulus", "as": "altostratus",
            "cu": "cumulus", "cb": "cumulonimbus", "ns": "nimbostratus", "sc": "stratocumulus", "st": "stratus",
            "ct": "contrail"}
    TYPE = {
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
        "patterned": "Broken, patchy cloud - usually fair.",
        "thin white": "Thin white cloud - fair for now.",
        "thick white": "Thick white cloud - can build into showers on warm days.",
        "thick dark": "Thick dark cloud - rain is possible.",
        "veil": "Thin veil over the whole sky - a change in weather often follows.",
    }
    TREND = {"building": "Cloud is building up.", "clearing": "The sky is clearing.", "steady": "Cloud cover is steady."}
    _KEYS = sorted(TYPE, key=len, reverse=True)

    @classmethod
    def canon(cls, name):
        n = re.sub(r"^[a-f]-|^[\d_\-\s]+", "", name.lower()).replace("_", " ")
        n = n.replace(" clouds", "").replace(" sky", "").strip()
        n = cls.ABBR.get(n, n)
        return next((k for k in cls._KEYS if n.startswith(k)), n)

    @classmethod
    def hint(cls, cloud_type=None, trend=None):
        parts = []
        if cloud_type:
            t = cls.TYPE.get(cls.canon(cloud_type))
            if t:
                parts.append(t)
        if trend in cls.TREND:
            parts.append(cls.TREND[trend])
        return " ".join(parts) or None


# kept for older imports
HINTS, canon = HintLookup.TYPE, HintLookup.canon


class InferenceService:
    """Routes a request to the right modules and collects their outputs. Models are loaded once."""

    def __init__(self, config="config.yaml", device=None, classifier=None, segmenter=None, buildup=None,
                 backend=None, fisheye=False, vit=None, genus=True):
        """Explicit checkpoint paths override the registry.
        backend: 'cnn' (Module A, MobileNetV2), 'vit' (Module D, ViT-Small) or 'ensemble' (both, probabilities averaged).
        An ensemble falls back to the CNN alone when no ViT is registered."""
        self.cfg = load_config(config)
        inf = self.cfg.get("inference", {})
        self.tta = bool(inf.get("tta", True))
        self.registry = ModelRegistry(self.cfg["registry"]["dir"])
        self.device = pick_device(device)
        self.backend = (backend or inf.get("backend", "cnn")).lower()
        cnn_path = classifier or self.registry.get("classifier")
        vit_path = vit or self.registry.get("vit")
        self.members = []
        if self.backend == "vit":
            self.members = [TypeClassifier(vit_path or cnn_path, self.device)] if (vit_path or cnn_path) else []
        else:
            if cnn_path:
                self.members.append(TypeClassifier(cnn_path, self.device))
            if self.backend == "ensemble" and vit_path and Path(vit_path).exists():
                self.members.append(TypeClassifier(vit_path, self.device))
            if self.backend == "ensemble" and len(self.members) < 2:
                print("[warn] ensemble needs both a classifier and a vit in the registry - using the CNN alone")
        if len({tuple(m.classes) for m in self.members}) > 1:
            raise ValueError("ensemble members have different classes")
        # the Grad-CAM / display model: the CNN when there is one
        self.type_classifier = self.members[0] if self.members else None
        # cloud genus by name (CCSN, 11 types) - optional, shown next to the 6 sky categories
        self.genus_members = [TypeClassifier(p, self.device) for p in (self.registry.get(r) for r in ("genus_cnn", "genus_vit"))
                              if p] if genus else []
        seg_path = segmenter or self.registry.get("segmenter")
        self.coverage_estimator = CoverageEstimator(self.registry.load("segmenter", seg_path, self.device) if seg_path else None,
                                                    fisheye)
        bu_path = buildup or self.registry.get("buildup")
        self._bu_path, self._tracker = bu_path, None
        self.explainer = GradCamExplainer(alpha=self.cfg["gradcam"]["alpha"])
        self.hints = HintLookup()

    @property
    def buildup_tracker(self):
        if self._tracker is None and self._bu_path and Path(self._bu_path).exists():
            self._tracker = BuildUpTracker(self._bu_path, self.device)
        return self._tracker

    @property
    def backend_name(self):
        if len(self.members) > 1:
            return "Ensemble (" + " + ".join(m.arch for m in self.members) + ")"
        return self.members[0].backend if self.members else None

    def model_info(self):
        tc = self.type_classifier
        return {
            "type_classifier": {"backend": self.backend_name, "arch": " + ".join(m.arch for m in self.members),
                                "classes": tc.classes, "tta": self.tta,
                                "checkpoint": [m.checkpoint for m in self.members]} if tc else None,
            "coverage": {"method": self.coverage_estimator.method,
                         "checkpoint": self.registry.get("segmenter") if self.coverage_estimator.segmenter else None},
            "buildup": self._bu_path if self._bu_path and Path(self._bu_path).exists() else None,
            "genus": [m.checkpoint for m in self.genus_members] or None,
        }

    def predict_image(self, photo, topk=3, explain=True):
        img = Preprocessor.check(photo)
        mask, sky, rgb = self.coverage_estimator.segment(img)
        pct = self.coverage_estimator.coverage(mask, sky)
        res = {"coverage_percent": pct, "oktas": to_oktas(pct / 100), "coverage_method": self.coverage_estimator.method,
               "overlay": overlay(rgb, mask), "types": None, "hint": None, "gradcam": None, "backend": None,
               "genus": None}
        tc = self.type_classifier
        if tc is not None:
            x = Preprocessor.to_tensor(img, tc.img_size).to(self.device)
            probs = np.mean([m.classify(Preprocessor.to_tensor(img, m.img_size), self.tta)[0] for m in self.members], axis=0)
            order = np.argsort(-probs)[:topk]
            res["types"] = [(tc.classes[i], round(float(probs[i]), 4)) for i in order]
            res["backend"] = self.backend_name
            res["hint"] = self.hints.hint(res["types"][0][0])
            if explain:
                res["gradcam"] = self.explainer.explain(tc.model, x, int(order[0]), image=img)
        clear = bool(res["types"]) and HintLookup.canon(res["types"][0][0]) == "clear"
        if self.genus_members and clear:
            res["genus"] = [("No cloud (clear sky)", res["types"][0][1])]   # CCSN has no clear-sky class
        elif self.genus_members:
            g = self.genus_members[0]
            gp = np.mean([m.classify(Preprocessor.to_tensor(img, m.img_size), self.tta)[0] for m in self.genus_members], axis=0)
            res["genus"] = [(f"{HintLookup.ABBR.get(g.classes[i].lower(), g.classes[i]).capitalize()} ({g.classes[i]})",
                             round(float(gp[i]), 4)) for i in np.argsort(-gp)[:topk]]
        return res

    analyze = predict_image  # older name

    def predict_sequence(self, frames):
        if self.buildup_tracker is None:
            raise FileNotFoundError("no build-up model registered - train Module C first")
        res = self.buildup_tracker.predict(frames)
        res["hint"] = self.hints.hint(trend=res["label"])
        return res
