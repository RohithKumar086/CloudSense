"""ModelRegistry: one JSON file (runs/registry.json) that records which checkpoint is the current one for each role.

Roles: classifier (Module A), vit (Module D), segmenter (Module B U-Net), buildup (Module C LSTM).
Training scripts register their best checkpoint automatically; InferenceService looks models up here.

    python -m cloudsense.registry            # table of registered models
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROLES = ("classifier", "vit", "segmenter", "buildup", "genus_cnn", "genus_vit")


class ModelRegistry:
    def __init__(self, root="runs"):
        self.root = Path(root)
        self.path = self.root / "registry.json"

    def _read(self):
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    def register(self, role, checkpoint, metrics=None, **info):
        data = self._read()
        data[role] = {"checkpoint": str(Path(checkpoint).as_posix()), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "metrics": metrics or {}, **info}
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))
        print(f"registered {role}: {checkpoint}")

    def get(self, role):
        """Checkpoint path for a role, or None if nothing usable is registered."""
        entry = self._read().get(role)
        if entry and Path(entry["checkpoint"]).exists():
            return entry["checkpoint"]
        return None

    def load(self, name, checkpoint=None, device=None):
        """Load the model registered as `name` (or an explicit checkpoint) and return it ready for inference:
        classifier / vit -> TypeClassifier, segmenter -> Segmenter (U-Net), buildup -> (LSTM, meta)."""
        path = checkpoint or self.get(name)
        if not path:
            raise FileNotFoundError(f"no model registered as '{name}' in {self.path}")
        if name in ("classifier", "vit", "genus_cnn", "genus_vit"):
            from .inference import TypeClassifier
            return TypeClassifier(path, device)
        if name == "segmenter":
            from .segmentation import Segmenter
            return Segmenter(path, device)
        if name == "buildup":
            from .buildup import load_buildup
            return load_buildup(path)
        raise ValueError(f"unknown model name {name!r}; expected one of {ROLES}")

    def entry(self, role):
        return self._read().get(role)

    def table(self):
        rows = []
        for role, e in self._read().items():
            m = e.get("metrics", {})
            rows.append({"role": role, "arch": e.get("arch", ""), "checkpoint": e["checkpoint"],
                         "exists": Path(e["checkpoint"]).exists(), "registered": e["registered"],
                         **{k: round(v, 4) for k, v in m.items() if isinstance(v, (int, float))}})
        return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs")
    a = ap.parse_args()
    df = ModelRegistry(a.dir).table()
    print(df.to_string(index=False) if len(df) else f"nothing registered in {a.dir}/registry.json yet")


if __name__ == "__main__":
    main()
