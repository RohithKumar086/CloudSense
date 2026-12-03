"""Clean a one-folder-per-class image dataset before training.

Why: the same picture sitting in both the train and test split makes the test score look better than it is, and the
same picture filed under two different classes is a label error. Both turn up in the public cloud datasets.

  - exact duplicates (byte-identical files): keep one copy
  - identical files filed under DIFFERENT classes: drop every copy (the label is unreliable)

Near-duplicates (resized, re-compressed) are not detected - this catches exact copies only.

    python -m cloudsense.prepare --src raw/CCSN_v2 --out data/CCSN
"""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def prepare(src, out):
    src, out = Path(src), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty - pick a new --out")
    by_hash = defaultdict(list)
    before = {}
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        files = [f for f in sorted(cls_dir.rglob("*")) if f.is_file() and f.suffix.lower() in EXT]
        before[cls_dir.name] = len(files)
        for f in files:
            by_hash[hashlib.md5(f.read_bytes()).hexdigest()].append((cls_dir.name, f))
    if not before:
        raise SystemExit(f"no class sub-folders with images found in {src}")

    after = defaultdict(int)
    n_dup = n_conflict = 0
    conflicts = []
    for h, items in by_hash.items():
        if len({c for c, _ in items}) > 1:
            n_conflict += len(items)
            conflicts.append([f"{c}/{f.name}" for c, f in items])
            continue
        n_dup += len(items) - 1
        cls, f = items[0]
        dest = out / cls / f.name
        if dest.exists():
            dest = out / cls / f"{h[:8]}_{f.name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        after[cls] += 1

    report = {"before": before, "after": dict(after), "duplicates_removed": n_dup,
              "images_dropped_for_label_conflict": n_conflict, "conflicting_groups": conflicts}
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(f"{sum(before.values())} images -> {sum(after.values())} kept | {n_dup} duplicate copies removed | "
          f"{n_conflict} images dropped (same picture under different classes)")
    for c in before:
        print(f"  {c:<22} {before[c]:>4} -> {after.get(c, 0):>4}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a.src, a.out)


if __name__ == "__main__":
    main()
