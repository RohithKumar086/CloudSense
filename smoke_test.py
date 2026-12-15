"""Does everything run on this machine?   python smoke_test.py

Builds tiny synthetic datasets, then runs every CloudSense module on them (offline, small images, few epochs):
U-Net (B), MobileNetV2 vs ViT-Small (A + D), Grad-CAM, build-up LSTM (C), InferenceService.
It checks that the code and your install work - the accuracy numbers it prints mean nothing for real clouds.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
TMP = ROOT / "smoke_out"
RUNS = TMP / "runs"
PY = sys.executable
CFG = TMP / "config.yaml"


def run(title, *args):
    print(f"\n=== {title}")
    r = subprocess.run([PY, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:])
    print(tail if r.returncode == 0 else r.stdout[-1500:] + r.stderr[-2500:])
    if r.returncode != 0:
        print(f"\nFAILED at: {title}")
        sys.exit(1)


if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir()
d, seg, seq = TMP / "sky", TMP / "seg", TMP / "seq"
CFG.write_text(f"""data: {{dir: {d.as_posix()}, img_size: 64, group_split: true}}
classifier: {{pretrained: false, epochs: 2, batch_size: 16}}
segmentation: {{data_dir: {seg.as_posix()}, img_size: 64, epochs: 3, batch_size: 8}}
buildup: {{epochs: 20}}
registry: {{dir: {RUNS.as_posix()}}}
""")
c = ["--config", str(CFG)]

run("make synthetic sky photos", "cloudsense.synthetic", "classify", "--out", str(d), "--per-class", "30", "--size", "96")
run("make synthetic sky masks", "cloudsense.synthetic", "segment", "--out", str(seg), "--n", "40", "--size", "96")
run("Module B: train U-Net", "cloudsense.segmentation", *c, "train")
run("Module B: U-Net coverage vs truth", "cloudsense.coverage", "validate", "--images-dir", str(seg / "images"),
    "--masks-dir", str(seg / "GTmaps"), "--unet", str(RUNS / "unet/best.pt"))
run("Modules A + D: MobileNetV2 vs ViT-Small", "cloudsense.compare", *c)
img = next((d / "cumulus").glob("*.jpg"))
run("Grad-CAM (MobileNetV2)", "cloudsense.gradcam", str(img), "--ckpt", str(RUNS / "mobilenetv2/best.pt"), "--out-dir", str(TMP / "out"))
run("Grad-CAM (ViT-Small)", "cloudsense.gradcam", str(img), "--ckpt", str(RUNS / "vit-small/best.pt"), "--out-dir", str(TMP / "out_vit"))
run("InferenceService: one photo (CNN backend)", "cloudsense.predict", *c, str(img), "--out-dir", str(TMP / "out"))
run("InferenceService: one photo (ViT backend)", "cloudsense.predict", *c, str(img), "--backend", "vit")
run("InferenceService: model_info()", "cloudsense.predict", *c, str(img), "--info")
run("make synthetic time-lapse", "cloudsense.synthetic", "timelapse", "--out", str(seq), "--n-seq", "4", "--frames", "40", "--size", "96")
run("Module C: train build-up LSTM", "cloudsense.buildup", *c, "train", "--data", str(seq))
run("Module C: build-up prediction", "cloudsense.buildup", *c, "predict", "--frames", str(seq / "seq_000"))
# own photos: crop to sky, then fine-tune (synthetic stand-ins for a phone gallery)
own_src, own = TMP / "gallery", TMP / "own"
own_src.mkdir()
for i, f in enumerate(sorted(d.rglob("*.jpg"))[::3]):
    shutil.copy(f, own_src / f"IMG2024100{1 + i % 5}18{i:02d}00.jpg")
run("crop own photos to sky", "cloudsense.preprocess", "--src", str(own_src), "--out", str(own))
import csv  # noqa: E402
rows = list(csv.DictReader(open(own / "crops.csv")))
classes = sorted(p.name for p in d.iterdir() if p.is_dir())
with open(own / "labels.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["name", "taken", "label"])
    for r in rows:
        if (own / "images" / f"{r['name']}.jpg").exists():
            day = r["source"][3:11]
            w.writerow([r["name"], f"{day[:4]}-{day[4:6]}-{day[6:]} 18:00", classes[int(r["name"][-3:]) % len(classes)]])
run("fine-tune on own photos (cross-validated by day)", "cloudsense.finetune", *c, "--own", str(own), "--folds", "3",
    "--epochs", "1", "--replay", "40")
run("model registry", "cloudsense.registry", "--dir", str(RUNS))
print("\nALL STEPS PASSED  (results are in smoke_out/ - safe to delete)")
