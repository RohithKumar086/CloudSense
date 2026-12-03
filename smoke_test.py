"""Does everything run on this machine?   python smoke_test.py

Builds a tiny synthetic sky dataset, then runs every CloudSense step on it (offline, small images, 2 epochs).
It checks that the code and your install work - the accuracy numbers it prints mean nothing for real clouds.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
TMP = ROOT / "smoke_out"
PY = sys.executable


def run(title, *args):
    print(f"\n=== {title}")
    r = subprocess.run([PY, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
    print(tail if r.returncode == 0 else r.stdout[-1500:] + r.stderr[-2500:])
    if r.returncode != 0:
        print(f"\nFAILED at: {title}")
        sys.exit(1)


if TMP.exists():
    shutil.rmtree(TMP)
d, seq = TMP / "sky", TMP / "seq"
tiny = ["--img-size", "64", "--epochs", "3", "--batch-size", "16", "--no-pretrained"]

run("make synthetic sky photos", "cloudsense.synthetic", "classify", "--out", str(d), "--per-class", "40", "--size", "96")
run("coverage vs known truth", "cloudsense.coverage", "validate", "--images-dir", str(d), "--truth", str(d / "coverage_truth.csv"))
run("train CNN + ViT and compare (group-aware split)", "cloudsense.compare", "--data", str(d), "--runs", str(TMP / "runs"), *tiny, "--group-split")
img = next((d / "cumulus").glob("*.jpg"))
run("predict one photo", "cloudsense.predict", str(img), "--ckpt", str(TMP / "runs/cnn/best.pt"))
run("make synthetic time-lapse", "cloudsense.synthetic", "timelapse", "--out", str(seq), "--n-seq", "4", "--frames", "60", "--size", "96")
run("train build-up LSTM", "cloudsense.buildup", "train", "--data", str(seq), "--out", str(TMP / "runs/buildup"),
    "--clf", str(TMP / "runs/cnn/best.pt"), "--epochs", "40")
run("build-up prediction", "cloudsense.buildup", "predict", "--frames", str(seq / "seq_000"), "--model", str(TMP / "runs/buildup/buildup.pt"))
print("\nALL STEPS PASSED  (results are in smoke_out/ - safe to delete)")
