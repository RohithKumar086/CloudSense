"""CloudSense dashboard - run the whole project from one window.

    streamlit run dashboard.py          (or double-click CloudSense.bat on Windows)

Pages: Overview (what is trained, which data is in place) | Predict (photos and time-lapses) |
Train & evaluate (every pipeline step as a button, with a live log) | Results | Bengaluru labels (view and fix).
Jobs run as separate processes, so the dashboard stays usable while a model trains; logs are kept in logs/jobs/.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from cloudsense.config import load_config  # noqa: E402
from cloudsense.registry import ModelRegistry  # noqa: E402

CLASSES = ["A-Clear Sky", "B-Patterned Clouds", "C-Thin White Clouds", "D-Thick White Clouds",
           "E-Thick Dark Clouds", "F-Veil Clouds"]
LOGS = ROOT / "logs" / "jobs"

st.set_page_config(page_title="CloudSense dashboard", page_icon=":cloud:", layout="wide")
cfg = load_config("config.yaml")
reg = ModelRegistry(cfg["registry"]["dir"])


# ---------------------------------------------------------------- helpers
@st.cache_resource
def jobs():
    """Running and finished jobs of this dashboard session: name -> {proc, cmd, log, started}."""
    return {}


def start_job(name, args):
    if name in jobs() and jobs()[name]["proc"].poll() is None:
        st.warning(f"'{name}' is already running.")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name.replace(' ', '_').replace('/', '-')}.log"
    fh = open(log, "w", encoding="utf-8")
    cmd = [sys.executable, *args]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    jobs()[name] = {"proc": proc, "cmd": " ".join(args), "log": log, "started": time.time()}


def tail(path, n=25):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    except FileNotFoundError:
        return ""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def job_status(name):
    j = jobs().get(name)
    if not j:
        return None
    code = j["proc"].poll()
    mins = (time.time() - j["started"]) / 60
    if code is None:
        return f"running ({mins:.0f} min)"
    return "finished" if code == 0 else f"failed (exit code {code})"


def has(path):
    p = ROOT / path
    return p.exists() and any(p.iterdir()) if p.is_dir() else p.exists()


@st.cache_resource
def service(backend):
    from cloudsense.inference import InferenceService
    return InferenceService("config.yaml", backend=backend)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("CloudSense")
page = st.sidebar.radio("Go to", ["Overview", "Predict", "Train & evaluate", "Results", "Bengaluru labels"])
running = [n for n in jobs() if jobs()[n]["proc"].poll() is None]
st.sidebar.caption(f"Running jobs: {', '.join(running) if running else 'none'}")


# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("CloudSense")
    st.caption("Cloud type, sky coverage and cloud build-up from ground-level sky photos.")
    st.subheader("Models")
    rows = []
    for role, module, what in [("classifier", "A", "sky category (6) - MobileNetV2"), ("vit", "D", "sky category (6) - ViT-Small"),
                               ("genus_cnn", "A", "cloud type by name (CCSN 11) - MobileNetV2"),
                               ("genus_vit", "D", "cloud type by name (CCSN 11) - ViT-Small"),
                               ("segmenter", "B", "sky coverage - U-Net"), ("buildup", "C", "build-up - LSTM (skipped)")]:
        e = reg.entry(role)
        ok = bool(reg.get(role))
        m = (e or {}).get("metrics", {})
        score = ", ".join(f"{k} {v:.3f}" for k, v in m.items() if isinstance(v, (int, float)))
        rows.append({"module": module, "model": what, "ready": "✅" if ok else "⚪ not trained",
                     "file": (e or {}).get("checkpoint", ""), "scores": score})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Cloud-type prediction uses: **{cfg['inference']['backend']}** (config.yaml -> inference.backend)")

    st.subheader("Data")
    data = [("Cloud-ImVN (Modules A, D)", cfg["data"]["dir"]), ("SWIMSEG (Module B)", cfg["segmentation"]["data_dir"]),
            ("Bengaluru photos", "data/bengaluru/images"), ("Time-lapse frames (Module C)", "data/seqs")]
    st.dataframe(pd.DataFrame([{"dataset": n, "folder": f, "present": "✅" if has(f) else "⚪ missing"} for n, f in data]),
                 hide_index=True, width="stretch")

    st.subheader("Headline results")
    c = st.columns(5)
    c[4].metric("CCSN, 11 cloud types", "51.4%", help="Kaggle test photos, MobileNetV2 + ViT-Small")
    c[0].metric("Cloud-ImVN test accuracy", "98.3%", help="Ensemble of MobileNetV2 + ViT-Small")
    c[1].metric("Bengaluru photos", "69.4%", "+22.8 vs no fine-tuning", help="Cross-validated by day")
    c[2].metric("Coverage within ±2 oktas", "93.1%", help="U-Net on SWIMSEG test days")
    c[3].metric("U-Net IoU", "0.843")


# ---------------------------------------------------------------- Predict
elif page == "Predict":
    st.title("Predict")
    backend = st.radio("Cloud-type model", ["ensemble", "cnn", "vit"], horizontal=True,
                       format_func=lambda b: {"ensemble": "Both (best)", "cnn": "MobileNetV2 (fast)", "vit": "ViT-Small"}[b])
    svc = service(backend)
    tab1, tab2, tab3 = st.tabs(["One photo", "Many photos", "Time-lapse (Module C, skipped)"])

    with tab1:
        up = st.file_uploader("Sky photo", type=["jpg", "jpeg", "png"], key="one")
        if up:
            img = Image.open(up).convert("RGB")
            with st.spinner("Analysing..."):
                r = svc.predict_image(img)
            cols = st.columns(3)
            cols[0].image(img, caption="Photo", width="stretch")
            cols[1].image(r["overlay"], caption=f"Cloud pixels ({r['coverage_method']})", width="stretch")
            if r["gradcam"] is not None:
                cols[2].image(r["gradcam"], caption="Grad-CAM", width="stretch")
            m = st.columns(3)
            m[0].metric("Cloud type", r["types"][0][0].split("-", 1)[-1] if r["types"] else "-",
                        f"{r['types'][0][1]:.0%}" if r["types"] else None)
            m[1].metric("Coverage", f"{r['coverage_percent']}%")
            m[2].metric("Oktas", f"{r['oktas']} / 8")
            if r["hint"]:
                st.info(r["hint"])
            if r.get("genus"):
                st.markdown("**Cloud type by name** (CCSN, 11 types - about 50% accurate, a suggestion)")
                for name, p in r["genus"]:
                    st.progress(min(p, 1.0), text=f"{name}  {p:.0%}")
            from cloudsense.report import make_report
            st.download_button("Download PDF report (A4)", make_report([(up.name, img, r)], svc),
                               f"CloudSense_{Path(up.name).stem}.pdf", "application/pdf")

    with tab2:
        ups = st.file_uploader("Several photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="many")
        if ups and st.button("Analyse all"):
            out, items, bar = [], [], st.progress(0.0)
            for i, f in enumerate(ups):
                img = Image.open(f).convert("RGB")
                r = svc.predict_image(img)
                items.append((f.name, img, r))
                out.append({"photo": f.name, "sky category": r["types"][0][0], "confidence": round(r["types"][0][1], 3),
                            "cloud type (CCSN)": r["genus"][0][0] if r.get("genus") else "",
                            "second guess": r["types"][1][0], "coverage %": r["coverage_percent"], "oktas": r["oktas"]})
                bar.progress((i + 1) / len(ups))
            df = pd.DataFrame(out)
            st.dataframe(df, hide_index=True, width="stretch")
            from cloudsense.report import make_report
            c1, c2 = st.columns(2)
            c1.download_button("Download CSV", df.to_csv(index=False), "cloudsense_predictions.csv", "text/csv")
            c2.download_button("Download PDF report (A4, all photos)", make_report(items, svc),
                               "CloudSense_report.pdf", "application/pdf")

    with tab3:
        frames = st.file_uploader("8 or more frames, in time order (by file name)", type=["jpg", "jpeg", "png"],
                                  accept_multiple_files=True, key="seq")
        if frames and st.button("Check build-up"):
            with tempfile.TemporaryDirectory() as d:
                paths = []
                for f in sorted(frames, key=lambda f: f.name):
                    p = Path(d) / f.name
                    p.write_bytes(f.getvalue())
                    paths.append(p)
                try:
                    res = svc.predict_sequence(paths)
                except (ValueError, FileNotFoundError) as e:
                    st.error(str(e))
                else:
                    st.subheader(f"Next {res['horizon_frames']} frames: {res['label']}")
                    st.bar_chart(res["probs"])
                    st.line_chart(res["coverage_series"])


# ---------------------------------------------------------------- Train & evaluate
elif page == "Train & evaluate":
    st.title("Train & evaluate")
    st.caption("Each button starts a job in the background. You can switch pages while it runs; its log is below.")

    def step(name, desc, args, needs=None, warn=None):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{name}**  \n{desc}")
            missing = [p for p in (needs or []) if not has(p)]
            status = job_status(name)
            if missing:
                c1.caption("Needs: " + ", ".join(f"`{p}`" for p in missing))
            if warn:
                c1.caption(warn)
            if c2.button("Run", key=f"run_{name}", disabled=bool(missing) or (status or "").startswith("running"),
                         width="stretch"):
                start_job(name, args)
                st.rerun()
            if status:
                c2.caption(status)

    st.subheader("Check")
    step("Install check", "Runs every module on tiny fake data (a few minutes). Should end with ALL STEPS PASSED.",
         ["smoke_test.py"])

    st.subheader("Datasets")
    src = st.text_input("Folder with Cloud-ImVN class folders (e.g. ...\\Swimcat-extend)", "raw/Swimcat-extend")
    step("Prepare Cloud-ImVN", f"Removes duplicates and conflicting labels -> `{cfg['data']['dir']}`.",
         ["-m", "cloudsense.prepare", "--src", src, "--out", cfg["data"]["dir"]], needs=[src])
    gal = st.text_input("Folder with your new sky photos", "raw/new_photos")
    out = st.text_input("Save the cropped photos to (use a NEW folder, not data/bengaluru)", "data/bengaluru_new")
    step("Crop own photos to the sky", "Rotates, strips location data, removes buildings/trees/ground; "
         "makes review sheets.", ["-m", "cloudsense.preprocess", "--src", gal, "--out", out], needs=[gal],
         warn="Writing into data/bengaluru would renumber the photos and break labels.csv." if out.rstrip("/\\") == "data/bengaluru" else None)

    st.subheader("Train")
    ep = st.number_input("Epochs for Modules A/D", 1, 100, int(cfg["classifier"]["epochs"]))
    step("Module A + D: MobileNetV2 vs ViT-Small", "Trains both on the same split and writes the comparison report "
         "(about 30 + 60 min on CPU).", ["-m", "cloudsense.compare", "--models", "mobilenetv2", "vit-small",
                                         "--epochs", str(ep), "--retrain"], needs=[cfg["data"]["dir"]])
    seg_ep = st.number_input("Epochs for the U-Net", 1, 200, int(cfg["segmentation"]["epochs"]))
    step("Module B: U-Net", "Sky-coverage segmentation on SWIMSEG, split by day (about 9 min per epoch on CPU).",
         ["-m", "cloudsense.segmentation", "train", "--epochs", str(seg_ep)], needs=[cfg["segmentation"]["data_dir"]])
    step("Fine-tune on Bengaluru photos (cross-validated)", "5-fold by day from the Cloud-ImVN MobileNetV2; reports "
         "before/after accuracy (about 1 hour).", ["-m", "cloudsense.finetune", "--own", "data/bengaluru", "--base",
                                                   "runs/mobilenetv2/best.pt", "--epochs", "10", "--tta", "--no-final",
                                                   "--out", "runs/ft_mnv2_e10"],
         needs=["data/bengaluru/labels.csv", "runs/mobilenetv2/best.pt", cfg["data"]["dir"]])
    step("Module C: build-up LSTM (skipped in this release)", "Code is ready; needs fixed-camera time-lapse frames in "
         "data/seqs/<day>/ (one folder per sequence).",
         ["-m", "cloudsense.buildup", "train", "--data", "data/seqs"], needs=["data/seqs"])

    st.subheader("Logs")
    if not jobs():
        st.caption("No jobs started yet in this session. Older logs are in logs/jobs/.")

    @st.fragment(run_every=3)
    def live_logs():
        for name, j in reversed(list(jobs().items())):
            with st.expander(f"{name} - {job_status(name)}", expanded=j["proc"].poll() is None):
                st.caption(j["cmd"])
                st.code(tail(j["log"]) or "(starting...)", language=None)
                if j["proc"].poll() is None and st.button("Stop", key=f"stop_{name}"):
                    j["proc"].terminate()

    live_logs()


# ---------------------------------------------------------------- Results
elif page == "Results":
    st.title("Results")
    st.caption("Everything in results/ - the numbers quoted in the README.")
    folders = sorted(p for p in (ROOT / "results").rglob("*") if p.is_dir() and any(p.glob("*.*")))
    names = [str(p.relative_to(ROOT / "results")) for p in folders]
    if not names:
        st.info("No results yet.")
    else:
        pick = st.selectbox("Experiment", names)
        f = ROOT / "results" / pick
        for md in sorted(f.glob("*.md")):
            st.markdown(md.read_text(encoding="utf-8"))
        pngs = sorted(f.glob("*.png"))
        for i in range(0, len(pngs), 2):
            cols = st.columns(2)
            for c, p in zip(cols, pngs[i:i + 2]):
                c.image(str(p), caption=p.name, width="stretch")
        for js in sorted(f.glob("*.json")):
            with st.expander(js.name):
                st.json(json.loads(js.read_text(encoding="utf-8")))


# ---------------------------------------------------------------- Bengaluru labels
elif page == "Bengaluru labels":
    st.title("Bengaluru photos and labels")
    lp = ROOT / "data" / "bengaluru" / "labels.csv"
    if not lp.exists():
        st.info("No data/bengaluru/labels.csv yet.")
    else:
        df = pd.read_csv(lp, dtype=str)
        counts = df["label"].value_counts()
        st.caption(" | ".join(f"{k.split('-', 1)[-1]}: {v}" for k, v in counts.items()))
        show = st.selectbox("Show", ["all"] + CLASSES + ["exclude"])
        view = df if show == "all" else df[df["label"] == show]
        st.write(f"{len(view)} photos. Change a label in the table, then press Save.")
        edited = st.data_editor(view[["name", "taken", "label"]], hide_index=True, width="stretch",
                                column_config={"label": st.column_config.SelectboxColumn(options=CLASSES + ["exclude"]),
                                               "name": st.column_config.TextColumn(disabled=True),
                                               "taken": st.column_config.TextColumn(disabled=True)}, key="ed")
        if st.button("Save labels"):
            changed = edited.set_index("name")["label"]
            new = df.set_index("name")
            diff = (new.loc[changed.index, "label"] != changed).sum()
            new.loc[changed.index, "label"] = changed
            backup = lp.with_name(f"labels_backup_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            backup.write_text(lp.read_text(encoding="utf-8"), encoding="utf-8")
            new.reset_index().to_csv(lp, index=False)
            st.success(f"Saved {diff} change(s). Old file kept as {backup.name}. Re-run the fine-tuning to update the scores.")
        n = st.slider("Photos to show", 12, 120, 36, 12)
        cols = st.columns(6)
        for i, r in enumerate(view.head(n).itertuples()):
            p = ROOT / "data" / "bengaluru" / "images" / f"{r.name}.jpg"
            if p.exists():
                cols[i % 6].image(str(p), caption=f"{r.name[6:]} {r.label.split('-', 1)[-1]}", width="stretch")
