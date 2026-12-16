"""CloudSense demo (DemoApp in the LLD class diagram).   streamlit run app.py

DemoApp.run(photo or frames) -> InferenceService, which loads the models registered in runs/registry.json once.
"""
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from cloudsense.inference import InferenceService

st.set_page_config(page_title="CloudSense", page_icon=":cloud:", layout="centered")
st.title("CloudSense")
st.caption("Cloud type, cloud coverage and a build-up check from ground-level sky photos.")


class DemoApp:
    def __init__(self, service):
        self.service = service

    def run(self, x):
        """A single photo -> predict_image; a list of frames -> predict_sequence."""
        if isinstance(x, (list, tuple)):
            return self.service.predict_sequence(x)
        return self.service.predict_image(x)


@st.cache_resource
def get_app(config, backend, clf, seg, bu, fisheye):
    return DemoApp(InferenceService(config, classifier=clf or None, segmenter=seg or None, buildup=bu or None,
                                    backend=backend, fisheye=fisheye))


with st.sidebar:
    config = st.text_input("Config file", "config.yaml")
    backend = st.radio("Cloud-type model", ["ensemble", "cnn", "vit"], horizontal=True,
                       format_func=lambda b: {"ensemble": "Both (best)", "cnn": "MobileNetV2 (A)", "vit": "ViT-Small (D)"}[b])
    st.caption("Leave the paths empty to use the models in runs/registry.json.")
    clf = st.text_input("Classifier checkpoint (Module A)", "")
    seg = st.text_input("U-Net checkpoint (Module B)", "")
    bu = st.text_input("Build-up model (Module C)", "")
    fisheye = st.checkbox("Fisheye / all-sky camera", help="Ignore everything outside the circle in the middle")
    app = get_app(config, backend, clf, seg, bu, fisheye)
    info = app.service.model_info()
    tc = info["type_classifier"]
    st.write(f"{'✅' if tc else '⚪'} type: {tc['backend'] if tc else 'not trained yet'}")
    st.write(f"{'✅' if info['coverage']['checkpoint'] else '⚪'} coverage: {info['coverage']['method']}")
    st.write(f"{'✅' if info['buildup'] else '⚪'} build-up: {'ready' if info['buildup'] else 'not trained yet'}")

tab1, tab2 = st.tabs(["Single photo", "Time-lapse build-up"])

with tab1:
    up = st.file_uploader("Upload a sky photo", type=["jpg", "jpeg", "png"], key="one")
    if up:
        img = Image.open(up).convert("RGB")
        with st.spinner("Looking at the sky..."):
            r = app.run(img)
        cols = st.columns(3 if r["gradcam"] is not None else 2)
        cols[0].image(img, caption="Your photo", width="stretch")
        cols[1].image(r["overlay"], caption=f"Cloud pixels in red ({'U-Net' if r['coverage_method'] == 'unet' else 'colour threshold'})",
                      width="stretch")
        if r["gradcam"] is not None:
            cols[2].image(r["gradcam"], caption="Grad-CAM: where the model looked", width="stretch")
        m1, m2 = st.columns(2)
        m1.metric("Cloud coverage", f"{r['coverage_percent']}%")
        m2.metric("Oktas", f"{r['oktas']} / 8")
        if r["coverage_method"] != "unet":
            st.caption("No U-Net registered yet, so coverage uses the colour threshold. That assumes the picture is "
                       "almost all sky: ground, trees, sea and black-and-white photos will throw it off.")
        if r["types"]:
            st.subheader(r["types"][0][0])
            for name, p in r["types"]:
                st.progress(min(p, 1.0), text=f"{name}  {p:.0%}")
            if r["hint"]:
                st.info(r["hint"])
            if r.get("genus"):
                st.markdown("**Cloud type by name** (CCSN, 11 types - about 50% accurate, so treat it as a suggestion)")
                for name, p in r["genus"]:
                    st.progress(min(p, 1.0), text=f"{name}  {p:.0%}")
        else:
            st.warning("No trained classifier found - showing coverage only. Train one first (see README).")
        from cloudsense.report import make_report
        st.download_button("Download PDF report (A4)", make_report([(up.name, img, r)], app.service),
                           f"CloudSense_{Path(up.name).stem}.pdf", "application/pdf")

with tab2:
    st.write("Upload the last several frames of a time-lapse, evenly spaced in time (named so they sort in order).")
    ups = st.file_uploader("Frames", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="many")
    if ups and st.button("Check build-up"):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for f in sorted(ups, key=lambda f: f.name):
                p = Path(d) / f.name
                p.write_bytes(f.getvalue())
                paths.append(p)
            try:
                res = app.run(paths)
            except (ValueError, FileNotFoundError) as e:
                st.error(str(e))
            else:
                st.subheader(f"Next {res['horizon_frames']} frames: {res['label']}")
                if res.get("hint"):
                    st.info(res["hint"])
                st.bar_chart(res["probs"])
                st.line_chart(res["coverage_series"])
                st.caption("Line: measured cloud coverage over the frames you gave.")
