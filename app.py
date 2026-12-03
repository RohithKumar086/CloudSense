"""CloudSense demo.   streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from cloudsense.buildup import predict_sequence
from cloudsense.predict import analyze

st.set_page_config(page_title="CloudSense", page_icon=":cloud:", layout="centered")
st.title("CloudSense")
st.caption("Cloud type, cloud coverage and a build-up check from ground-level sky photos.")

with st.sidebar:
    ckpt = st.text_input("Classifier checkpoint", "runs/cnn/best.pt")
    bu = st.text_input("Build-up model", "runs/buildup/buildup.pt")
    fisheye = st.checkbox("Fisheye / all-sky camera", help="Ignore everything outside the circle in the middle")

tab1, tab2 = st.tabs(["Single photo", "Time-lapse build-up"])

with tab1:
    up = st.file_uploader("Upload a sky photo", type=["jpg", "jpeg", "png"], key="one")
    if up:
        from PIL import Image
        img = Image.open(up)
        with st.spinner("Looking at the sky..."):
            r = analyze(img, ckpt, fisheye=fisheye)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Your photo", use_container_width=True)
        c2.image(r["overlay"], caption="Cloud pixels in red", use_container_width=True)
        m1, m2 = st.columns(2)
        m1.metric("Cloud coverage", f"{r['coverage_percent']}%")
        m2.metric("Oktas", f"{r['oktas']} / 8")
        st.caption("Coverage is colour-based and assumes the picture is almost all sky. Ground, trees, sea, "
                   "black-and-white photos, sunsets and thin contrails will throw it off.")
        if r["types"]:
            st.subheader(r["types"][0][0])
            for name, p in r["types"]:
                st.progress(min(p, 1.0), text=f"{name}  {p:.0%}")
            if r["hint"]:
                st.info(r["hint"])
        else:
            st.warning(f"No trained classifier found at `{ckpt}` - showing coverage only. Train one first (see README).")

with tab2:
    st.write("Upload the last several frames of a time-lapse, evenly spaced in time (named so they sort in order).")
    ups = st.file_uploader("Frames", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="many")
    if ups and st.button("Check build-up"):
        if not Path(bu).exists():
            st.error(f"No build-up model at `{bu}`. Train one with `python -m cloudsense.buildup train` first.")
        else:
            with tempfile.TemporaryDirectory() as d:
                paths = []
                for f in sorted(ups, key=lambda f: f.name):
                    p = Path(d) / f.name
                    p.write_bytes(f.getvalue())
                    paths.append(p)
                try:
                    res = predict_sequence(paths, bu)
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.subheader(f"Next {res['horizon_frames']} frames: {res['label']}")
                    st.bar_chart(res["probs"])
                    st.line_chart(res["coverage_series"])
                    st.caption("Line: measured cloud coverage over the frames you gave.")
