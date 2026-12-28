"""Live test: try the trained model on the PC with pictures, the PC webcam or the OpenMV camera."""
import random

import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image, ImageDraw

from core import converter, predictor
from ui.common import console, header, log, need_project, titlebar


def square_overlay(img):
    """Draw the centre square the model sees."""
    img = img.convert("RGB").copy()
    w, h = img.size
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    ImageDraw.Draw(img).rectangle((x0, y0, x0 + s - 1, y0 + s - 1), outline=(61, 143, 214), width=3)
    return img


def prob_chart(classes, probs):
    df = pd.DataFrame({"class": classes, "probability": probs})
    return alt.Chart(df).mark_bar(color="#3D8FD6").encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title=None),
        y=alt.Y("class:N", sort="-x", title=None),
        tooltip=["class", alt.Tooltip("probability:Q", format=".3f")]).properties(height=28 * len(classes) + 20)


def show_result(classes, probs, ms, threshold, slot=None, truth=None):
    target = slot or st
    best = max(range(len(probs)), key=lambda k: probs[k])
    name = classes[best] if probs[best] >= threshold else "uncertain"
    color = "#8E959E" if name == "uncertain" else "#4CAF50"
    mark = ""
    if truth is not None and name != "uncertain":
        ok = name == truth
        color = "#4CAF50" if ok else "#E05252"
        mark = " ✓" if ok else f" ✗ (true: {truth})"
    with target.container():
        st.markdown(f"<div style='font-size:1.6rem;font-weight:600;color:{color}'>{name}{mark}</div>"
                    f"<div style='color:#8E959E;font-size:0.85rem'>confidence {probs[best]:.1%} · "
                    f"{classes[best]} is the top class · {ms:.1f} ms on the PC</div>", unsafe_allow_html=True)
        st.altair_chart(prob_chart(classes, probs), width="stretch")


def pictures_tab(project, key, classes, threshold):
    files = st.file_uploader("Pictures to classify", type=["jpg", "jpeg", "png", "bmp"],
                             accept_multiple_files=True, key="lt_files")
    b1, b2, b3 = st.columns([1.3, 0.6, 4], vertical_alignment="center")
    if b1.button("🎲 Pick 4 random test images", width="stretch"):
        items = converter.test_items(project)
        st.session_state["lt_random"] = random.sample(items, min(4, len(items)))
    if b2.button("Clear", width="stretch", disabled=not st.session_state.get("lt_random")):
        st.session_state.pop("lt_random", None)
    b3.caption("…or let the app pick images from your test set (never used in training); their true class is shown.")
    pics = [(f.name, Image.open(f), None) for f in files or []]
    pics += [(p.split("\\")[-1].split("/")[-1], Image.open(p), lab) for p, lab in st.session_state.get("lt_random", [])]
    if not pics:
        return
    cols = st.columns(min(4, len(pics)))
    for k, (name, img, truth) in enumerate(pics):
        with cols[k % len(cols)].container(border=True):
            st.image(square_overlay(img), width="stretch", caption=name + (f" · true: {truth}" if truth else ""))
            probs, ms = predictor.predict(project, key, img)
            show_result(classes, probs, ms, threshold, truth=truth)


def live(project, key, classes, threshold, grab, source):
    run = st.toggle("Run live", value=False, key=f"lt_run_{source}")
    if not run:
        if source == "webcam":
            predictor.webcam_close()
        st.caption("Turn on **Run live** to classify the camera image continuously.")
        return

    @st.fragment(run_every=0.3)
    def loop():
        img = grab()
        if img is None:
            st.caption("Waiting for a frame...")
            return
        probs, ms = predictor.predict(project, key, img)
        c1, c2 = st.columns([3, 2])
        c1.image(square_overlay(img), width="stretch", caption="Only the blue square goes into the model")
        with c2:
            show_result(classes, probs, ms, threshold)
            st.caption(f"PC inference: {ms:.1f} ms (the board is slower: see Benchmark & export)")

    loop()


def render():
    titlebar()
    header("Model", "Live test")
    project = need_project()
    if not project.has_model():
        st.info("Train a model first on **Training**.")
        console()
        st.stop()
    m = project.metrics()
    classes = m["classes"]
    threshold = float(project.config()["deployment"]["threshold"])

    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        options = predictor.sources(project)
        key = c1.selectbox("Model to test", [k for k, _ in options], format_func=dict(options).get,
                           help="Run the Quantization Lab to add the TFLite versions (int8 is what the board runs).")
        c2.caption(f"Classes: {', '.join(classes)}  \nBelow {threshold:.0%} confidence the answer is 'uncertain' "
                   "(threshold set in Benchmark & export).")

    t1, t2 = st.tabs(["Pictures", "PC webcam"])
    with t1:
        pictures_tab(project, key, classes, threshold)
    with t2:
        if not predictor.webcam_available():
            st.warning("The PC webcam needs OpenCV. In the conda terminal: `pip install opencv-python`, "
                       "then restart the app.")
        else:
            idx = st.number_input("Webcam number (0 = built-in, 1 = USB...)", 0, 5, 0, key="lt_cam_idx")
            live(project, key, classes, threshold, lambda: predictor.webcam_frame(int(idx)), "webcam")
    console()