"""Detection live test: run the int8 detector on the PC with pictures, the PC webcam or the OpenMV camera."""
import os
import random
import time

import streamlit as st
from PIL import Image, ImageDraw

from core import detect, predictor
from ui.common import console, header, log, need_project, titlebar
from ui.det_data import COLORS


def draw(image, boxes, classes, truth=None):
    """Predicted boxes (thick, coloured, with score) and optional true boxes (thin, white)."""
    im = image.convert("RGB").copy()
    W, H = im.size
    d = ImageDraw.Draw(im)
    lw = max(2, W // 160)
    for c, cx, cy, w, h in truth or []:
        d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                    outline=(235, 235, 235), width=1)
    for s, label, x1, y1, x2, y2 in boxes:
        col = COLORS[classes.index(label) % len(COLORS)] if label in classes else COLORS[0]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        d.rectangle([x1, max(0, y1 - 14), x1 + 7 * len(f"{label} {s:.2f}") + 6, max(14, y1)], fill=col)
        d.text((x1 + 3, max(0, y1 - 13)), f"{label} {s:.2f}", fill=(255, 255, 255))
    return im


def run(project, image, conf):
    t0 = time.perf_counter()
    boxes = detect.predict_image(project, image, conf)
    return boxes, (time.perf_counter() - t0) * 1000


def summary(boxes, ms):
    if boxes:
        names = ", ".join(f"{label} {s:.2f}" for s, label, *_ in sorted(boxes, reverse=True)[:6])
        st.markdown(f"**{len(boxes)} object(s):** {names}")
    else:
        st.markdown("**No object found** above the threshold")
    st.caption(f"{ms:.0f} ms on the PC (the board takes about 4 s per frame at 224)")


def pictures_tab(project, classes, conf):
    files = st.file_uploader("Pictures to test", type=["jpg", "jpeg", "png", "bmp"],
                             accept_multiple_files=True, key="dl_files")
    b1, b2, b3 = st.columns([1.3, 0.6, 4], vertical_alignment="center")
    if b1.button("🎲 Pick 4 random validation images", width="stretch"):
        picks = detect.samples(project, n=4, split="val")
        random.shuffle(picks)
        st.session_state["dl_random"] = picks
        if not picks:
            st.warning("No validation images found: import the dataset on the **Dataset** page first.")
    if b2.button("Clear", width="stretch", disabled=not st.session_state.get("dl_random")):
        st.session_state.pop("dl_random", None)
    b3.caption("…or let the app pick images from your validation set; their true boxes are drawn in thin white lines.")
    pics = [(f.name, Image.open(f), None) for f in files or []]
    pics += [(os.path.basename(p), Image.open(p), gt) for p, gt in st.session_state.get("dl_random", [])]
    if not pics:
        return
    cols = st.columns(min(4, len(pics)))
    for k, (name, img, gt) in enumerate(pics):
        with cols[k % len(cols)].container(border=True):
            boxes, ms = run(project, img, conf)
            st.image(draw(img, boxes, classes, gt), width="stretch", caption=name)
            summary(boxes, ms)


def live(project, classes, conf, grab, source):
    on = st.toggle("Run live", value=False, key=f"dl_run_{source}")
    if not on:
        if source == "webcam":
            predictor.webcam_close()
        st.caption("Turn on **Run live** to detect objects in the camera image continuously.")
        return

    @st.fragment(run_every=0.5)
    def loop():
        img = grab()
        if img is None:
            st.caption("Waiting for a frame...")
            return
        boxes, ms = run(project, img, conf)
        c1, c2 = st.columns([3, 2])
        c1.image(draw(img, boxes, classes), width="stretch",
                 caption="The whole frame is squeezed to the model size, like ml.Model on the board")
        with c2:
            summary(boxes, ms)

    loop()


def render():
    titlebar()
    header("Model", "Live test (object detection)")
    project = need_project()
    det = detect.settings(project)
    classes = det["classes"]
    if not os.path.exists(detect.tflite_path(project)):
        st.info("Export the int8 model first on **Quantization Lab** (Export int8). "
                "The live test runs the same int8 file that goes on the board.")
        console()
        st.stop()

    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        conf = c1.slider("Score threshold", 0.05, 0.9, float(det.get("conf", 0.25)), 0.05,
                         help="Boxes below this score (object × class) are hidden.")
        c2.caption(f"Model: int8 detector ({os.path.getsize(detect.tflite_path(project)) / 1e6:.2f} MB) · "
                   f"classes: {', '.join(classes)}  \nRuns on the PC with the board's int8 file, so the boxes "
                   "match what the board finds (the board is just much slower).")

    t1, t2 = st.tabs(["Pictures", "PC webcam"])
    with t1:
        pictures_tab(project, classes, conf)
    with t2:
        if not predictor.webcam_available():
            st.warning("The PC webcam needs OpenCV. In the conda terminal: `pip install opencv-python`, "
                       "then restart the app.")
        else:
            idx = st.number_input("Webcam number (0 = built-in, 1 = USB...)", 0, 5, 0, key="dl_cam_idx")
            live(project, classes, conf, lambda: predictor.webcam_frame(int(idx)), "webcam")
    console()