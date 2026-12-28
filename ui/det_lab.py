"""Detection Quantization Lab: export to int8 TFLite, check it fits the board, and check it on the PC."""
import os

import streamlit as st
from PIL import Image, ImageDraw

from core import detect
from ui.common import console, header, log, need_project, titlebar
from ui.det_data import COLORS


def export_settings():
    t = detect.tools()
    with st.expander("Export settings (WSL)", expanded=False):
        in_wsl = st.toggle("Export in WSL (needed on Windows: TFLite export does not run there)", t["export_in_wsl"])
        env = st.text_input("WSL conda env with TensorFlow", t["wsl_env"])
        conda_sh = st.text_input("conda.sh inside WSL", t["wsl_conda_sh"])
        st.caption(f"yolov5 folder (same as for training): {t['yolov5_dir'] or 'not set'} → in WSL: "
                   f"`{detect.to_wsl(t['yolov5_dir']) if t['yolov5_dir'] else '-'}`")
        if st.button("Save export settings"):
            detect.save_tools(export_in_wsl=in_wsl, wsl_env=env.strip(), wsl_conda_sh=conda_sh.strip())
            log("Export settings saved.")
            st.rerun()


def preview(project, conf):
    det = detect.settings(project)
    items = detect.samples(project, 4)
    cols = st.columns(4)
    for col, (path, gts) in zip(cols, items):
        im = Image.open(path).convert("RGB")
        d = ImageDraw.Draw(im)
        W, H = im.size
        for s, label, x1, y1, x2, y2 in detect.predict_image(project, im, conf):
            k = det["classes"].index(label) if label in det["classes"] else 0
            d.rectangle([x1, y1, x2, y2], outline=COLORS[k % len(COLORS)], width=max(2, W // 160))
            d.text((x1 + 3, max(0, y1 - 12)), f"{label} {s:.2f}", fill=COLORS[k % len(COLORS)])
        im.thumbnail((300, 300))
        col.image(im, caption=f"{len(gts)} labelled objects")


def render():
    titlebar()
    header("Quantization Lab", "int8 TFLite for the board")
    project = need_project()
    det = detect.settings(project)
    m = project.metrics()
    trained, exp = m.get("detect"), m.get("detect_export")

    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Export to int8**")
            st.caption("Full int8 TFLite (8-bit input and output) with yolov5's export.py, calibrated on your "
                       "validation images. Same format as OpenMV's own YOLOv5 model.")
            go = st.button("Export int8 model", type="primary", width="stretch", disabled=not detect.has_model(project))
            if not detect.has_model(project):
                st.caption("Train a detector first.")
        export_settings()

    with right.container(border=True):
        st.markdown("**Export log**")
        slot_log = st.empty()
        if go:
            lines = []

            def say(text):
                lines.append(text)
                slot_log.code("\n".join(lines[-25:]), language=None, height=300)

            try:
                with st.spinner("Exporting (the first time in WSL can take a few minutes)..."):
                    res = detect.export(project, say)
                log(f"Exported int8 model: {res['size_mb']} MB, board check {'passed' if res['board_ok'] else 'FAILED'}.")
                st.rerun()
            except Exception as e:
                say(f"ERROR: {e}")
                log(f"Export failed: {e}", "ERROR")
        elif not exp:
            slot_log.caption("The export output appears here.")
        else:
            slot_log.caption(f"Last export: {exp['when']}")

    if exp and os.path.exists(detect.tflite_path(project)):
        with st.container(border=True):
            st.markdown("**Board check**")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Board check", "PASS" if exp["board_ok"] else "FAIL")
            k2.metric("Size (ROMFS)", f"{exp['size_mb']} MB")
            k3.metric("Input", f"{exp['input']['dtype']} {exp['input']['shape'][1]}×{exp['input']['shape'][2]}")
            k4.metric("Output", f"{exp['output']['dtype']} {tuple(exp['output']['shape'][1:])}")
            for p in exp["problems"]:
                st.error(p)
            for w in exp["warnings"]:
                st.warning(w)
            st.dataframe([{"Operator": o, "On the board": ("⚠ risky in a detection head" if o in detect.RISKY_OPS
                                                           else "✓ supported") if o in detect.DET_OPS else "✗ missing"}
                          for o in exp["ops"]], hide_index=True, width="stretch", height=230)

        with st.container(border=True):
            st.markdown("**int8 model on the PC (same decoding as on the board)**")
            pc, o = exp["pc"], (trained or {}).get("overall", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Float mAP50 (training)", f"{o.get('map50', 0):.3f}" if o else "-")
            k2.metric("int8 recall", f"{pc['recall']:.0%}" if pc["recall"] is not None else "-")
            k3.metric("int8 precision", f"{pc['precision']:.0%}" if pc["precision"] is not None else "-")
            k4.metric("Images checked", pc["n_images"])
            st.dataframe([{"Class": c, "Objects": v["gt"], "Found (TP)": v["tp"], "Wrong boxes (FP)": v["fp"],
                           "Recall": v["recall"], "Precision": v["precision"]} for c, v in pc["per_class"].items()],
                         hide_index=True, width="stretch")
            st.caption(f"Score threshold {pc['conf']}, IoU {pc['iou']} on {pc['n_images']} validation images. "
                       "Recall = share of labelled objects found. Low precision often means duplicate boxes.")
            conf = st.slider("Preview score threshold", 0.05, 0.9, float(det["conf"]), 0.05)
            if conf != det["conf"]:
                detect.update(project, conf=conf)
            preview(project, conf)
            st.caption("Next: **Benchmark & export** (put the model in ROMFS and run it on the board).")
    console()
