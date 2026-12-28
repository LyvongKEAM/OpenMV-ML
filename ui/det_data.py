"""Detection data: import a labelled YOLO dataset (zip or existing folder), see counts and sample boxes."""
import os

import streamlit as st
from PIL import Image, ImageDraw

from core import detect
from ui.common import console, header, log, need_project, titlebar

COLORS = [(230, 60, 60), (60, 140, 230), (60, 190, 90), (230, 170, 40), (170, 80, 210), (40, 190, 190)]


def draw_boxes(path, boxes, classes, width=260):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    for c, cx, cy, w, h in boxes:
        col = COLORS[c % len(COLORS)]
        x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        d.rectangle([x1, y1, x2, y2], outline=col, width=max(2, W // 160))
        d.text((x1 + 3, max(0, y1 - 12)), classes[c] if c < len(classes) else str(c), fill=col)
    im.thumbnail((width, width))
    return im


def scan_result(project, info):
    """Show what the scan found and let the user choose the classes to keep."""
    import pandas as pd
    st.markdown(f"**Found: {info['format']}** · {info['total']:,} images "
                f"({', '.join(f'{k} {v:,}' for k, v in info['images'].items())})")
    if info.get("note"):
        st.caption("ℹ " + info["note"])
    rows = sorted((dict(keep=False, name=c, original=c, boxes=n) for c, n in zip(info["classes"], info["counts"])
                   if n > 0), key=lambda r: -r["boxes"])
    for r in rows:                       # small datasets: keep everything; big ones (COCO, 80 classes): you choose
        r["keep"] = len(rows) <= 10
    if len(rows) > 10:
        st.caption("Many classes: tick the ones your model should detect (sorted by number of boxes).")
    df = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(400, 38 + 35 * len(rows)),
                        column_config={"keep": st.column_config.CheckboxColumn("Keep"),
                                       "name": st.column_config.TextColumn("Name (editable)"),
                                       "original": None,
                                       "boxes": st.column_config.NumberColumn("Boxes", disabled=True)},
                        key=f"classes_{info['root']}")
    keep_rows = df[df["keep"]]
    c1, c2 = st.columns(2)
    val_share = c1.slider("Validation share (if there is no val split)", 0.05, 0.3, 0.15, 0.05)
    background = c2.slider("Keep images without these objects", 0.0, 0.3, 0.0, 0.05,
                           help="A few background images (no box) teach the model fewer false alarms.")
    if keep_rows.empty:
        st.caption("Tick at least one class to keep.")
        return
    from core import datasets
    renamed = dict(zip(keep_rows["original"], keep_rows["name"]))
    keep_orig = list(keep_rows["original"])
    in_place = detect.can_use_in_place(info, keep_orig) and all(k == v for k, v in renamed.items())
    st.caption(("The folder is already YOLO with these classes: it is used **in place** (nothing copied)."
                if in_place else "The app writes a YOLO copy with only these classes into the project "
                "(images are hard-linked when on the same drive, so it is fast and takes no extra space)."))
    if st.button(f"Import {len(keep_orig)} class{'es' if len(keep_orig) > 1 else ''}: "
                 f"{', '.join(renamed[k] for k in keep_orig)}", type="primary", width="stretch"):
        msgs = []
        try:
            with st.spinner("Writing the dataset (big datasets take a few minutes)..."):
                if not in_place:
                    info = dict(info, classes=[renamed.get(c, c) for c in info["classes"]])
                detect.apply_dataset(project, info, [renamed[k] for k in keep_orig], val_share, background,
                                     msgs.append)
            for m in msgs:
                log(m)
            st.session_state.pop("det_scan", None)
            st.rerun()
        except Exception as e:
            log(f"Import failed: {e}", "ERROR")
            st.error(str(e))


def render():
    titlebar()
    header("Data", "Detection dataset")
    project = need_project()
    det = detect.settings(project)
    from core import datasets

    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Import a labelled dataset (any common format)**")
            st.caption("The format is found automatically: **YOLO txt** (images + labels folders, any split names "
                       "like train2017, or images and .txt side by side), **COCO JSON** and **Pascal VOC XML**. "
                       "You then choose which classes to keep; the app converts the rest.")
            tab_folder, tab_zip = st.tabs(["Use a folder on this PC", "Upload a zip"])
            with tab_folder:
                folder = st.text_input("Dataset folder", value=det["dataset_dir"],
                                       placeholder=r"D:\...\yolo_nano\datasets\coco")
                if st.button("Scan folder", type="primary", width="stretch", disabled=not folder):
                    msgs = []
                    try:
                        with st.spinner("Looking at the dataset (reading every label file can take a minute)..."):
                            st.session_state["det_scan"] = datasets.scan(folder.strip().strip('"'), msgs.append)
                    except Exception as e:
                        st.session_state.pop("det_scan", None)
                        log(f"Scan: {e}", "ERROR")
                        st.error(str(e))
            with tab_zip:
                up = st.file_uploader("Dataset zip", type=["zip"], label_visibility="collapsed")
                st.caption("Up to 4 GB after restarting the app with the new config. For very big datasets, "
                           "unzip it yourself and use the folder tab.")
                if up is not None and st.button("Unzip and scan", type="primary", width="stretch"):
                    msgs = []
                    try:
                        with st.spinner("Unzipping and looking at the dataset..."):
                            st.session_state["det_scan"] = datasets.scan(detect.extract_zip(project, up, msgs.append),
                                                                         msgs.append)
                    except Exception as e:
                        st.session_state.pop("det_scan", None)
                        log(f"Zip import: {e}", "ERROR")
                        st.error(str(e))
            info = st.session_state.get("det_scan")
            if info:
                scan_result(project, info)

    with right.container(border=True):
        st.markdown("**Dataset in this project**")
        if not det["classes"]:
            st.caption("No dataset yet. Scan a folder or a zip on the left, choose the classes, and import.")
        else:
            s = detect.stats(project)
            src = det["dataset_dir"] or os.path.join(project.path, "detect")
            k1, k2, k3 = st.columns(3)
            k1.metric("Classes", len(det["classes"]))
            k2.metric("Train images", f"{s['train']['images']:,}")
            k3.metric("Validation images", f"{s['val']['images']:,}")
            st.dataframe([{"Class": c, "Boxes (train)": s["train"]["boxes"][i], "Boxes (val)": s["val"]["boxes"][i]}
                          for i, c in enumerate(det["classes"])], hide_index=True, width="stretch")
            low = [c for i, c in enumerate(det["classes"]) if s["train"]["boxes"][i] < 100]
            if low:
                st.caption("⚠ Few boxes for: " + ", ".join(low) + ". A few hundred boxes per class is a good start.")
            st.caption(f"Folder: {src}" + ("  (used in place)" if det["dataset_dir"] else ""))
            if st.button("Recount"):
                detect.stats(project, refresh=True)
                st.rerun()

    if det["classes"]:
        with st.container(border=True):
            st.markdown("**Sample images with their boxes**")
            items = detect.samples(project, 6)
            cols = st.columns(6)
            for col, (path, boxes) in zip(cols, items):
                col.image(draw_boxes(path, boxes, det["classes"]), caption=f"{len(boxes)} boxes")
    console()
