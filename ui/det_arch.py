"""Detection architecture: base model, input size and training mode."""
import streamlit as st

from core import detect
from ui.common import console, header, log, need_project, titlebar


def render():
    titlebar()
    header("Model", "Architecture (object detection)")
    project = need_project()
    det = detect.settings(project)

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**1 · Base model**")
        keys = list(detect.DET_ARCH)
        model = st.radio("Base model", keys, index=keys.index(det["model"]) if det["model"] in keys else 0,
                         format_func=lambda k: f"{detect.DET_ARCH[k]['name']} · {detect.DET_ARCH[k]['family']}",
                         label_visibility="collapsed")
        a = detect.DET_ARCH[model]

        st.markdown("**2 · Input**")
        sizes = detect.allowed_sizes(model)
        size = st.select_slider("Image size (pixels, square)", sizes,
                                value=det["image_size"] if det["image_size"] in sizes else a["default_size"])
        st.caption("Bigger finds smaller objects but is slower on the board: time grows with size². "
                   "224 is the size measured on the H7 Plus (about 4 s per frame).")

        st.markdown("**3 · Training mode**")
        modes = list(detect.MODES)
        mode = st.radio("Training mode", modes, index=modes.index(det["mode"]), horizontal=True,
                        format_func=lambda k: detect.MODES[k]["name"], label_visibility="collapsed")
        st.caption(detect.MODES[mode]["help"])
        st.caption(f"Output: {len(det['classes'])} classes ({', '.join(det['classes']) or 'import a dataset first'})")

    new = dict(model=model, image_size=size, mode=mode)
    with right.container(border=True):
        st.markdown("**Summary**")
        st.markdown(f"`{detect.describe({**det, **new})}`")
        st.caption(a["note"])
        st.markdown("**Detection base models**")
        st.dataframe([{"Base model": v["name"], "Pretrained": v["family"], "Sizes": ", ".join(map(str, v["sizes"])),
                       "On the H7 Plus": v["board"]} for v in detect.DET_ARCH.values()],
                     hide_index=True, width="stretch")
        st.markdown("**Tested and not offered**")
        st.dataframe([
            {"Model": "YOLOv8n (192)", "Result on the H7 Plus": "loads from ROMFS, board disconnects during inference"},
            {"Model": "YOLOv5nu (192)", "Result on the H7 Plus": "one frame in 5.6 s, then the board disconnects"},
        ], hide_index=True, width="stretch")
        st.markdown("**Training modes**")
        st.dataframe([{"Mode": m["name"], "What it does": m["help"]} for m in detect.MODES.values()],
                     hide_index=True, width="stretch")

    c1, c2 = st.columns([1, 4])
    if c1.button("Save architecture", type="primary", width="stretch"):
        changed = any(det[k] != v for k, v in new.items())
        detect.update(project, **new)
        log(f"Architecture saved: {detect.describe({**det, **new})}.")
        if changed and detect.has_model(project):
            log("The architecture changed: train again to use it.", "WARNING")
        st.session_state["arch_saved"] = (detect.describe({**det, **new}), changed and detect.has_model(project))
        st.rerun()
    saved = st.session_state.pop("arch_saved", None)
    if saved:
        st.toast(f"Architecture saved: {saved[0]}", icon="✅")
        c2.success(f"✓ Saved: {saved[0]}" + ("  ·  train again to use it" if saved[1] else ""))
    else:
        c2.caption(f"Saved: {detect.describe(det)}")
    console()
