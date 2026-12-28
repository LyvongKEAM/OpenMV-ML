"""Architecture: choose the base model, how it learns (training mode) and its input size."""
import streamlit as st

from core.trainer import (ARCH, DEFAULT_MODE, MODES, allowed_modes, check_impulse, describe_model,
                          effective_mode)
from ui.common import console, header, log, need_project, titlebar


def render():
    titlebar()
    header("Model", "Architecture")
    project = need_project()
    imp = project.config()["impulse"]
    classes = project.classes()

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**1 · Base model**")
        keys = list(ARCH)
        model = st.radio("Base model", keys, format_func=lambda k: f"{ARCH[k]['name']} · "
                         + ("ImageNet pretrained" if ARCH[k]["pretrained"] else "no pretrained weights"),
                         index=keys.index(imp["model"]) if imp["model"] in keys else 0, key="imp_model",
                         label_visibility="collapsed")
        a = ARCH[model]

        st.markdown("**2 · Input**")
        sizes = list(a["sizes"])
        if st.session_state.get("imp_size") not in sizes:
            st.session_state["imp_size"] = imp["image_size"] if imp["image_size"] in sizes else a["default_size"]
        size = st.select_slider("Image size (pixels)", sizes, key="imp_size")
        if a["alphas"]:
            if st.session_state.get("imp_alpha") not in a["alphas"]:
                st.session_state["imp_alpha"] = imp["alpha"] if imp["alpha"] in a["alphas"] else a["default_alpha"]
            alpha = st.select_slider("Width (alpha): smaller = faster, larger = more accurate",
                                     list(a["alphas"]), key="imp_alpha")
        else:
            alpha = imp["alpha"]
        if a["gray"]:
            color = st.radio("Color", ["rgb", "grayscale"], horizontal=True,
                             index=["rgb", "grayscale"].index(imp["color"]), key="imp_color")
        else:
            color = "rgb"

        st.markdown("**3 · Training mode**")
        probe = dict(image_size=size, color=color, model=model, alpha=alpha)
        modes = allowed_modes(probe)
        if st.session_state.get("imp_mode") not in modes:
            saved = imp.get("mode", DEFAULT_MODE)
            st.session_state["imp_mode"] = saved if saved in modes else modes[-1]
        mode = st.radio("Training mode", modes, format_func=lambda k: MODES[k]["name"], key="imp_mode",
                        horizontal=True, label_visibility="collapsed")
        st.caption(MODES[mode]["help"])
        if len(modes) == 1:
            why = (f"no ImageNet weights at {size}x{size}; pick one of {a['pretrained']}"
                   if a["pretrained"] else "this network has no pretrained weights")
            st.caption(f"Transfer learning and fine-tuning are not available: {why}.")
        st.caption(f"Output: {max(2, len(classes))} classes ({', '.join(classes) or 'none yet'})")

    new = dict(image_size=size, color=color, model=model, alpha=alpha, mode=mode)

    with right.container(border=True):
        st.markdown("**Summary**")
        st.markdown(f"`{describe_model(new)}`")
        st.caption(a["note"])
        st.markdown("**Base models**")
        st.dataframe([{"Base model": v["name"],
                       "Pretrained": "ImageNet" if v["pretrained"] else "no",
                       "Training modes": "scratch · transfer · fine-tune" if v["pretrained"] else "scratch only",
                       "Sizes": ", ".join(map(str, v["sizes"])),
                       "Width": ", ".join(map(str, v["alphas"])) if v["alphas"] else "fixed",
                       "Grayscale": "yes" if v["gray"] else "no"} for v in ARCH.values()],
                     hide_index=True, width="stretch")
        st.markdown("**Training modes**")
        st.dataframe([{"Mode": m["name"], "What it does": m["help"]} for m in MODES.values()],
                     hide_index=True, width="stretch")
        for w in check_impulse(new):
            st.caption("⚠ " + w)

    c1, c2 = st.columns([1, 4])
    if c1.button("Save architecture", type="primary", width="stretch"):
        old = {k: imp.get(k) for k in new}
        old["mode"] = effective_mode(imp)
        changed = new != old
        project.update_config("impulse", **new)
        log(f"Architecture saved: {describe_model(new)}.")
        if changed and project.has_model():
            log("The architecture changed: train again to use it.", "WARNING")
        st.session_state["arch_saved"] = (describe_model(new), changed and project.has_model())
        st.rerun()
    saved = st.session_state.pop("arch_saved", None)
    if saved:
        st.toast(f"Architecture saved: {saved[0]}", icon="✅")
        c2.success(f"✓ Saved: {saved[0]}" + ("  ·  train again to use it" if saved[1] else ""))
    else:
        c2.caption(f"Saved: {describe_model(imp)}")
    console()
