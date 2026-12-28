"""The Quantization Lab. Convert in several ways, compare, look inside, pick one for the board."""
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from core import converter, quantlab
from ui.common import console, header, log, need_project, titlebar

SHORT = {"float32": "float32", "int8": "int8 board-safe", "int8_tf_default": "int8 TF default",
         "int8_per_tensor": "int8 per-tensor"}


def confusion_chart(cm, classes):
    rows = []
    for i, t in enumerate(classes):
        total = max(sum(cm[i]), 1)
        for j, p in enumerate(classes):
            rows.append({"true": t, "predicted": p, "count": cm[i][j], "share": cm[i][j] / total})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(x=alt.X("predicted:N", sort=classes), y=alt.Y("true:N", sort=classes))
    heat = base.mark_rect().encode(
        color=alt.Color("share:Q", scale=alt.Scale(range=["#1A1B1E", "#3D8FD6"], domain=[0, 1]), legend=None),
        tooltip=["true", "predicted", "count", alt.Tooltip("share:Q", format=".0%")])
    text = base.mark_text(fontSize=14, color="#E6E6E6").encode(text=alt.Text("count:Q"))
    return (heat + text).properties(height=60 + 45 * len(classes))


def layer_chart(layers):
    rows = []
    for k, e in enumerate(layers):
        rows.append({"#": k, "layer": e["layer"], "kind": e["kind"], "method": "per-channel", "SQNR (dB)": e["per_channel_db"]})
        rows.append({"#": k, "layer": e["layer"], "kind": e["kind"], "method": "per-tensor", "SQNR (dB)": e["per_tensor_db"]})
    df = pd.DataFrame(rows)
    lines = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=25)).encode(
        x=alt.X("#:Q", title="layer (input → output)"),
        y=alt.Y("SQNR (dB):Q", title="weight SQNR (dB), higher is better"),
        color=alt.Color("method:N", scale=alt.Scale(domain=["per-channel", "per-tensor"],
                                                    range=["#3D8FD6", "#E05252"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["layer", "kind", "method", "SQNR (dB)"])
    rule = alt.Chart(pd.DataFrame({"y": [20]})).mark_rule(strokeDash=[4, 4], color="#E0A030").encode(y="y:Q")
    return (lines + rule).properties(height=280)


def results_table(results, best):
    ref = results.get("float32", {}).get("accuracy")
    rows = []
    for v, r in results.items():
        acc = r.get("accuracy")
        rows.append({
            "Variant": SHORT.get(v, v) + ("  ★" if v == best else ""),
            "Size (KB)": f"{r['size_kb']:,.0f}",
            "Test accuracy": f"{acc:.1%}" if acc is not None else "-",
            "vs float32": f"{(acc - ref) * 100:+.1f} pts" if acc is not None and ref is not None and v != "float32" else "",
            "Agrees with float": f"{r['agreement']:.1%}" if "agreement" in r else "-",
            "Output drift": f"{r['drift']:.3f}" if "drift" in r else "-",
            "Board check": "PASS" if not r["issues"] else "FAIL",
        })
    return rows


def render():
    titlebar()
    header("Quantization", "Quantization Lab")
    project = need_project()
    if not project.has_model():
        st.info("Train a model first on **Training**.")
        console()
        st.stop()
    m = project.metrics()
    classes = m["classes"]
    n_test = len(converter.test_items(project))

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**Conversion variants**")
        with st.form("lab_form", border=False):
            chosen = []
            for v, text in converter.VARIANTS.items():
                if st.checkbox(SHORT[v], value=True, help=text, key=f"lab_{v}"):
                    chosen.append(v)
            st.caption(f"Each variant is converted to TensorFlow Lite and run on the **{n_test} test images**, "
                       "the same way the board runs it (int8 input and output, batch size 1).")
            run = st.form_submit_button("Run Quantization Lab", type="primary", width="stretch")

    with st.container(border=True):
        st.markdown("**Lab log**")
        slot_log = st.empty()

    if run:
        if not chosen:
            log("Quantization Lab: tick at least one variant.", "ERROR")
            st.rerun()
        if n_test == 0:
            log("Quantization Lab: no test images. Re-split the dataset on Data capture.", "WARNING")
        lines = []

        def say(text):
            lines.append(text)
            slot_log.code("\n".join(lines[-30:]), language=None, height=300)

        try:
            with st.spinner("Converting and testing..."):
                lab = quantlab.run(project, chosen, say)
            best = quantlab.recommend(lab["results"])
            log(f"Quantization Lab done ({len(chosen)} variants)." + (f" Recommended: {SHORT[best]}." if best else ""))
            st.rerun()
        except Exception as e:
            say(f"ERROR: {e}")
            log(f"Quantization Lab failed: {e}", "ERROR")
            console()
            st.stop()

    lab = project.metrics().get("lab")
    if not lab:
        with right.container(border=True):
            st.markdown("**Results**")
            st.caption("Pick the variants and click **Run Quantization Lab**.")
        slot_log.caption("The log appears here while the lab runs.")
        console()
        return

    results = lab["results"]
    best = quantlab.recommend(results)
    deploy_variant = project.config()["deployment"]["variant"]
    slot_log.code("\n".join(lab["log"]), language=None, height=300)

    with right.container(border=True):
        st.markdown("**Results**")
        st.dataframe(results_table(results, best), hide_index=True, width="stretch")
        for v, r in results.items():
            for msg in r["issues"]:
                st.caption(f"⚠ **{SHORT[v]}**: {msg}")
        if best:
            st.caption(f"★ Recommended for the board: **{SHORT[best]}** (passes the board check, best accuracy). "
                       f"Chosen for the board: **{SHORT.get(deploy_variant, deploy_variant)}**.")
        options = [v for v, r in results.items() if not r["issues"]]
        if options:
            c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
            pick = c1.selectbox("Model to export", options,
                                format_func=lambda v: SHORT.get(v, v) + ("  ★ recommended" if v == best else ""),
                                index=options.index(deploy_variant) if deploy_variant in options
                                else options.index(best) if best in options else 0,
                                help="The file used on Benchmark & export (zip and Copy to board). "
                                     "Only variants that pass the board check are listed.")
            label = "✓ Chosen for export" if pick == deploy_variant else "Use for export"
            if c2.button(label, width="stretch", disabled=pick == deploy_variant,
                         type="secondary" if pick == deploy_variant else "primary"):
                project.update_config("deployment", variant=pick)
                log(f"Export will use: {SHORT[pick]}.")
                st.session_state["variant_set"] = SHORT[pick]
                st.rerun()
            tags = []
            if pick == best:
                tags.append(":orange-badge[★ Recommended for the board]")
            elif best:
                tags.append(f":gray-badge[Recommended: {SHORT[best]}]")
            tags.append(":green-badge[✓ Will be exported]" if pick == deploy_variant
                        else ":blue-badge[Click Use for export to choose it]")
            st.markdown(" ".join(tags))
            done = st.session_state.pop("variant_set", None)
            if done:
                st.success(f"✓ **{done}** will be exported. Go to **Benchmark & export** to download it or copy it to the board.")

    with st.container(border=True):
        st.markdown("**Inside the model: weight error per layer**")
        st.caption("Each convolution and Dense layer quantized to int8 two ways: one scale per output channel "
                   "(blue) or one scale for the whole layer (red). Below the dashed line (20 dB) a layer loses "
                   "a lot of information.")
        st.altair_chart(layer_chart(lab["layers"]), width="stretch")
        worst = sorted(lab["layers"], key=lambda e: e["per_tensor_db"])[:8]
        st.markdown("**Most damaged layers with per-tensor quantization**")
        st.dataframe([{"Layer": e["layer"], "Type": e["kind"], "Per-channel (dB)": e["per_channel_db"],
                       "Per-tensor (dB)": e["per_tensor_db"], "Channel range spread (max / median)": e["spread"]}
                      for e in worst], hide_index=True, width="stretch")
        st.caption("A large spread means some channels have much bigger weights than others. With one scale for "
                   "the whole layer, the small channels are rounded to almost nothing.")

    tested = [v for v in results if "accuracy" in results[v]]
    if not tested:
        console()
        return
    with st.container(border=True):
        st.markdown("**Details per variant**")
        v = st.selectbox("Variant", tested, format_func=SHORT.get,
                         index=tested.index(best) if best in tested else 0, label_visibility="collapsed")
        r = results[v]
        c1, c2 = st.columns([3, 2])
        with c1:
            st.caption("Confusion matrix (rows: true class, columns: predicted)")
            st.altair_chart(confusion_chart(r["confusion"], classes), width="stretch")
        with c2:
            st.caption("Per class")
            st.dataframe([{"Class": c, "Precision": f"{r['precision'][i]:.2f}", "Recall": f"{r['recall'][i]:.2f}",
                           "F1": f"{r['f1'][i]:.2f}"} for i, c in enumerate(classes)], hide_index=True,
                         width="stretch")
        if r.get("mistakes"):
            st.caption(f"Mistakes ({len(r['mistakes'])} shown): true → predicted (confidence)")
            items = converter.test_items(project)
            cols = st.columns(8)
            for k, mk in enumerate(r["mistakes"][:24]):
                with cols[k % 8]:
                    st.image(Image.open(items[mk["index"]][0]), width="stretch",
                             caption=f"{classes[mk['true']]} → {classes[mk['pred']]} ({mk['conf']:.2f})")
    console()