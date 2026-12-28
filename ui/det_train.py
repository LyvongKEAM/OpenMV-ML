"""Detection training: runs yolov5's train.py in your YOLO environment (GPU) and shows the progress live."""
import os

import streamlit as st

from core import detect
from ui.common import console, header, log, need_project, titlebar


def map_chart(history, slot):
    """Two charts side by side: validation scores (higher is better) and training losses (lower is better)."""
    if not history:
        return
    import pandas as pd
    ep = [h["epoch"] for h in history]
    with slot.container():
        c1, c2 = st.columns(2)
        c1.markdown("**Validation** · higher is better")
        c1.line_chart(pd.DataFrame({"mAP50": [h["map50"] for h in history],
                                    "mAP50-95": [h["map"] for h in history],
                                    "precision": [h["precision"] for h in history],
                                    "recall": [h["recall"] for h in history]}, index=ep),
                      color=["#3D8FD6", "#7FB3E6", "#E0A030", "#5CB85C"], height=240, x_label="epoch")
        c2.markdown("**Training loss** · lower is better")
        c2.line_chart(pd.DataFrame({"box": [h["box_loss"] for h in history],
                                    "objectness": [h["obj_loss"] for h in history],
                                    "class": [h["cls_loss"] for h in history]}, index=ep),
                      color=["#E05252", "#B07CE0", "#8E959E"], height=240, x_label="epoch")


def import_box(project):
    with st.expander("Use a run trained outside the app (e.g. in VS Code)"):
        st.caption("Pick the run folder made by the yolov5 repo's train.py, e.g. "
                   "`...\\yolo_nano\\yolov5\\runs\\train\\exp3`. The app copies `weights/best.pt` and reads "
                   "`results.csv` (curves) and `opt.yaml` (image size, mode). Then go on with Quantization Lab.")
        folder = st.text_input("Run folder", key="det_import_run",
                               placeholder=r"D:\M2_ESECA\...\yolo_nano\yolov5\runs\train\exp3")
        if st.button("Import this run", disabled=not folder.strip()):
            try:
                res = detect.import_run(project, folder)
                log(f"Imported run {folder}: {res['epochs']} epochs, mAP50 {res['overall']['map50']:.3f}.")
                st.session_state["det_import_ok"] = (f"✓ Imported: {res['epochs']} epochs at {res['image_size']}px, "
                                                     f"best mAP50 {res['overall']['map50']:.3f}")
                st.rerun()
            except Exception as e:
                st.error(str(e))
                log(f"Import run failed: {e}", "ERROR")


def show_log(lines, slot):
    slot.code("\n".join(lines[-400:]) if lines else "(empty)", language=None, height=360, wrap_lines=False)


def tools_box(where="train"):
    t = detect.tools()
    with st.expander("Tool settings (YOLO environment and yolov5 folder)",
                     expanded=bool(detect.check_tools(t))):
        py = st.text_input("Python of your YOLO env (PyTorch + CUDA)", t["yolo_python"], key=f"t_py_{where}",
                           placeholder=r"C:\Users\<you>\miniconda3\envs\yolo\python.exe")
        repo = st.text_input("yolov5 folder (git clone https://github.com/ultralytics/yolov5)", t["yolov5_dir"],
                             key=f"t_repo_{where}", placeholder=r"D:\...\yolo_nano\yolov5")
        if st.button("Save tool settings", key=f"t_save_{where}"):
            detect.save_tools(yolo_python=py.strip().strip('"'), yolov5_dir=repo.strip().strip('"'))
            log("Tool settings saved.")
            st.rerun()
        for e in detect.check_tools(t):
            st.caption("⚠ " + e)


def render():
    titlebar()
    header("Training", "Object detection (YOLOv5)")
    project = need_project()
    det = detect.settings(project)

    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Settings**")
            st.caption(f"Model: {detect.describe(det)} · change it in **Architecture**")
            with st.form("det_train", border=False):
                c1, c2 = st.columns(2)
                epochs = c1.number_input("Epochs", 1, 500, int(det["epochs"]))
                batches = [8, 16, 32, 64, 128]
                batch = c2.selectbox("Batch size", batches,
                                     index=batches.index(det["batch_size"]) if det["batch_size"] in batches else 3)
                device = st.radio("Train on", ["0", "cpu"], index=0 if str(det["device"]) != "cpu" else 1,
                                  horizontal=True, format_func=lambda d: "GPU 0 (CUDA)" if d == "0" else "CPU (slow)")
                st.caption("Data augmentation (mosaic, flips, colour, scale) is built into YOLOv5. "
                           "The best epoch (highest fitness) is kept as best.pt.")
                start = st.form_submit_button("Start training", type="primary", width="stretch",
                                              disabled=not det["classes"])
            if not det["classes"]:
                st.caption("Import a dataset on the **Data** page first.")
        tools_box("train")
        import_box(project)

    with right.container(border=True):
        st.markdown("**Training output**")
        ok = st.session_state.pop("det_import_ok", None)
        if ok:
            st.success(ok)
        slot_status = st.empty()
        slot_chart = st.empty()
        slot_metrics = st.container()

    with st.container(border=True):
        st.markdown("**Training log**")
        slot_log = st.empty()
        failed = False
        if start:
            detect.update(project, epochs=int(epochs), batch_size=int(batch), device=device)
            log(f"Detection training started: {detect.describe(det)}, {int(epochs)} epochs on "
                f"{'GPU' if device == '0' else 'CPU'}.")
            bar = slot_status.progress(0.0, text="Starting yolov5 (first run downloads yolov5n.pt)...")
            lines = []

            def say(text):
                lines.append(text)
                show_log(lines[-30:], slot_log)

            def progress(row, rows, total):
                bar.progress(min(1.0, row["epoch"] / total),
                             text=f"epoch {row['epoch']}/{total} · mAP50 {row['map50']:.3f} · "
                                  f"precision {row['precision']:.3f} · recall {row['recall']:.3f}")
                map_chart(rows, slot_chart)

            try:
                res = detect.train(project, progress, say)
                log(f"Detection training done: mAP50 {res['overall'].get('map50', 0):.3f} "
                    f"({res['minutes']} min).")
            except Exception as e:
                say(f"ERROR: {e}")
                log(f"Training failed: {e}", "ERROR")
                failed = True
            if not failed:
                st.rerun()

    m = project.metrics().get("detect")
    with slot_metrics:
        if m and detect.has_model(project):
            o = m.get("overall", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("mAP50", f"{o.get('map50', 0):.3f}")
            k2.metric("mAP50-95", f"{o.get('map', 0):.3f}")
            k3.metric("Precision", f"{o.get('precision', 0):.3f}")
            k4.metric("Recall", f"{o.get('recall', 0):.3f}")
            if m.get("per_class"):
                st.dataframe([{"Class": c, "Boxes": v["instances"], "Precision": v["precision"], "Recall": v["recall"],
                               "mAP50": v["map50"], "mAP50-95": v["map"]} for c, v in m["per_class"].items()],
                             hide_index=True, width="stretch")
            map_chart(m.get("history", []), slot_chart)
            how = (f"Imported {m['when']} from `{m['imported_from']}`" if m.get("imported_from")
                   else f"Trained {m['when']} in {m['minutes']} min")
            st.caption(f"{how} · {m['epochs']} epochs · {detect.MODES[m['mode']]['name']} at {m['image_size']}px. "
                       "The scores above are from the best epoch. Next: **Quantization Lab**.")
        else:
            slot_status.caption("No detector trained yet. Set the options and click **Start training**, or "
                                "import a run you trained outside the app (left, below the settings). "
                                "The curves appear here after the first epoch.")
    log_file = project.model_file("det_train_log.txt")
    if not failed and not start:
        if os.path.exists(log_file):
            show_log(open(log_file, encoding="utf-8").read().splitlines(), slot_log)
        else:
            slot_log.caption("The yolov5 output appears here while training runs.")
    console()
