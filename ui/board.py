"""Board: real benchmark on the OpenMV Cam, then export the files for OpenMV IDE."""
import io
import os
import time
import zipfile

import altair as alt
import pandas as pd
import streamlit as st

from core import benchmark, deploy
from core import camera as cammod
from ui.common import console, header, log, need_project, titlebar
from ui.data import connect_box

SHORT = {"float32": "float32", "int8": "int8 board-safe", "int8_tf_default": "int8 TF default",
         "int8_per_tensor": "int8 per-tensor"}


def zip_folder(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in os.listdir(folder):
            z.write(os.path.join(folder, n), n)
    return buf.getvalue()


def drive_picker(cfg, key="bench"):
    drives = deploy.find_board_drives()
    options = [d for d, _ in drives] + ["other"]
    saved = cfg["deployment"].get("drive") or ""
    index = options.index(saved) if saved in options else 0
    c1, c2 = st.columns([3, 2])
    pick = c1.selectbox("Board USB drive", options, index=index, key=f"drive_{key}",
                        format_func=lambda d: dict(drives).get(d, "Type the path..."))
    drive = c2.text_input("Path", value=saved or "E:\\", key=f"drive_path_{key}") if pick == "other" else pick
    if not drives:
        st.caption("No OpenMV drive found. The board shows up as a USB drive (with main.py and README.txt): "
                   "pick **Type the path** and enter its letter, e.g. `E:\\`.")
    return drive


def latency_chart(ms):
    df = pd.DataFrame({"image": range(len(ms)), "ms": ms})
    return alt.Chart(df).mark_bar(color="#3D8FD6").encode(
        x=alt.X("image:O", title="test image", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("ms:Q", title="inference time (ms)"), tooltip=["image", "ms"]).properties(height=180)


def reset_and_reconnect(cam, say):
    port = cam.port
    say("Resetting the board so it sees the new files...")
    try:
        cam.cam.reset()
    except Exception:
        pass
    cammod.close_session()
    for _ in range(20):
        time.sleep(1)
        try:
            sess = cammod.open_session(port)
            say(f"Reconnected on {port}.")
            return sess
        except Exception:
            continue
    raise RuntimeError(f"The board did not come back on {port}. Unplug and replug it, then reconnect.")


def benchmark_card(project, cfg, variant):
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Real board benchmark**")
        st.caption("Copies the model and up to 40 test images to the board, runs them ON the board, then runs the "
                   "live camera loop. The PC runs the same file on the same images, so you can see if the board "
                   "gives the same answers.")
        cam = connect_box()
        if not cam:
            return
        drive = drive_picker(cfg)
        go = st.button("Run benchmark on the board", type="primary", disabled=cam.simulated)
        if cam.simulated:
            st.caption("Connect the real board: the simulated camera cannot run a model.")

    with right.container(border=True):
        st.markdown("**Benchmark log**")
        slot = st.empty()
    if go:
        project.update_config("deployment", drive=drive)
        lines = []

        def say(text):
            lines.append(text)
            slot.code("\n".join(lines[-30:]), language=None, height=260)

        try:
            with st.spinner("Running on the board..."):
                try:
                    res = benchmark.run(project, cam, drive, variant, say)
                except RuntimeError as e:
                    if "could not load" not in str(e):
                        raise
                    cam = reset_and_reconnect(cam, say)
                    res = benchmark.run(project, cam, drive, variant, say)
            log(f"Board benchmark: {res['ms_median']} ms per image, {res['fps']} FPS, "
                f"board accuracy {res['board_accuracy']:.1%}.")
            st.session_state["bench_log"] = lines
            st.rerun()
        except Exception as e:
            say(f"ERROR: {e}")
            log(f"Board benchmark failed: {e}", "ERROR")
            return
    if st.session_state.get("bench_log"):
        slot.code("\n".join(st.session_state["bench_log"]), language=None, height=260)
    else:
        slot.caption("The log appears here while the benchmark runs.")


def results_card(project, m):
    b = m.get("benchmark")
    if not b:
        return
    lab = (m.get("lab") or {}).get("results", {})
    with st.container(border=True):
        st.markdown(f"**Measured on the board** · {SHORT.get(b['variant'], b['variant'])} · {b['when']}")
        k = st.columns(5)
        k[0].metric("Inference (median)", f"{b['ms_median']:.1f} ms")
        k[1].metric("Camera loop", f"{b['fps']:.1f} FPS")
        k[2].metric("Accuracy on board", f"{b['board_accuracy']:.1%}")
        k[3].metric("Same answer as PC", f"{b['agreement']:.1%}")
        k[4].metric("Model RAM", f"{b['ram_kb']:,.0f} KB" if b.get("ram_kb") is not None else "-")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.caption(f"Inference time for each of the {b['n_images']} test images "
                       f"(min {b['ms_min']} ms, max {b['ms_max']} ms)")
            st.altair_chart(latency_chart(b["ms_per_image"]), width="stretch")
        with c2:
            st.caption("PC vs board")
            pc_full = lab.get(b["variant"], {}).get("accuracy")
            st.dataframe([
                {"": "Model file", "Value": f"{b['size_kb']:,.0f} KB"},
                {"": "Load time on board", "Value": f"{b['load_ms']} ms" if b.get("load_ms") is not None else "-"},
                {"": "Accuracy, PC (same images)", "Value": f"{b['pc_accuracy']:.1%}"},
                {"": "Accuracy, board", "Value": f"{b['board_accuracy']:.1%}"},
                {"": "Accuracy, PC (whole test set)", "Value": f"{pc_full:.1%}" if pc_full is not None else "-"},
                {"": "Camera frame + inference", "Value": f"{b['cam_ms']} ms" if b.get("cam_ms") else "-"},
            ], hide_index=True, width="stretch")
        if b.get("disagreements"):
            st.caption("Images where the board and the PC disagree:")
            st.dataframe(b["disagreements"], hide_index=True, width="stretch")


def export_card(project, variant):
    with st.container(border=True):
        st.markdown("**Export for OpenMV IDE**")
        st.caption("One zip with `trained.tflite`, `labels.txt`, `main.py` and a short how-to. No board needed: "
                   "download the zip and run it in OpenMV IDE, or copy the files straight to the board's drive.")
        threshold = st.slider("Confidence threshold (below it the board shows 'uncertain')", 0.0, 0.95,
                              float(project.config()["deployment"]["threshold"]), 0.05)
        if threshold != project.config()["deployment"]["threshold"]:
            project.update_config("deployment", threshold=threshold)
        folder = deploy.save_package(project, variant)
        drives = deploy.find_board_drives()
        options = [d for d, _ in drives] + ["other"]
        saved = project.config()["deployment"].get("drive") or ""
        if saved and saved not in options:
            options.insert(0, saved)
        names = dict(drives)
        c1, c2, c3 = st.columns([2, 1.3, 1.3], vertical_alignment="bottom")
        c1.download_button("⬇ Download zip", zip_folder(folder), type="primary", width="stretch",
                           file_name=f"{project.name}_{variant}_openmv.zip", mime="application/zip")
        pick = c2.selectbox("Board drive", options, index=options.index(saved) if saved in options else 0,
                            key="drive_export", label_visibility="collapsed",
                            format_func=lambda d: names.get(d, "Other drive..." if d == "other" else d))
        drive = pick
        if pick == "other":
            drive = st.text_input("Board drive letter", value="E:\\", key="drive_path_export",
                                  help="The OPENMV drive as shown in File Explorer, e.g. E:\\")
        if drive and drive != "other" and drive != saved:
            project.update_config("deployment", drive=drive)
        if not drives:
            st.caption("No OPENMV drive found: plug the board in, or choose **Other drive...** and type its letter.")
        if c3.button(f"📋 Copy to board {drive if drive != 'other' else ''}".strip(), width="stretch",
                     disabled=not drive or drive == "other"):
            try:
                files = deploy.copy_to_board(project, drive, variant)
                names = [os.path.basename(f) for f in files]
                log("Copied to the board: " + ", ".join(names) + ". Reset the board and main.py runs on its own.")
                st.session_state["copy_done"] = ("ok", names, drive)
            except Exception as e:
                log(f"Copy failed: {e}", "ERROR")
                st.session_state["copy_done"] = ("fail", str(e), drive)
            st.rerun()
        done = st.session_state.pop("copy_done", None)
        if done and done[0] == "ok":
            st.toast(f"✓ Copied to the board ({done[2]})")
            st.success(f"✓ Copied to the board drive **{done[2]}**: " + ", ".join(f"`{n}`" for n in done[1]) +
                       ". Press the board's reset button (or unplug and replug it) and `main.py` runs on its own. "
                       "Wait for the drive light to stop blinking before resetting.")
        elif done:
            st.error(f"✗ Copy to {done[2]} failed: {done[1]}. Check that the board is plugged in and its drive "
                     "is visible in File Explorer.")
        st.markdown("**In OpenMV IDE:** copy `trained.tflite` and `labels.txt` to the board drive "
                    "(or **Tools → ROMFS → Edit ROMFS**, add `trained.tflite`, **Commit**), then open `main.py`, "
                    "**Connect** and **Run**.")
        with st.expander("Generated main.py"):
            st.code(deploy.main_script(project), language="python")


def render():
    titlebar()
    header("Board", "Benchmark and export")
    project = need_project()
    m = project.metrics()
    results = (m.get("lab") or {}).get("results", {})
    if not results:
        st.info("Run the **Quantization Lab** first: it makes the files that go to the board.")
        console()
        st.stop()
    cfg = project.config()
    options = [v for v, r in results.items() if not r["issues"]]
    if not options:
        st.error("No variant passed the board check in the Quantization Lab.")
        console()
        st.stop()
    current = cfg["deployment"]["variant"]
    variant = st.selectbox("Model sent to the board", options, format_func=lambda v: (
        f"{SHORT.get(v, v)} · {results[v]['size_kb']:,.0f} KB · PC accuracy "
        f"{results[v].get('accuracy', 0):.1%}"), index=options.index(current) if current in options else 0)
    if variant != current:
        project.update_config("deployment", variant=variant)

    st.caption("Test the model on the PC first: **Live test** (pictures or webcam, any variant) and the "
               "**Quantization Lab** (accuracy of each file). The board benchmark below is optional.")
    export_card(project, variant)
    bench = project.metrics().get("benchmark")
    with st.expander("Optional · benchmark on the real board (speed, memory, same answers as the PC)",
                     expanded=bool(bench)):
        benchmark_card(project, project.config(), variant)
        results_card(project, project.metrics())
    console()