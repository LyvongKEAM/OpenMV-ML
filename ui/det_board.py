"""Detection board page: put the model in ROMFS, benchmark it on the board, export main.py."""
import os

import streamlit as st

from core import deploy, detect
from ui.common import console, header, log, need_project, titlebar
from ui.data import connect_box


def romfs_auto(project, name):
    import pandas as pd
    from core import camera as cammod
    from core import romfs
    if not romfs.check_available():
        st.warning("Needs mpremote in the app's environment. In the Anaconda Prompt: "
                   "`conda activate openmv-studio` then `pip install mpremote`, and restart the app.")
        return
    ports = [p for p in cammod.list_ports() if p[0] != cammod.SIMULATED]
    if not ports:
        st.caption("No board found: plug it in, then reload the page.")
        return

    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    i = c1.selectbox("Board", range(len(ports)), format_func=lambda k: f"{ports[k][0]}  —  {ports[k][1]}",
                     key="romfs_port")
    port = ports[i][0]
    read = c2.button("↻ Read board", width="stretch", help="List the files in the board's ROMFS "
                     "(close OpenMV IDE first: only one program can use the port)")
    if read:
        try:
            if cammod.active() is not None:
                cammod.close_session()
            with st.spinner("Reading the board's ROMFS..."):
                files, part = romfs.read_info(port)
            st.session_state["romfs_list"] = (port, files, part)
        except Exception as e:
            log(f"ROMFS: {e}", "ERROR")
            st.error(str(e))

    info = st.session_state.get("romfs_list")
    if not info or info[0] != port:
        st.caption("Writes the model into ROMFS over USB, keeping the files you choose. The board's current files "
                   "are saved on the PC first, so they can always be put back. Click **↻ Read board** to start.")
        restore_box(port, romfs, cammod, expanded=False)
        return
    _, files, part = info
    done = st.session_state.pop("romfs_done", None)
    if done:
        st.success(f"✓ {done}. Next: connect below and **Run on the board**.")
        st.toast(done, icon="✅")

    used_now = sum(sz for _, sz in files)
    st.caption(f"Board ROMFS now: **{len(files)} files**, {used_now / 1e6:.2f} MB of {part / 1e6:.2f} MB")
    if not files:
        st.warning("The board's ROMFS is empty. If a write was interrupted, put your files back from a backup below.")
        restore_box(port, romfs, cammod, expanded=True)

    model_size = os.path.getsize(detect.tflite_path(project))
    others = [(n, sz) for n, sz in files if n != name]
    drop = {"micro_speech.tflite", "micro_speech.txt", "audio_preprocessor.tflite"}
    keep = []
    if others:
        df = st.data_editor(
            pd.DataFrame([{"keep": n not in drop, "file": n, "MB": round(sz / 1e6, 2)} for n, sz in others]),
            hide_index=True, width="stretch", height=min(420, 38 + 31 * len(others)), key=f"romfs_keep_{len(others)}",
            column_config={"keep": st.column_config.CheckboxColumn("Keep", width="small"),
                           "file": st.column_config.TextColumn("File on the board", disabled=True, width="large"),
                           "MB": st.column_config.NumberColumn("Size (MB)", disabled=True, format="%.2f",
                                                               width="small")})
        keep = list(df[df["keep"]]["file"])
    used = sum(sz for n, sz in others if n in keep) + model_size
    st.progress(min(1.0, used / part),
                text=f"After writing: {used / 1e6:.2f} MB of {part / 1e6:.2f} MB  ·  "
                     f"+ {name} ({model_size / 1e6:.2f} MB){'  ·  replaces the old copy' if len(others) < len(files) else ''}")
    fits = used + 64 * (len(keep) + 1) + 1024 <= part
    if not fits:
        st.error("Too big: untick some files.")
    go = st.button(f"Write {name} to the board", type="primary", width="stretch", disabled=not fits)
    slot = st.empty()
    if go:
        lines = []

        def say(t):
            lines.append(t)
            slot.code("\n".join(lines[-12:]), language=None)

        try:
            if cammod.active() is not None:
                cammod.close_session()
            with st.spinner("Writing ROMFS (about 1 minute; do not unplug the board)..."):
                res = romfs.send(port, {name: detect.tflite_path(project)}, keep=keep, say=say)
            st.session_state["romfs_list"] = (port, res["after"], part)
            if res.get("unchanged"):
                st.session_state["romfs_done"] = f"{name} was already on the board (same file): nothing written"
            else:
                log(f"{name} written to ROMFS ({len(res['after'])} files). Kept files saved in {res['backup']}")
                st.session_state["romfs_done"] = f"{name} is in ROMFS"
            st.rerun()
        except Exception as e:
            say(f"ERROR: {e}")
            log(f"ROMFS write failed: {e}", "ERROR")
    if files:
        restore_box(port, romfs, cammod, expanded=False)


def restore_box(port, romfs, cammod, expanded):
    bks = romfs.backups()
    if not bks:
        return
    with st.expander("Put back an earlier ROMFS (backups)", expanded=expanded):
        b = st.selectbox("Backup", bks, format_func=lambda d: f"{d[:4]}-{d[4:6]}-{d[6:8]} {d[9:11]}:{d[11:13]}:"
                         f"{d[13:15]}  ·  {len(os.listdir(os.path.join(romfs.BACKUP_DIR, d)))} files", key="romfs_bk")
        folder = os.path.join(romfs.BACKUP_DIR, b)
        st.caption(", ".join(sorted(os.listdir(folder))))
        if st.button("Restore this backup to the board", key="romfs_restore", type="primary" if expanded else "secondary"):
            try:
                if cammod.active() is not None:
                    cammod.close_session()
                with st.spinner("Writing the backup to ROMFS (1-3 minutes; do not unplug the board)..."):
                    res = romfs.restore(port, b, say=lambda t: None)
                part = (st.session_state.get("romfs_list") or (None, None, 8388608))[2]
                st.session_state["romfs_list"] = (port, res["after"], part)
                log(f"ROMFS restored from backup {b} ({len(res['after'])} files).")
                st.session_state["romfs_done"] = f"ROMFS restored from the backup of {b}"
                st.rerun()
            except Exception as e:
                log(f"ROMFS restore failed: {e}", "ERROR")
                st.error(str(e))


def render():
    titlebar()
    header("Board", "Benchmark & export (object detection)")
    project = need_project()
    m = project.metrics()
    exp = m.get("detect_export")
    if not exp or not os.path.exists(detect.tflite_path(project)):
        st.info("Export the int8 model on the **Quantization Lab** page first.")
        console()
        return
    name = detect.board_name(project)
    new_name = st.text_input("Model file name in ROMFS", name,
                             help=f"Default: {detect.default_board_name(project)}. Use the exact name shown in "
                                  "OpenMV IDE's ROMFS editor (for example best-int8.tflite if you added it by hand).")
    new_name = new_name.strip()
    if new_name and new_name != name:
        if not new_name.endswith(".tflite"):
            new_name += ".tflite"
        detect.update(project, romfs_name=new_name)
        log(f"ROMFS model name set to {new_name}.")
        st.rerun()

    with st.container(border=True):
        st.markdown("**1 · Put the model in the board's ROMFS**")
        st.caption(f"The model is {exp['size_mb']} MB: too big for RAM, so it runs from the board's flash (ROMFS).")
        tab_auto, tab_ide = st.tabs(["Automatic (from this app)", "By hand (OpenMV IDE)"])
        with tab_auto:
            romfs_auto(project, name)
        with tab_ide:
            st.download_button(f"Download {name}", open(detect.tflite_path(project), "rb").read(), file_name=name)
            st.markdown(
                f"1. OpenMV IDE → **Tools → ROM File System → Edit ROMFS on OpenMV Cam**\n"
                f"2. **Add File** → `{name}`. If the size readout goes over 8 MB, delete models you don't need "
                f"(micro_speech, audio_preprocessor...).\n"
                f"3. **Commit** → write to the camera. If a DFU window appears, click **Cancel** and replug the board.\n"
                f"4. Disconnect OpenMV IDE from the board, then come back here.")
            st.caption("If the file in ROMFS has another name, type it in **Model file name in ROMFS** above, "
                       "and make sure it is this project's model (same classes and image size).")

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**2 · Benchmark on the board**")
        cam = connect_box()
        frames = st.slider("Frames", 1, 10, 3)
        go = st.button("Run on the board", type="primary", width="stretch", disabled=cam is None)
        st.caption("Each frame takes about 4 s at 224×224. Mount the camera upright: rotating the image in "
                   "software crashed the board.")
    with right.container(border=True):
        st.markdown("**Board result**")
        slot = st.empty()
        if go:
            lines = []

            def say(text):
                lines.append(text)
                slot.code("\n".join(lines[-20:]), language=None, height=240)

            try:
                res = detect.benchmark(project, cam, say, frames=frames)
                log(f"Board: {res['ms_median']} ms per frame ({res['fps']} FPS), {res['ram_kb']} KB RAM.")
                st.rerun()
            except Exception as e:
                say(f"ERROR: {e}")
                log(f"Board benchmark: {e}", "ERROR")
        b = project.metrics().get("detect_bench")
        if b and not go:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Per frame", f"{b['ms_median'] / 1000:.2f} s")
            k2.metric("FPS", f"{b['fps']}")
            k3.metric("RAM used", f"{b['ram_kb']:,.0f} KB" if b["ram_kb"] else "-")
            k4.metric("Best object score", f"{b['best_obj']}" if b["best_obj"] is not None else "-")
            st.caption(f"{b['frames']} frames on {b['when']} · min {b['ms_min']} ms · max {b['ms_max']} ms · "
                       f"loaded from ROMFS in {b['load_ms']} ms")
        elif not go:
            slot.caption("Connect the board and click **Run on the board**.")

    with st.container(border=True):
        st.markdown("**3 · Export for OpenMV IDE**")
        det = detect.settings(project)
        conf = st.slider("Score threshold in main.py", 0.05, 0.9, float(det["conf"]), 0.05)
        if conf != det["conf"]:
            detect.update(project, conf=conf)
        c1, c2 = st.columns(2)
        c1.download_button("Download zip (model, labels, main.py, how-to)", detect.save_package(project),
                           file_name=f"{project.name}_detector.zip", type="primary", width="stretch")
        drives = deploy.find_board_drives()
        if drives and c2.button(f"Copy main.py + labels.txt to {drives[0][0]}", width="stretch"):
            with open(os.path.join(drives[0][0], "main.py"), "w") as f:
                f.write(detect.main_script(project))
            with open(os.path.join(drives[0][0], "labels.txt"), "w") as f:
                f.write("\n".join(det["classes"]) + "\n")
            log(f"main.py and labels.txt copied to {drives[0][0]} (the model itself must be in ROMFS).")
        with st.expander("main.py"):
            st.code(detect.main_script(project), language="python")
    console()
