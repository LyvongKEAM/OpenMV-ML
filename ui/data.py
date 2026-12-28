"""Data capture: capture from the OpenMV camera, upload images or a zip, then view and clean the dataset."""
import os
import shutil
import time

import streamlit as st
from PIL import Image

from core import camera as cammod
from ui.common import console, header, log, need_project, titlebar

SPLITS = {"Automatic (80% train / 20% test)": "auto", "Training": "train", "Test": "test"}


def center_square(img):
    """The model sees a square: keep the centre of the 320x240 frame (240x240)."""
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))


def connect_box():
    """Port list + Connect / Disconnect. Returns the camera session or None."""
    cam = cammod.active()
    with st.container(border=True):
        st.markdown("**Hardware**")
        if cam:
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"🟢 Connected to **{cam.port}** · firmware {cam.info.get('firmware', '?')}")
            if c2.button("Disconnect", width="stretch"):
                cammod.close_session()
                log(f"Camera disconnected ({cam.port}).")
                st.rerun()
            return cam

        ports = cammod.list_ports()
        c1, c2, c3 = st.columns([2, 1, 1])
        idx = c1.selectbox("Port", range(len(ports)), key="cam_port", label_visibility="collapsed",
                           format_func=lambda i: f"{ports[i][0]}  —  {ports[i][1]}")
        if c2.button("Refresh", width="stretch"):
            st.rerun()
        if c3.button("Connect", type="primary", width="stretch"):
            port = ports[idx][0]
            try:
                with st.spinner(f"Connecting to {port}..."):
                    sess = cammod.open_session(port)
                    sess.start_stream("rgb")
                    sess.mode = "capture"
                    time.sleep(0.5)
                log(f"Camera connected on {port} (firmware {sess.info.get('firmware', '?')}).")
                st.rerun()
            except Exception as e:
                cammod.close_session()
                log(f"Could not connect to {port}: {e}. Close OpenMV IDE and check the USB cable.", "ERROR")
                st.rerun()
        st.caption("Close **OpenMV IDE** first: only one program can use the camera at a time. "
                   "Pick *Simulated camera* to try this page without the board.")
    return None


def camera_tab(project):
    cam = connect_box()
    if not cam:
        return
    if getattr(cam, "mode", None) != "capture":       # the board was running another script (benchmark)
        try:
            cam.start_stream("rgb")
            cam.mode = "capture"
            time.sleep(0.5)
        except Exception as e:
            log(f"Could not restart the camera stream: {e}", "ERROR")

    def add_class():
        name = st.session_state.get("cam_new_class", "").strip()
        if not name:
            return
        st.session_state["cam_class"] = project.add_class(name)
        st.session_state["cam_new_class"] = ""
        log(f"Class '{st.session_state['cam_class']}' added.")

    left, right = st.columns([3, 2])

    with left.container(border=True):
        st.markdown("**Live preview**")
        live = st.toggle("Live", value=True, key="cam_live")

        @st.fragment(run_every=0.4 if live else None)
        def preview():
            img = cam.read_frame(timeout=1.0)
            if img is None:
                st.caption("Waiting for a frame...")
                return
            sq = center_square(img)
            p1, p2 = st.columns([4, 3])
            p1.image(img, caption=f"Camera {img.size[0]}x{img.size[1]}", width="stretch")
            p2.image(sq.resize((240, 240)), caption="Saved image (centre square)", width="stretch")

        preview()

    with right.container(border=True):
        st.markdown("**Capture settings**")
        a1, a2 = st.columns([3, 1])
        a1.text_input("New class", placeholder="e.g. dog", key="cam_new_class", label_visibility="collapsed")
        a2.button("Add class", on_click=add_class, width="stretch")
        classes = project.classes()
        if not classes:
            st.caption("Add your first class above, then capture images into it.")
            return
        if st.session_state.get("cam_class") not in classes:
            st.session_state["cam_class"] = classes[0]
        label = st.selectbox("Capture into class", classes, key="cam_class")
        split = st.selectbox("Put into", list(SPLITS), key="cam_split")
        burst = st.number_input("Burst count", 1, 100, 10, key="cam_burst")
        gap = st.slider("Time between burst shots (s)", 0.2, 2.0, 0.5, 0.1, key="cam_gap")
        counts = project.stats().get(label, {"train": 0, "test": 0})
        st.caption(f"**{label}**: {counts['train']} train · {counts['test']} test")

        target = SPLITS[split]
        b1, b2 = st.columns(2)
        if b1.button("📸 Capture 1", type="primary", width="stretch"):
            img = cam.read_frame()
            if img is None:
                log("No frame received from the camera.", "ERROR")
            else:
                _, where = project.add_image(center_square(img), label, target, source="cam")
                log(f"Captured 1 image into '{label}' ({where}).")
            st.rerun()
        if b2.button(f"Burst × {int(burst)}", width="stretch"):
            bar = st.progress(0.0, text="Capturing... move the object a little between shots")
            where = {"train": 0, "test": 0}
            for k in range(int(burst)):
                img = cam.read_frame()
                if img is not None:
                    _, s = project.add_image(center_square(img), label, target, source="cam")
                    where[s] += 1
                bar.progress((k + 1) / burst)
                time.sleep(gap)
            n = where["train"] + where["test"]
            log(f"Burst: {n}/{int(burst)} images into '{label}' ({where['train']} train, {where['test']} test).",
                "INFO" if n == burst else "WARNING")
            st.rerun()



def _changes(before, after):
    """Images added per class between two project.stats() results."""
    rows = []
    for c, s in after.items():
        b = before.get(c, {"train": 0, "test": 0})
        tr, te = s["train"] - b["train"], s["test"] - b["test"]
        if tr or te:
            rows.append({"Class": c, "Added": tr + te, "Train": tr, "Test": te,
                         "Class total": s["train"] + s["test"]})
    return rows


def upload_tab(project):
    left, right = st.columns(2)

    with left.form("upload_images", border=True, clear_on_submit=True):
        st.markdown("**Upload images for one class**")
        classes = project.classes()
        label = st.text_input("Class name", placeholder="e.g. dog",
                              help="Existing classes: " + (", ".join(classes) if classes else "none yet"))
        split = st.selectbox("Put into", list(SPLITS))
        files = st.file_uploader("Images (JPG, PNG, BMP)", type=["jpg", "jpeg", "png", "bmp"],
                                 accept_multiple_files=True)
        if st.form_submit_button("Add to dataset", type="primary"):
            if not label.strip():
                log("Upload: type a class name first.", "ERROR")
            elif not files:
                log("Upload: choose at least one image.", "ERROR")
            else:
                before = project.stats()
                where = {"train": 0, "test": 0}
                for f in files:
                    try:
                        _, s = project.add_image(f.getvalue(), label, SPLITS[split], source="upload")
                        where[s] += 1
                    except Exception as e:
                        log(f"Skipped {f.name}: {e}", "WARNING")
                log(f"Added {where['train'] + where['test']} images to '{label.strip().lower()}' "
                    f"({where['train']} train, {where['test']} test).")
                st.session_state["upload_done"] = ("left", "Images added", _changes(before, project.stats()))
                st.rerun()

    with right.form("upload_zip", border=True, clear_on_submit=True):
        st.markdown("**Import a zip**")
        st.caption("One folder per class, e.g. `dog/1.jpg`, `cat/2.jpg`. "
                   "If the zip has `train/` and `test/` folders at the top, that split is kept.")
        z = st.file_uploader("Zip file", type=["zip"])
        if st.form_submit_button("Import zip", type="primary"):
            if z is None:
                log("Import: choose a zip file first.", "ERROR")
            else:
                before = project.stats()
                with st.spinner("Importing..."):
                    n = project.import_zip(z.getvalue())
                log(f"Imported {n} images from {z.name}." if n else
                    f"No images found in {z.name}: check it has one folder per class.", "INFO" if n else "WARNING")
                st.session_state["upload_done"] = ("right", f"Imported {n} images from {z.name}",
                                                   _changes(before, project.stats()))
                st.rerun()

    done = st.session_state.pop("upload_done", None)
    if done:
        side, title, rows = done
        box = left if side == "left" else right
        total = sum(r["Added"] for r in rows)
        if total:
            st.toast(f"✓ {title}")
            box.success(f"✓ {title} · {len(rows)} class(es) · open the **Dataset** tab to check them")
            box.dataframe(rows, hide_index=True, width="stretch")
            if len(project.classes()) < 2:
                box.warning("A classifier needs at least 2 classes (for example `person` and `no_person`). "
                            "Add images of the other class before training.")
        else:
            box.error(f"✗ {title}: no images were added. The zip needs one folder per class, "
                      "e.g. `person/1.jpg`, `no_person/2.jpg`.")


def dataset_tab(project):
    stats = project.stats()
    if not stats:
        st.caption("No images yet: upload some in the Upload tab.")
        return

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**Dataset**")
        rows = [{"Class": c, "Train": s["train"], "Test": s["test"], "Total": s["train"] + s["test"]}
                for c, s in stats.items()]
        rows.append({"Class": "TOTAL", "Train": sum(r["Train"] for r in rows),
                     "Test": sum(r["Test"] for r in rows), "Total": sum(r["Total"] for r in rows)})
        st.dataframe(rows, hide_index=True, width="stretch")
        few = [c for c, s in stats.items() if s["train"] < 30]
        if few:
            st.caption(f"⚠ Few training images for: {', '.join(few)}. Aim for 50+ per class.")
        if any(s["test"] == 0 for s in stats.values()):
            st.caption("⚠ Some classes have no test images: use Re-split below.")

        share = st.slider("Test share", 0.1, 0.4, float(project.config()["test_split"]), 0.05)
        if st.button("Re-split train / test"):
            cfg = project.config()
            cfg["test_split"] = share
            project.save_config(cfg)
            project.rebalance(share)
            log(f"Dataset re-split: {share:.0%} of each class in the test set.")
            st.rerun()

    with right.container(border=True):
        st.markdown("**Images per class**")
        st.bar_chart({"train": {c: s["train"] for c, s in stats.items()},
                      "test": {c: s["test"] for c, s in stats.items()}},
                     stack=True, color=["#3D8FD6", "#8E959E"], height=260)

    with st.container(border=True):
        st.markdown("**Browse**")
        b1, b2, b3 = st.columns([2, 2, 3])
        cls = b1.selectbox("Class", list(stats), key="browse_class")
        split = b2.selectbox("Split", ["train", "test"], key="browse_split")
        items = project.images(split, cls)
        b3.caption(f"{len(items)} images · showing up to 40 · 🗑 deletes an image")
        cols = st.columns(8)
        for k, (path, _) in enumerate(items[:40]):
            with cols[k % 8]:
                st.image(Image.open(path), width="stretch")
                if st.button("🗑", key=f"del_{path}"):
                    project.delete_image(path)
                    log(f"Deleted {os.path.basename(path)} from '{cls}'.", "WARNING")
                    st.rerun()

    with st.expander("Delete a whole class"):
        c1, c2 = st.columns([2, 1])
        victim = c1.selectbox("Class to delete", list(stats), key="delete_class")
        if c2.button("Delete class", key="delete_class_btn"):
            for split in ("train", "test"):
                shutil.rmtree(os.path.join(project.split_dir(split), victim), ignore_errors=True)
            log(f"Class '{victim}' deleted.", "WARNING")
            st.rerun()


def render():
    titlebar()
    header("Data", "Data capture")
    project = need_project()
    t0, t1, t2 = st.tabs(["Camera", "Upload", "Dataset"])
    with t0:
        camera_tab(project)
    with t1:
        upload_tab(project)
    with t2:
        dataset_tab(project)
    console()
