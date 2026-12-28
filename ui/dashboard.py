import streamlit as st

from core import detect
from core.trainer import describe_model

from core.project import Project
from ui.common import console, current_project, header, log, open_project, titlebar


def detection_summary(project):
    det, m = detect.settings(project), project.metrics()
    s = detect.stats(project) if det["classes"] else {"train": {"images": 0}, "val": {"images": 0}}
    tr, ex, b = m.get("detect"), m.get("detect_export"), m.get("detect_bench")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Classes", len(det["classes"]))
    k2.metric("Train images", f"{s['train']['images']:,}")
    k3.metric("Validation images", f"{s['val']['images']:,}")
    k4.metric("Detector", "trained" if detect.has_model(project) else "—")
    st.markdown(
        f"| Stage | Status |\n|---|---|\n"
        f"| Data | {'✅' if det['classes'] else '⬜'} {', '.join(det['classes']) or 'no dataset yet'} |\n"
        f"| Architecture | ✅ {detect.describe(det)} |\n"
        f"| Training | {'✅ mAP50 ' + format(tr['overall'].get('map50', 0), '.3f') if tr and detect.has_model(project) else '⬜ not trained yet'} |\n"
        f"| Quantization Lab | {('✅ int8 ' + str(ex['size_mb']) + ' MB, board check ' + ('PASS' if ex['board_ok'] else 'FAIL')) if ex else '⬜ not exported yet'} |\n"
        f"| Board | {'✅ ' + format(b['ms_median'] / 1000, '.2f') + ' s per frame on the board' if b else '⬜ not benchmarked yet'} |")
    st.caption(f"Object detection project · folder: {project.path}")


def render():
    titlebar()
    header("Project", "Overview")
    project = current_project()
    left, right = st.columns([1, 2])

    with left:
        with st.form("create_project", border=True, clear_on_submit=True):
            st.markdown("**Create project**")
            name = st.text_input("Project name", placeholder="e.g. person_dog_unknown", label_visibility="collapsed")
            task = st.radio("Task", ["classification", "detection"], horizontal=True,
                            format_func=lambda t: {"classification": "Image classification",
                                                   "detection": "Object detection (YOLOv5n)"}[t])
            if st.form_submit_button("Create", type="primary"):
                try:
                    p = Project.create(name, task)
                    open_project(p.name)
                    log(f"Project '{p.name}' created in {p.path}")
                    st.rerun()
                except ValueError as e:
                    log(str(e), "ERROR")
                    st.error(str(e))

        with st.container(border=True):
            st.markdown("**Open project**")
            projects = Project.list()
            if not projects:
                st.caption("No projects yet.")
            for name in projects:
                c1, c2 = st.columns([3, 1])
                is_open = project is not None and project.name == name
                kind = "detection" if Project(name).task() == "detection" else "classification"
                c1.markdown(f"{'▸ **' + name + '**' if is_open else name}  ·  :gray[{kind}]")
                if c2.button("Open", key=f"open_{name}", disabled=is_open):
                    open_project(name)
                    log(f"Project '{name}' opened.")
                    st.rerun()

    with right:
        with st.container(border=True):
            st.markdown("**Project summary**")
            if project is None:
                st.caption("Create or open a project on the left.")
            elif project.task() == "detection":
                detection_summary(project)
            else:
                stats, cfg, m = project.stats(), project.config(), project.metrics()
                n_train = sum(v["train"] for v in stats.values())
                n_test = sum(v["test"] for v in stats.values())
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Classes", len(stats))
                k2.metric("Training images", n_train)
                k3.metric("Test images", n_test)
                k4.metric("Model", "trained" if project.has_model() else "—")
                imp = cfg["impulse"]
                st.markdown(
                    f"| Stage | Status |\n|---|---|\n"
                    f"| Data | {'✅' if len([c for c in stats if stats[c]['train']]) >= 2 else '⬜'} "
                    f"{len(stats)} classes, {n_train + n_test} images |\n"
                    f"| Architecture | ✅ {describe_model(imp)} |\n"
                    f"| Training | {'✅' if project.has_model() else '⬜'} "
                    f"{('best validation accuracy ' + format(m['best_val_accuracy'], '.1%')) if m.get('best_val_accuracy') is not None else 'not trained yet'} |\n"
                    f"| Quantization Lab | {'✅' if m.get('conversions') else '⬜'} "
                    f"{', '.join(k + ' ' + format(v['accuracy'], '.1%') for k, v in m.get('conversions', {}).items() if 'accuracy' in v) or 'not run yet'} |\n"
                    f"| Board | {'✅ ' + format(m['benchmark']['ms_median'], '.1f') + ' ms on the board' if m.get('benchmark') else '⬜ not benchmarked yet'} |")
                st.caption(f"Folder: {project.path}")

        if project is not None:
            with st.expander("Delete this project"):
                st.caption("Deletes all its images and models. This cannot be undone.")
                if st.checkbox(f"Yes, delete '{project.name}'", key="confirm_delete"):
                    if st.button("Delete project", key="delete_project"):
                        name = project.name
                        project.delete()
                        st.session_state.pop("project", None)
                        open_project("")
                        log(f"Project '{name}' deleted.", "WARNING")
                        st.rerun()
    console()
