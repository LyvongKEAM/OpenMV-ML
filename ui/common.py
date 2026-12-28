"""Shared look and helpers for every page: theme, title bar, page header, console."""
import os
import time

import streamlit as st

from core.project import Project


def setup():
    """Call once at the top of app.py, after st.set_page_config."""
    _write_theme()
    st.markdown(CSS, unsafe_allow_html=True)
    if "console" not in st.session_state:
        log("OpenMV ML Studio started.")
        log("Target board: OpenMV Cam H7 Plus (STM32H743, 32 MB SDRAM), firmware 5.x")


THEME = """[theme]
base = "dark"
primaryColor = "#3D8FD6"
backgroundColor = "#1E1F22"
secondaryBackgroundColor = "#2B2D30"
textColor = "#D4D4D4"
borderColor = "#3C3F44"
showWidgetBorder = true
baseRadius = "small"
font = "sans-serif"
codeFont = "monospace"

[theme.sidebar]
backgroundColor = "#25272B"
secondaryBackgroundColor = "#2F3237"
borderColor = "#3C3F44"

[client]
toolbarMode = "minimal"
"""


def _write_theme():
    for folder in {os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}:
        cfg = os.path.join(folder, ".streamlit", "config.toml")
        if not os.path.exists(cfg):
            os.makedirs(os.path.dirname(cfg), exist_ok=True)
            with open(cfg, "w") as f:
                f.write(THEME)
        try:                                     # big dataset zips: raise Streamlit's 200 MB upload limit
            text = open(cfg).read()
            if "maxUploadSize" not in text:
                with open(cfg, "a") as f:
                    f.write("\n[server]\nmaxUploadSize = 4096\n" if "[server]" not in text
                            else "")
        except OSError:
            pass
    if (st.get_option("theme.primaryColor") or "").upper() != "#3D8FD6":
        st.warning("The dark theme file has just been created in `.streamlit\\config.toml`. "
                   "Restart the app once to apply it: press **Ctrl + C** in the terminal, then run "
                   "`streamlit run app.py` again.", icon=":material/palette:")


CSS = """
<style>
[data-testid="stAppDeployButton"] { display: none !important; }

/* Title bar */
.vv-titlebar {
    display: flex; align-items: center; justify-content: space-between;
    background: linear-gradient(#34373C, #2B2D30); border: 1px solid #3C3F44; border-radius: 3px;
    padding: 6px 14px; margin: -2.2rem 0 0.8rem 0; font-size: 0.9rem;
}
.vv-titlebar .app { font-weight: 600; color: #E6E6E6; letter-spacing: 0.3px; }
.vv-titlebar .app .logo { color: #ED1C24; margin-right: 6px; }
.vv-titlebar .proj { color: #9DA3AB; margin-left: 8px; }
.vv-status { color: #9DA3AB; font-size: 0.82rem; }
.vv-status .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
                  background: #4CAF50; margin-right: 6px; box-shadow: 0 0 4px #4CAF50; }
.vv-status.busy .dot { background: #E0A030; box-shadow: 0 0 4px #E0A030; }

/* Page header, like Vivado's "SYNTHESIS - ..." window header */
.vv-header {
    background: #2B2D30; border-left: 3px solid #3D8FD6; padding: 6px 12px; margin-bottom: 12px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; color: #C8CCD2;
}
.vv-header span { color: #7F8690; font-weight: 400; text-transform: none; letter-spacing: 0; margin-left: 8px; }

/* Sidebar = Flow Navigator */
section[data-testid="stSidebar"] { border-right: 1px solid #3C3F44; }
[data-testid="stSidebarNavSeparator"] { display: none; }
[data-testid="stNavSectionHeader"] {
    font-size: 0.72rem !important; font-weight: 700 !important; letter-spacing: 1px;
    text-transform: uppercase; color: #8E959E !important; margin-top: 0.6rem;
}
[data-testid="stSidebarNavLink"] { border-radius: 2px; padding-left: 1.2rem; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: #2F65A0 !important; border-left: 3px solid #5AA9F0;
}
[data-testid="stSidebarNav"]::before {
    content: "FLOW NAVIGATOR"; display: block; font-size: 0.72rem; font-weight: 700; letter-spacing: 1.2px;
    color: #C8CCD2; border-bottom: 1px solid #3C3F44; padding: 0 0 6px 1rem; margin-bottom: 2px;
}

/* Panels (st.container(border=True)) look like Vivado windows */
[data-testid="stVerticalBlockBorderWrapper"] { background: #25272B; }

/* Console */
.vv-console {
    background: #16171A; border: 1px solid #3C3F44; border-radius: 2px; padding: 8px 10px;
    font-family: Consolas, "Courier New", monospace; font-size: 0.8rem; line-height: 1.45;
    height: 150px; overflow-y: auto; color: #C9CDD2;
}
.vv-console .t { color: #6B727C; }
.vv-console .INFO { color: #5AA9F0; }
.vv-console .WARNING { color: #E0A030; }
.vv-console .ERROR { color: #F05A5A; }

/* Smaller, denser text like an EDA tool */
html, body, [class*="css"] { font-size: 14px; }
h1 { font-size: 1.4rem !important; }
#MainMenu, footer { visibility: hidden; }
</style>
"""


def log(message, level="INFO"):
    """Add a line to the console at the bottom of every page."""
    st.session_state.setdefault("console", []).append((time.strftime("%H:%M:%S"), level, message))


LAST_PROJECT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "projects", ".last_project")


def open_project(name):
    """Open a project in this session and remember it, so a page refresh or restart keeps it open."""
    st.session_state["project"] = name
    os.makedirs(os.path.dirname(LAST_PROJECT_FILE), exist_ok=True)
    with open(LAST_PROJECT_FILE, "w") as f:
        f.write(name)


def current_project():
    """The open project, or None. Falls back to the last project opened (survives refresh and restart)."""
    name = st.session_state.get("project")
    if not name and os.path.exists(LAST_PROJECT_FILE):
        name = open(LAST_PROJECT_FILE).read().strip()
        st.session_state["project"] = name
    return Project(name) if name and name in Project.list() else None


def titlebar(busy=False):
    p = current_project()
    project = p.name if p else "(no project open)"
    state = "busy" if busy else ""
    text = "Running" if busy else "Ready"
    st.markdown(f"""
    <div class="vv-titlebar">
      <div class="app"><span class="logo">■</span>OpenMV ML Studio<span class="proj">— {project}</span></div>
      <div class="vv-status {state}"><span class="dot"></span>{text}</div>
    </div>""", unsafe_allow_html=True)


def header(title, subtitle=""):
    st.markdown(f'<div class="vv-header">{title}<span>{subtitle}</span></div>', unsafe_allow_html=True)


def console():
    st.markdown("<br>", unsafe_allow_html=True)
    tab_msg, tab_log = st.tabs(["Messages", "Log"])
    lines = st.session_state.get("console", [])
    with tab_msg:
        rows = [l for l in lines if l[1] != "INFO"] or [("", "INFO", "No warnings or errors.")]
        st.markdown('<div class="vv-console">' + "<br>".join(
            f'<span class="t">{t}</span> <span class="{lv}">[{lv}]</span> {m}' for t, lv, m in rows[::-1]) + "</div>",
            unsafe_allow_html=True)
    with tab_log:
        st.markdown('<div class="vv-console">' + "<br>".join(
            f'<span class="t">{t}</span> <span class="{lv}">[{lv}]</span> {m}' for t, lv, m in lines[::-1]) + "</div>",
            unsafe_allow_html=True)


def need_project():
    """Stop the page with a message if no project is open. Returns the project."""
    p = current_project()
    if p is None:
        st.info("Create or open a project on the **Overview** page first.")
        console()
        st.stop()
    return p
