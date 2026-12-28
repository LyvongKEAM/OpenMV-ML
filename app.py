"""
OpenMV ML Studio - train, quantize, benchmark and export image classifiers and object detectors for the OpenMV Cam H7 Plus.

    conda activate openmv-studio
    streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="OpenMV ML Studio", page_icon="▣", layout="wide")

from ui import (architecture, board, common, dashboard, data, det_arch, det_board, det_data, det_lab,  # noqa: E402
                det_live, det_train, livetest, quantization, training)

common.setup()
project = common.current_project()

if project is not None and project.task() == "detection":
    pages = {
        "Project": [st.Page(dashboard.render, title="Overview", icon=":material/folder_open:", url_path="overview")],
        "Data": [st.Page(det_data.render, title="Dataset", icon=":material/photo_library:", url_path="det_data")],
        "Model": [st.Page(det_arch.render, title="Architecture", icon=":material/account_tree:", url_path="det_arch"),
                  st.Page(det_train.render, title="Training", icon=":material/model_training:", url_path="det_train"),
                  st.Page(det_live.render, title="Live test", icon=":material/videocam:", url_path="det_live")],
        "Quantization": [st.Page(det_lab.render, title="Quantization Lab", icon=":material/science:",
                                 url_path="det_lab")],
        "Board": [st.Page(det_board.render, title="Benchmark & export", icon=":material/memory:",
                          url_path="det_board")],
    }
    st.navigation(pages).run()
    st.stop()

pages = {
    "Project": [st.Page(dashboard.render, title="Overview", icon=":material/folder_open:", url_path="overview")],
    "Data": [st.Page(data.render, title="Data capture", icon=":material/photo_camera:", url_path="data")],
    "Model": [st.Page(architecture.render, title="Architecture", icon=":material/account_tree:",
                      url_path="architecture"),
              st.Page(training.render, title="Training", icon=":material/model_training:", url_path="training"),
              st.Page(livetest.render, title="Live test", icon=":material/videocam:", url_path="livetest")],
    "Quantization": [st.Page(quantization.render, title="Quantization Lab", icon=":material/science:",
                             url_path="quantization")],
    "Board": [st.Page(board.render, title="Benchmark & export", icon=":material/memory:", url_path="board")],
}
st.navigation(pages).run()
