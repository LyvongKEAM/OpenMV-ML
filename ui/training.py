"""Training: neural network settings, live training curves, training log, and the last result.

Training runs in a background thread, so the page stays responsive: a Stop button ends it early
(the best epoch so far is kept), and you can switch pages and come back while it runs."""
import os
import threading
import time

import streamlit as st

from core import trainer
from ui.common import console, header, log, need_project, titlebar

# One training job per project, shared by every browser tab of this app.
JOBS = {}


def history_chart(history, slot):
    if not history:
        return
    data = {"train accuracy": [h.get("accuracy") for h in history]}
    if any(h.get("val_accuracy") is not None for h in history):
        data["validation accuracy"] = [h.get("val_accuracy") for h in history]
    slot.line_chart(data, color=["#3D8FD6", "#E0A030"][: len(data)], height=260,
                    x_label="epoch (all phases)", y_label="accuracy")


def show_log(lines, slot):
    text = "\n".join(lines[-400:]) if lines else "(empty)"
    slot.code(text, language=None, height=360, wrap_lines=False)


def balance(stats):
    """(ratio of biggest to smallest class, biggest, smallest) over training images."""
    counts = {c: s["train"] for c, s in stats.items() if s["train"] > 0}
    if len(counts) < 2:
        return 1.0, None, None
    big, small = max(counts, key=counts.get), min(counts, key=counts.get)
    return counts[big] / counts[small], (big, counts[big]), (small, counts[small])


def start_job(project):
    job = {"lines": [], "history": [], "stop": False, "done": False, "error": None,
           "result": None, "started": time.time(), "reported": False}

    def run():
        try:
            job["result"] = trainer.train(project, progress=job["history"].append, say=job["lines"].append,
                                          should_stop=lambda: job["stop"])
        except trainer.Stopped as e:
            job["error"] = ("stopped", str(e))
        except Exception as e:
            job["lines"].append(f"ERROR: {e}")
            job["error"] = ("failed", str(e))
        job["done"] = True

    trainer._tf()      # load TensorFlow here first, so the training thread doesn't load it in parallel
    job["thread"] = threading.Thread(target=run, daemon=True)
    JOBS[project.path] = job
    job["thread"].start()
    return job


def running(project):
    job = JOBS.get(project.path)
    return job if job and not job["done"] else None


@st.fragment(run_every=1.0)
def live(project):
    """Redrawn every second while training runs: progress, curves, log and the Stop button."""
    job = JOBS.get(project.path)
    if job is None:
        return
    if job["done"]:
        if not job["reported"]:
            job["reported"] = True
            if job["error"] and job["error"][0] == "stopped":
                log(job["error"][1], "WARNING")
                st.session_state["train_notice"] = ("warning", job["error"][1])
            elif job["error"]:
                log(f"Training failed: {job['error'][1]}", "ERROR")
                st.session_state["train_notice"] = ("error", f"Training failed: {job['error'][1]}")
            else:
                m = job["result"]
                best = m["best_val_accuracy"]
                text = (f"best validation accuracy {best:.1%} ({m['best_epoch']})" if best is not None
                        else "no validation images")
                if m.get("stopped"):
                    log(f"Training stopped by user: {text}. The best epoch so far is kept.", "WARNING")
                    st.session_state["train_notice"] = ("warning", f"■ Stopped: {text}. The best epoch so far is kept.")
                else:
                    log(f"Training done: {text}.")
                    st.session_state["train_notice"] = ("success", f"✓ Training done: {text}.")
            st.rerun()
        return

    h = job["history"]
    elapsed = time.time() - job["started"]
    if h:
        row = h[-1]
        frac = min(1.0, row["epoch"] / row["epochs"])
        text = (f"{row['phase']} · epoch {row['epoch']}/{row['epochs']} · "
                f"accuracy {row.get('accuracy', 0):.3f} · validation {row.get('val_accuracy', float('nan')):.3f}")
    else:
        frac, text = 0.0, "Loading images and building the model..."
    if job["stop"]:
        text = "Stopping after the current batch... " + text
    st.progress(frac, text=f"{text} · {elapsed / 60:.0f} min")
    history_chart(h, st)
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    if c1.button("■ Stop training", disabled=job["stop"], width="stretch"):
        job["stop"] = True
        st.rerun(scope="fragment")
    c2.caption("Stop ends training early and keeps the best epoch so far. "
               "You can switch pages: training keeps running.")
    st.markdown("**Training log**")
    show_log(job["lines"][-30:], st)


def render():
    titlebar()
    header("Training", "Neural network settings")
    project = need_project()
    cfg = project.config()
    tr = cfg["training"]
    job = running(project)

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**Settings**")
        st.caption(f"Model: {trainer.describe_model(cfg['impulse'])} · change it in **Architecture**")
        with st.form("train_settings", border=False):
            c1, c2 = st.columns(2)
            epochs = c1.number_input("Epochs", 1, 300, int(tr["epochs"]))
            batch = c2.selectbox("Batch size", [8, 16, 32, 64], index=[8, 16, 32, 64].index(tr["batch_size"]))
            lr = c1.number_input("Learning rate", 0.00001, 0.1, float(tr["learning_rate"]), format="%.5f")
            val = c2.slider("Validation share", 0.1, 0.3, float(tr["validation_split"]), 0.05)
            devs = dict(trainer.devices())
            cur = tr.get("device", "cpu")
            device = st.radio("Train on", list(devs), index=list(devs).index(cur) if cur in devs else 0,
                              format_func=devs.get, horizontal=True)
            if len(devs) == 1:
                st.caption("No GPU visible to TensorFlow, so training uses the CPU. TensorFlow on Windows "
                           "can't use NVIDIA GPUs (since TF 2.11); to train on your GPU, run the app in WSL "
                           "with `pip install tensorflow[and-cuda]`.")
            aug = st.toggle("Data augmentation", value=tr["augmentation"],
                            help="Random flips, rotations, zooms and contrast changes. Helps a lot with small datasets.")
            mode = trainer.effective_mode(cfg["impulse"])
            unfreeze = float(tr.get("unfreeze", 0.3))
            if mode == "finetune":
                unfreeze = st.slider("Fine-tuning: retrain the last part of the base network", 0.1, 0.6,
                                     unfreeze, 0.05, format="%.2f",
                                     help="Share of the base network's layers unfrozen in the second phase "
                                          "(BatchNorm stays frozen, learning rate / 10).")
            st.caption(f"Training mode: **{trainer.MODES[mode]['name']}** · change it in **Architecture**")
            stats = project.stats()
            ready = len([c for c in stats if stats[c]["train"] >= 2]) >= 2
            ratio, big, small = balance(stats)
            if ready and ratio > 3:
                st.warning(f"Unbalanced classes: **{big[0]}** has {big[1]} training images but **{small[0]}** "
                           f"only {small[1]} ({ratio:.0f}×). The model will lean towards {big[0]} and the "
                           f"accuracy will look better than it is. Add images to {small[0]} or remove some "
                           f"from {big[0]} (Data capture).")
            start = st.form_submit_button("Training is running..." if job else "Start training",
                                          type="primary", width="stretch", disabled=bool(job))

    with right.container(border=True):
        st.markdown("**Training output**")
        notice = st.session_state.pop("train_notice", None)
        if notice:
            getattr(st, notice[0])(notice[1])
        slot_status = st.empty()
        slot_chart = st.empty()
        slot_metrics = st.container()

    if start and not job:
        if not ready:
            log("Training: add at least 2 classes with training images first.", "ERROR")
            st.rerun()
        project.update_config("training", epochs=int(epochs), learning_rate=float(lr), batch_size=int(batch),
                              augmentation=bool(aug), unfreeze=float(unfreeze), validation_split=float(val),
                              device=device)
        log(f"Training started: {trainer.describe_model(cfg['impulse'])}, {int(epochs)} epochs on {devs[device]}.")
        if ratio > 3:
            log(f"Unbalanced classes ({big[0]} {big[1]} / {small[0]} {small[1]}).", "WARNING")
        start_job(project)
        st.rerun()

    if job or (JOBS.get(project.path) and not JOBS[project.path]["reported"]):
        with right:
            live(project)
        console()
        return

    with st.container(border=True):
        st.markdown("**Training log**")
        slot_log = st.empty()

    m = project.metrics()
    with slot_metrics:
        if project.has_model() and m.get("history"):
            k1, k2, k3, k4 = st.columns(4)
            best = m.get("best_val_accuracy")
            k1.metric("Best validation accuracy", f"{best:.1%}" if best is not None else "-")
            be = m.get("best_epoch", "-")
            k2.metric("Best epoch", be.split("epoch")[-1].strip() if "epoch" in be else be,
                      help=be, delta=be.split(" epoch")[0], delta_color="off", delta_arrow="off")
            k3.metric("Parameters", f"{m.get('params', 0):,}")
            k4.metric("Train / validation", f"{m.get('n_train', 0)} / {m.get('n_val', 0)}")
            history_chart(m["history"], slot_chart)
            st.caption(("Training was stopped early. " if m.get("stopped") else "")
                       + "The weights of the best epoch are kept. Next: **Quantization Lab**.")
        else:
            slot_status.caption("No model trained yet. Set the options and click **Start training**.")
    log_file = project.model_file("train_log.txt")
    last = JOBS.get(project.path)
    if last and last["error"]:
        show_log(last["lines"], slot_log)
    elif os.path.exists(log_file):
        with open(log_file) as f:
            show_log(f.read().splitlines(), slot_log)
    else:
        slot_log.caption("The log appears here while training runs.")
    console()
