"""
Object detection with YOLOv5n (classic, anchor-based) for the OpenMV Cam H7 Plus.

Why this model: on the H7 Plus the newer YOLO heads (YOLOv8n, YOLOv5nu) load but crash during inference,
while the classic anchor-based YOLOv5n runs (about 4 s per frame at 224x224, model in ROMFS).

The app does not train YOLO itself. It drives the tools you already installed:
  - training : the ultralytics/yolov5 repository, run with the Python of your "yolo" conda env (PyTorch + CUDA)
  - export   : yolov5's export.py to int8 TFLite. On Windows this runs in WSL (env "yolo_old" with TensorFlow),
               because TFLite export does not run on Windows.
Their paths are kept in projects/.tools.json and can be changed on the Training and Quantization pages.
"""
import csv
import glob
import json
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import numpy as np

from .project import ROOT

IS_WINDOWS = sys.platform == "win32"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

DET_ARCH = {
    "yolov5n": dict(
        name="YOLOv5n (classic)", family="COCO pretrained", weights="yolov5n.pt", cfg="models/yolov5n.yaml",
        sizes=(160, 192, 224, 256, 320), default_size=224,
        board="about 4 s per frame at 224x224 on the H7 Plus (measured); model must go in ROMFS",
        note="Anchor-based YOLOv5 nano, 1.8 M parameters. The YOLO version proven to run on the H7 Plus. "
             "Newer heads (YOLOv8n, YOLOv5nu) crashed the board during inference."),
}

MODES = {
    "scratch": dict(name="Train from scratch",
                    help="Random starting weights (yolov5n.yaml). Needs thousands of labelled images."),
    "transfer": dict(name="Transfer learning",
                     help="Starts from the COCO weights and freezes the backbone (first 10 layers); only the neck "
                          "and detection head learn. Good for small datasets."),
    "finetune": dict(name="Fine-tuning",
                     help="Starts from the COCO weights and retrains every layer. Usually the most accurate with a "
                          "few hundred images per class."),
}

DEFAULT_DETECT = {
    "model": "yolov5n", "image_size": 224, "mode": "finetune",
    "epochs": 50, "batch_size": 64, "device": "0", "conf": 0.25, "classes": [], "dataset_dir": "",
}

# Operators the H7 Plus runs. Detection models also need RESIZE_NEAREST_NEIGHBOR and STRIDED_SLICE
# (OpenMV's own YOLOv5 uses them). TRANSPOSE + SOFTMAX in a detection head = YOLOv8-style DFL head, which
# loaded but crashed during inference in our tests.
DET_OPS = {"ADD", "AVERAGE_POOL_2D", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE",
           "FULLY_CONNECTED", "HARD_SWISH", "LOGISTIC", "MAX_POOL_2D", "MEAN", "MUL", "PAD", "QUANTIZE",
           "RELU", "RELU6", "RESHAPE", "SUB", "TANH", "RESIZE_NEAREST_NEIGHBOR", "STRIDED_SLICE",
           "TRANSPOSE", "SOFTMAX"}
RISKY_OPS = {"TRANSPOSE", "SOFTMAX"}
ROMFS_TOTAL_MB, ROMFS_DEFAULT_USED_MB = 8.0, 2.34


# ---------------------------------------------------------------- tools (machine settings)
TOOLS_FILE = os.path.join(ROOT, ".tools.json")


def _guess_yolo_python(env="yolo"):
    prefix = os.environ.get("CONDA_PREFIX", "")
    roots = []
    if prefix:
        roots.append(os.path.dirname(prefix) if os.path.basename(os.path.dirname(prefix)) == "envs"
                     else os.path.join(prefix, "envs"))
    home = os.path.expanduser("~")
    roots += [os.path.join(home, d, "envs") for d in ("miniconda3", "anaconda3", "Miniconda3", "Anaconda3")]
    for r in roots:
        p = os.path.join(r, env, "python.exe" if IS_WINDOWS else os.path.join("bin", "python"))
        if os.path.exists(p):
            return p
    return ""


def _guess_yolov5_dir():
    app = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../AI Model tool/OpenMV_pipeline
    for cand in (os.path.join(app, "..", "..", "yolo_nano", "yolov5"), os.path.join(app, "yolov5"),
                 os.path.join(app, "..", "yolov5")):
        if os.path.exists(os.path.join(cand, "train.py")):
            return os.path.abspath(cand)
    return ""


def tools():
    t = dict(yolo_python="", yolov5_dir="", export_in_wsl=IS_WINDOWS, wsl_env="yolo_old",
             wsl_conda_sh="~/miniconda3/etc/profile.d/conda.sh", export_python="")
    if os.path.exists(TOOLS_FILE):
        t.update(json.load(open(TOOLS_FILE)))
    if not t["yolo_python"]:
        t["yolo_python"] = _guess_yolo_python()
    if not t["yolov5_dir"]:
        t["yolov5_dir"] = _guess_yolov5_dir()
    return t


def save_tools(**values):
    t = tools()
    t.update(values)
    os.makedirs(ROOT, exist_ok=True)
    with open(TOOLS_FILE, "w") as f:
        json.dump(t, f, indent=2)
    return t


def check_tools(t=None):
    """List of problems with the tool settings (empty = ready to train)."""
    t = t or tools()
    errs = []
    if not t["yolo_python"] or not os.path.exists(t["yolo_python"]):
        errs.append("Python of the YOLO env not found. Set it to e.g. C:\\Users\\<you>\\miniconda3\\envs\\yolo\\python.exe")
    if not t["yolov5_dir"] or not os.path.exists(os.path.join(t["yolov5_dir"], "train.py")):
        errs.append("yolov5 folder not found (the one from `git clone https://github.com/ultralytics/yolov5`).")
    return errs


def to_wsl(path):
    """D:\\a\\b c -> /mnt/d/a/b c"""
    p = path if re.match(r"^[A-Za-z]:[\\/]", path) else os.path.abspath(path)
    if re.match(r"^[A-Za-z]:[\\/]", p):
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p.replace("\\", "/")


# ---------------------------------------------------------------- project helpers
def settings(project):
    cfg = project.config()
    d = dict(DEFAULT_DETECT)
    d.update(cfg.get("detect", {}))
    return d


def update(project, **values):
    cfg = project.config()
    d = dict(DEFAULT_DETECT)
    d.update(cfg.get("detect", {}))
    d.update(values)
    cfg["detect"] = d
    project.save_config(cfg)
    return d


def data_root(project):
    """Dataset folder: an existing folder the user pointed to, or the project's own copy."""
    d = settings(project)["dataset_dir"]
    return d if d else os.path.join(project.path, "detect")


def run_dir(project):
    return os.path.join(project.models_dir, "yolo")


def describe(det):
    a = DET_ARCH.get(det["model"], DET_ARCH["yolov5n"])
    return f"{a['name']} ({MODES[det['mode']]['name'].lower()}), {det['image_size']}x{det['image_size']} RGB"


def allowed_sizes(model="yolov5n"):
    return list(DET_ARCH[model]["sizes"])


# ---------------------------------------------------------------- dataset
def _read_names(yaml_path):
    """Class names from a YOLO data.yaml (list or dict form) without needing PyYAML."""
    try:
        import yaml
        d = yaml.safe_load(open(yaml_path, encoding="utf-8"))
        names = d.get("names", [])
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
        return [str(n) for n in names]
    except ImportError:
        pass
    text = open(yaml_path, encoding="utf-8").read()
    m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if m:
        return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
    found = re.findall(r"^\s+(\d+)\s*:\s*(.+)$", text, re.M)
    return [n.strip().strip("'\"") for _, n in sorted(found, key=lambda x: int(x[0]))]


def _find_splits(root):
    """{"train": (images_dir, labels_dir), "val": ...} for the YOLO layouts (train, val, valid, train2017...)."""
    from .datasets import split_name
    out = {}
    for dirpath, dirnames, _ in os.walk(root):
        base = os.path.basename(dirpath)
        parent = os.path.basename(os.path.dirname(dirpath))
        s = split_name(base)
        if s and parent.lower() == "images":                       # images/train + labels/train
            lab = os.path.join(os.path.dirname(os.path.dirname(dirpath)), "labels", base)
            if os.path.isdir(lab):
                out.setdefault(s, (dirpath, lab))
        s = split_name(parent)
        if s and base.lower() == "images":                         # train/images + train/labels (Roboflow)
            lab = os.path.join(os.path.dirname(dirpath), "labels")
            if os.path.isdir(lab):
                out.setdefault(s, (dirpath, lab))
    return out


def _find_yaml(root):
    for pat in ("data.yaml", "*.yaml"):
        hits = glob.glob(os.path.join(root, "**", pat), recursive=True)
        hits = [h for h in hits if _read_names(h)]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def write_yaml(project, wsl=False):
    """dataset.yaml for yolov5 (absolute paths). wsl=True writes the copy with /mnt/... paths."""
    root = data_root(project)
    splits = _find_splits(root)
    det = settings(project)
    conv = to_wsl if wsl else (lambda p: os.path.abspath(p).replace("\\", "/"))
    lines = [f"train: '{conv(splits['train'][0])}'", f"val: '{conv(splits.get('val', splits['train'])[0])}'",
             f"nc: {len(det['classes'])}", "names: [" + ", ".join(repr(c) for c in det["classes"]) + "]"]
    os.makedirs(project.models_dir, exist_ok=True)
    path = project.model_file("dataset_wsl.yaml" if wsl else "dataset.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def extract_zip(project, file_like, say=print):
    """Unzip an uploaded dataset into the project (detect_src/) and return the folder to scan."""
    dst = os.path.join(project.path, "detect_src")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    with zipfile.ZipFile(file_like) as z:
        z.extractall(dst)
    say(f"Unzipped into {dst}")
    return dst


def can_use_in_place(info, keep):
    """A YOLO folder with train + val and all its classes kept can be used as it is (nothing written)."""
    return (info["format"] == "YOLO txt" and keep == info["classes"] and {"train", "val"} <= set(info["images"])
            and not info.get("note"))


def apply_dataset(project, info, keep, val_share=0.15, background=0.0, say=print):
    """Use a scanned dataset with the chosen classes: in place if possible, else converted into detect/."""
    from . import datasets
    if not keep:
        raise ValueError("Pick at least one class.")
    if can_use_in_place(info, keep):
        update(project, dataset_dir=info["root"], classes=keep)
        say(f"Using the YOLO dataset in place: {info['root']}")
    else:
        out = os.path.join(project.path, "detect")
        shutil.rmtree(out, ignore_errors=True)
        say(f"Converting {info['format']} -> YOLO with classes {keep} into {out} ...")
        datasets.convert(info, keep, out, val_share=val_share, background=background, say=say)
        update(project, dataset_dir="", classes=keep)
    st = stats(project, refresh=True)
    project.save_metrics(detect=None, detect_export=None, detect_bench=None)
    say(f"Dataset ready: train {st['train']['images']:,} images, val {st['val']['images']:,} images")
    return st


def import_zip(project, file_like, say=print):
    """Old API (kept for scripts): unzip, scan and keep every class."""
    from . import datasets
    info = datasets.scan(extract_zip(project, file_like, say), say)
    return apply_dataset(project, info, info["classes"], say=say)


def use_folder(project, folder, names=None, say=print):
    """Old API (kept for scripts): scan a folder; `names` = classes to keep (default: all)."""
    from . import datasets
    info = datasets.scan(folder, say)
    keep = [n for n in (names or info["classes"]) if n in info["classes"]] if names else info["classes"]
    if names and not keep:                    # no class names in the folder: the names are labels for ids 0..n-1
        info["classes"] = list(names) + info["classes"][len(names):]
        info["note"] = ""
        keep = list(names)
    return apply_dataset(project, info, keep, say=say)


def _make_val(dst, say, share=0.15):
    imgs = sorted(os.listdir(os.path.join(dst, "images", "train")))
    random.Random(0).shuffle(imgs)
    n = max(1, int(len(imgs) * share))
    for split in ("images", "labels"):
        os.makedirs(os.path.join(dst, split, "val"), exist_ok=True)
    for img in imgs[:n]:
        shutil.move(os.path.join(dst, "images", "train", img), os.path.join(dst, "images", "val", img))
        lab = os.path.splitext(img)[0] + ".txt"
        src = os.path.join(dst, "labels", "train", lab)
        if os.path.exists(src):
            shutil.move(src, os.path.join(dst, "labels", "val", lab))
    say(f"No validation split in the dataset: moved {n} training images ({share:.0%}) to val.")


def stats(project, refresh=False):
    """{"train": {"images", "boxes": [per class]}, "val": {...}} (cached in models/det_stats.json)."""
    cache = project.model_file("det_stats.json")
    if not refresh and os.path.exists(cache):
        return json.load(open(cache))
    det = settings(project)
    nc = len(det["classes"])
    out = {}
    splits = _find_splits(data_root(project)) if os.path.isdir(data_root(project)) else {}
    for split in ("train", "val"):
        boxes, n_img = [0] * nc, 0
        if split in splits:
            img_dir, lab_dir = splits[split]
            n_img = sum(1 for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
            for f in os.listdir(lab_dir):
                if not f.endswith(".txt"):
                    continue
                for line in open(os.path.join(lab_dir, f)):
                    parts = line.split()
                    if parts and parts[0].isdigit() and int(parts[0]) < nc:
                        boxes[int(parts[0])] += 1
        out[split] = dict(images=n_img, boxes=boxes)
    os.makedirs(project.models_dir, exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


def samples(project, n=6, split="val"):
    """[(image_path, [(cls, cx, cy, w, h), ...])] for the dataset preview."""
    splits = _find_splits(data_root(project))
    if split not in splits:
        split = "train"
    if split not in splits:
        return []
    img_dir, lab_dir = splits[split]
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
    random.Random(1).shuffle(imgs)
    out = []
    for f in imgs[:n]:
        lab = os.path.join(lab_dir, os.path.splitext(f)[0] + ".txt")
        boxes = []
        if os.path.exists(lab):
            for line in open(lab):
                p = line.split()
                if len(p) >= 5:
                    boxes.append((int(p[0]), *map(float, p[1:5])))
        out.append((os.path.join(img_dir, f), boxes))
    return out


# ---------------------------------------------------------------- running tools
def _stream(cmd, say, cwd=None, on_tick=None, shell=False):
    """Run a command, pass its output to say() line by line (progress-bar lines are thinned out)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            text=True, encoding="utf-8", errors="replace", shell=shell, bufsize=1)
    q = queue.Queue()

    def reader():
        for line in proc.stdout:
            q.put(ANSI.sub("", line).rstrip())
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    lines, last_bar = [], 0.0
    try:
        while True:
            try:
                line = q.get(timeout=1.0)
            except queue.Empty:
                if on_tick:
                    on_tick()
                continue
            if line is None:
                break
            if not line.strip():
                continue
            lines.append(line)
            is_bar = "it/s" in line or "s/it" in line or "%|" in line or "━" in line
            if is_bar and "100%" not in line and time.time() - last_bar < 2.0:
                continue
            last_bar = time.time() if is_bar else last_bar
            say(line)
            if on_tick:
                on_tick()
        proc.wait()
    finally:
        if proc.poll() is None:                      # page closed or stopped: do not leave it running
            proc.kill()
    return proc.returncode, lines


def _read_results(csv_path):
    if not os.path.exists(csv_path):
        return []
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v.strip() for k, v in r.items() if k}
            try:
                rows.append(dict(
                    epoch=int(float(r["epoch"])) + 1,
                    box_loss=float(r.get("train/box_loss", "nan")),
                    obj_loss=float(r.get("train/obj_loss", "nan")),
                    cls_loss=float(r.get("train/cls_loss", "nan")),
                    precision=float(r.get("metrics/precision", "nan")),
                    recall=float(r.get("metrics/recall", "nan")),
                    map50=float(r.get("metrics/mAP50", r.get("metrics/mAP_0.5", "nan"))),
                    map=float(r.get("metrics/mAP50-95", r.get("metrics/mAP_0.5:0.95", "nan")))))
            except (KeyError, ValueError):
                continue
    return rows


_VAL_LINE = re.compile(r"^\s*(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")


def _simple_yaml(path):
    """Tiny reader for the flat key: value lines of yolov5's opt.yaml / data yaml (no PyYAML needed)."""
    out = {}
    try:
        import yaml                                               # use PyYAML when it is installed
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" in line and not line.startswith((" ", "-", "#")):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


def import_run(project, folder):
    """Use a yolov5 training run made outside the app (e.g. yolov5/runs/train/exp3) as this project's model.
    Copies weights/best.pt and reads results.csv (curves) and opt.yaml (image size, epochs, mode)."""
    folder = folder.strip().strip('"')
    best = os.path.join(folder, "weights", "best.pt")
    csv_path = os.path.join(folder, "results.csv")
    if not os.path.exists(best):
        raise FileNotFoundError(f"No weights/best.pt in {folder}. Pick the run folder, e.g. ...\\yolov5\\runs\\train\\exp3.")
    with open(csv_path, encoding="utf-8") as f:
        header = f.readline()
    if "obj_loss" not in header:
        raise ValueError("This run was not made with the classic yolov5 repo (no obj_loss column): it looks like an "
                         "Ultralytics YOLOv8/YOLOv5u run, whose heads crash on the H7 Plus. Train with the yolov5 repo.")
    history = _read_results(csv_path)
    if not history:
        raise ValueError(f"results.csv in {folder} has no epochs.")
    opt = _simple_yaml(os.path.join(folder, "opt.yaml")) if os.path.exists(os.path.join(folder, "opt.yaml")) else {}
    det = settings(project)
    size = opt.get("imgsz", det["image_size"])
    size = int(size[0] if isinstance(size, (list, tuple)) else str(size).strip("[]").split(",")[0])
    weights = str(opt.get("weights", "x"))
    mode = "scratch" if weights in ("", "''", "None") else ("transfer" if str(opt.get("freeze", "[0]")) not in
                                                             ("[0]", "0", "") else "finetune")
    classes = det["classes"]
    if not classes and opt.get("data") and os.path.exists(str(opt["data"])):
        names = _simple_yaml(str(opt["data"])).get("names", [])
        classes = list(names.values()) if isinstance(names, dict) else list(names)
    if not classes:
        raise ValueError("Import the dataset on the Dataset page first, so the app knows the class names.")
    h = max(history, key=lambda r: r["map50"])
    overall = dict(precision=h["precision"], recall=h["recall"], map50=h["map50"], map=h["map"])
    os.makedirs(project.models_dir, exist_ok=True)
    shutil.copy(best, project.model_file("detector.pt"))
    for f in glob.glob(project.model_file("detector*.tflite")):
        os.remove(f)
    update(project, image_size=size, mode=mode, epochs=len(history), classes=classes)
    res = dict(model=det["model"], mode=mode, image_size=size, classes=classes, epochs=len(history),
               minutes=0, overall=overall, per_class={}, history=history, imported_from=folder,
               when=time.strftime("%Y-%m-%d %H:%M"))
    project.save_metrics(detect=res, detect_export=None, detect_bench=None)
    return res


def train(project, progress=None, say=print):
    """Train YOLOv5n with the yolov5 repo. progress(row) is called after each epoch with the results.csv row."""
    t = tools()
    errs = check_tools(t)
    if errs:
        raise RuntimeError(" ".join(errs))
    det = settings(project)
    if len(det["classes"]) < 1:
        raise RuntimeError("Import a detection dataset first (Data page).")
    a = DET_ARCH[det["model"]]
    yaml_path = write_yaml(project)
    out_dir = run_dir(project)
    shutil.rmtree(os.path.join(out_dir, "train"), ignore_errors=True)
    cmd = [t["yolo_python"], "-u", "train.py", "--img", str(det["image_size"]), "--batch", str(det["batch_size"]),
           "--epochs", str(det["epochs"]), "--data", yaml_path, "--device", str(det["device"]),
           "--project", out_dir, "--name", "train", "--exist-ok"]
    if det["mode"] == "scratch":
        cmd += ["--weights", "", "--cfg", a["cfg"]]
    else:
        cmd += ["--weights", a["weights"]]
        if det["mode"] == "transfer":
            cmd += ["--freeze", "10"]
    say(f"Model        : {describe(det)}")
    say(f"Classes      : {det['classes']}")
    say(f"Command      : {' '.join(cmd)}")
    say("")

    csv_path = os.path.join(out_dir, "train", "results.csv")
    seen = {"n": 0}

    def tick():
        rows = _read_results(csv_path)
        if len(rows) > seen["n"]:
            seen["n"] = len(rows)
            if progress:
                progress(rows[-1], rows, det["epochs"])

    t0 = time.time()
    code, lines = _stream(cmd, say, cwd=t["yolov5_dir"], on_tick=tick)
    tick()
    best = os.path.join(out_dir, "train", "weights", "best.pt")
    if code != 0 or not os.path.exists(best):
        tail = " | ".join(lines[-6:])
        raise RuntimeError(f"Training stopped with an error (code {code}). Last output: {tail}")

    per_class, overall = {}, {}
    names = set(det["classes"]) | {"all"}
    for line in lines[-40:]:
        m = _VAL_LINE.match(line)
        if m and m.group(1) in names:
            vals = dict(images=int(m.group(2)), instances=int(m.group(3)), precision=float(m.group(4)),
                        recall=float(m.group(5)), map50=float(m.group(6)), map=float(m.group(7)))
            (overall if m.group(1) == "all" else per_class).update(
                vals if m.group(1) == "all" else {m.group(1): vals})
    history = _read_results(csv_path)
    if not overall and history:
        h = max(history, key=lambda r: r["map50"])
        overall = dict(precision=h["precision"], recall=h["recall"], map50=h["map50"], map=h["map"])
    shutil.copy(best, project.model_file("detector.pt"))
    for f in glob.glob(project.model_file("detector*.tflite")):
        os.remove(f)                                            # old exports belong to the previous model
    res = dict(model=det["model"], mode=det["mode"], image_size=det["image_size"], classes=det["classes"],
               epochs=det["epochs"], minutes=round((time.time() - t0) / 60, 1), overall=overall,
               per_class=per_class, history=history, when=time.strftime("%Y-%m-%d %H:%M"))
    project.save_metrics(detect=res, detect_export=None, detect_bench=None)
    with open(project.model_file("det_train_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    say("")
    say(f"Done in {res['minutes']} min · mAP50 {overall.get('map50', float('nan')):.3f}")
    return res


def has_model(project):
    return os.path.exists(project.model_file("detector.pt"))


def tflite_path(project):
    return project.model_file("detector_int8.tflite")


def default_board_name(project):
    return f"{project.name}_yolov5n.tflite".replace(" ", "_")


def board_name(project):
    """File name of the model in ROMFS (default unique per project; can be changed on the Board page)."""
    return settings(project).get("romfs_name") or default_board_name(project)


def export(project, say=print):
    """best.pt -> int8 TFLite with yolov5's export.py (in WSL on Windows)."""
    t = tools()
    if not has_model(project):
        raise RuntimeError("Train a detector first.")
    det = settings(project)
    best = os.path.join(run_dir(project), "train", "weights", "best.pt")
    if not os.path.exists(best):
        shutil.copy(project.model_file("detector.pt"), best)
    out = os.path.join(os.path.dirname(best), "best-int8.tflite")
    if os.path.exists(out):
        os.remove(out)
    args = ["--include", "tflite", "--int8", "--img", str(det["image_size"])]
    if t["export_in_wsl"]:
        yaml_wsl = write_yaml(project, wsl=True)
        script = (f"source {t['wsl_conda_sh']} && conda activate {t['wsl_env']} && "
                  f"cd '{to_wsl(t['yolov5_dir'])}' && python -u export.py --weights '{to_wsl(best)}' "
                  f"{' '.join(args)} --data '{to_wsl(yaml_wsl)}'")
        cmd = ["wsl", "-e", "bash", "-lc", script]
        say("Exporting in WSL (TFLite export does not run on Windows)...")
    else:
        py = t.get("export_python") or t["yolo_python"]
        cmd = [py, "-u", "export.py", "--weights", best, *args, "--data", write_yaml(project)]
    say("Command: " + (cmd[-1] if t["export_in_wsl"] else " ".join(cmd)))
    code, lines = _stream(cmd, say, cwd=None if t["export_in_wsl"] else t["yolov5_dir"])
    if code != 0 or not os.path.exists(out):
        tail = " | ".join(lines[-6:])
        raise RuntimeError(f"Export failed (code {code}). Last output: {tail}")
    shutil.copy(out, tflite_path(project))
    res = check(project)
    project.save_metrics(detect_export=res)
    return res


# ---------------------------------------------------------------- checks on the PC
def _interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    return it


def check(project, n_images=40):
    """Board check (format + operators) and an int8 accuracy check on validation images, on the PC."""
    det = settings(project)
    path = tflite_path(project)
    it = _interpreter(path)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    try:
        ops = sorted({o["op_name"] for o in it._get_ops_details()} - {"DELEGATE"})
    except Exception:
        ops = []
    nc = len(det["classes"])
    size_mb = os.path.getsize(path) / 1e6
    problems, warnings = [], []
    shape = [int(v) for v in out["shape"]]
    if len(shape) != 3 or shape[2] != 5 + nc:
        problems.append(f"Output {shape} is not the classic YOLOv5 layout (1, N, {5 + nc}).")
    if str(np.dtype(inp["dtype"])) not in ("uint8", "int8"):
        problems.append(f"Input is {np.dtype(inp['dtype'])}, not 8-bit: not fully quantized.")
    bad = [o for o in ops if o not in DET_OPS]
    if bad:
        problems.append("Operators the board does not have: " + ", ".join(bad))
    if RISKY_OPS & set(ops):
        warnings.append("TRANSPOSE/SOFTMAX found: a YOLOv8-style head. That kind crashed the H7 Plus in our tests.")
    free = ROMFS_TOTAL_MB - ROMFS_DEFAULT_USED_MB
    if size_mb > free:
        warnings.append(f"{size_mb:.2f} MB is more than the ~{free:.1f} MB free in ROMFS: delete some of OpenMV's "
                        "models in the ROMFS editor first.")

    # int8 accuracy on validation images (same decoding as on the board)
    acc = _pc_eval(project, it, inp, out, n_images)
    return dict(when=time.strftime("%Y-%m-%d %H:%M"), size_mb=round(size_mb, 2),
                input=dict(shape=[int(v) for v in inp["shape"]], dtype=str(np.dtype(inp["dtype"]))),
                output=dict(shape=shape, dtype=str(np.dtype(out["dtype"])),
                            scale=float(out["quantization"][0]), zero=int(out["quantization"][1])),
                ops=ops, problems=problems, warnings=warnings, board_ok=not problems, pc=acc)


def decode(rows, conf, iou_thr=0.45, size=None):
    """rows: (N, 5+nc) float array -> [(score, cls, x1, y1, x2, y2)] in 0..1, after per-class NMS."""
    if rows.shape[0] == 0:
        return []
    xywh = rows[:, :4].copy()                                  # yolov5's TFLite export gives 0..1 coordinates
    obj = rows[:, 4]
    cls = rows[:, 5:]
    c = cls.argmax(1)
    score = obj * cls[np.arange(len(c)), c]
    keep = score >= conf
    xywh, score, c = xywh[keep], score[keep], c[keep]
    boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                      xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1) if len(score) else np.zeros((0, 4))
    order = np.argsort(-score)
    out = []
    for i in order:
        b = boxes[i]
        if all(o[1] != c[i] or _iou(b, o[2:]) < iou_thr for o in out):
            out.append((float(score[i]), int(c[i]), *map(float, b)))
    return out


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def run_tflite(it, inp, out, image):
    """PIL image -> decoded rows (N, 5+nc) float. The image is stretched to the input size, like ml.Model."""
    s = int(inp["shape"][1])
    x = np.asarray(image.convert("RGB").resize((s, s)), dtype=np.float32) / 255.0
    q_s, q_z = inp["quantization"]
    if inp["dtype"] in (np.uint8, np.int8):
        x = np.clip(np.round(x / q_s + q_z), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
    it.set_tensor(inp["index"], x[None])
    it.invoke()
    y = it.get_tensor(out["index"])[0].astype(np.float32)
    o_s, o_z = out["quantization"]
    if out["dtype"] in (np.uint8, np.int8):
        y = (y - o_z) * o_s
    return y


def _pc_eval(project, it, inp, out, n_images, conf=0.25, iou_thr=0.5):
    from PIL import Image
    det = settings(project)
    nc = len(det["classes"])
    items = samples(project, n=n_images, split="val")
    tp, fp, n_gt = [0] * nc, [0] * nc, [0] * nc
    scores = []
    t0 = time.time()
    for path, gts in items:
        rows = run_tflite(it, inp, out, Image.open(path))
        preds = decode(rows, conf, size=int(inp["shape"][1]))
        scores.append(float((rows[:, 4] * rows[:, 5:].max(1)).max()) if len(rows) else 0.0)
        gt = [(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for c, cx, cy, w, h in gts if c < nc]
        for c, *_ in gt:
            n_gt[c] += 1
        used = set()
        for s, c, *b in preds:
            match = [j for j, g in enumerate(gt) if g[0] == c and j not in used and _iou(b, g[1:]) >= iou_thr]
            if match:
                used.add(match[0])
                tp[c] += 1
            else:
                fp[c] += 1
    ms = (time.time() - t0) * 1000 / max(1, len(items))
    per = {}
    for k, name in enumerate(det["classes"]):
        per[name] = dict(gt=n_gt[k], tp=tp[k], fp=fp[k],
                         recall=round(tp[k] / n_gt[k], 3) if n_gt[k] else None,
                         precision=round(tp[k] / (tp[k] + fp[k]), 3) if tp[k] + fp[k] else None)
    T, F, G = sum(tp), sum(fp), sum(n_gt)
    return dict(n_images=len(items), conf=conf, iou=iou_thr, ms_per_image=round(ms, 1),
                recall=round(T / G, 3) if G else None, precision=round(T / (T + F), 3) if T + F else None,
                mean_best_score=round(float(np.mean(scores)), 3) if scores else None, per_class=per)


def predict_image(project, image, conf=None):
    """For the preview on the Quantization page: [(score, label, x1, y1, x2, y2)] in pixels of `image`."""
    det = settings(project)
    it = _interpreter(tflite_path(project))
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    rows = run_tflite(it, inp, out, image)
    W, H = image.size
    return [(s, det["classes"][c] if c < len(det["classes"]) else str(c), x1 * W, y1 * H, x2 * W, y2 * H)
            for s, c, x1, y1, x2, y2 in decode(rows, det["conf"] if conf is None else conf,
                                                size=int(inp["shape"][1]))]


# ---------------------------------------------------------------- board
MAIN_TEMPLATE = '''# OpenMV ML Studio - object detection
# Project: {project}  ·  Model: {model}  ·  Classes: {labels}
#
# 1. In OpenMV IDE: Tools -> ROM File System -> Edit ROMFS on OpenMV Cam
#    Add File -> {romfs_name}  ->  Commit (write to the camera).
#    The model is too big for RAM; in ROMFS it runs straight from flash (about 0.7 MB of RAM).
# 2. Mount the camera upright (software rotation crashed the board during inference).
# 3. Run this script. One frame takes about 4 s at 224x224 on the H7 Plus.
import csi, time, ml, gc

LABELS = {labels}
CONF = {conf}            # minimum score (object x class)
IOU = 0.3                # boxes of the same class overlapping more than this are merged
SIZE = {size}

cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=2000)

net = ml.Model("/rom/{romfs_name}")
NC = len(LABELS)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-6)


clock = time.clock()
while True:
    clock.tick()
    gc.collect()
    img = cam.snapshot()
    W, H = img.width(), img.height()
    t0 = time.ticks_ms()
    arr = net.predict([img])[0].reshape(({n_rows}, 5 + NC))
    ms = time.ticks_diff(time.ticks_ms(), t0)

    found = []
    for i in range({n_rows}):
        obj = float(arr[i, 4])
        if obj < CONF:
            continue
        best_c, best_p = 0, 0.0
        for k in range(NC):
            p = float(arr[i, 5 + k])
            if p > best_p:
                best_c, best_p = k, p
        score = obj * best_p
        if score < CONF:
            continue
        cx, cy, w, h = float(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2]), float(arr[i, 3])   # 0..1
        x, y = max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H))
        bw, bh = max(1, min(W - x, int(w * W))), max(1, min(H - y, int(h * H)))
        found.append((score, best_c, (x, y, bw, bh)))
    found.sort(key=lambda f: f[0], reverse=True)
    keep = []
    for f in found:
        if all(k[1] != f[1] or iou(k[2], f[2]) < IOU for k in keep):
            keep.append(f)

    for score, c, box in keep[:10]:
        img.draw_rectangle(box, color=(255, 0, 0), thickness=2)
        img.draw_string((box[0], max(0, box[1] - 10)), "%s %.2f" % (LABELS[c], score), color=(255, 0, 0))
        print("DET,%s,%.3f,%d,%d,%d,%d" % ((LABELS[c], score) + box))
    try:
        img.flush()
    except Exception:
        pass
    print("FRAME,%d,%d,%.2f" % (len(keep), ms, clock.fps()))
'''


def main_script(project):
    det = settings(project)
    m = project.metrics().get("detect_export") or {}
    n_rows = (m.get("output", {}).get("shape") or [1, 3087, 0])[1]
    return MAIN_TEMPLATE.format(project=project.name, model=describe(det), labels=repr(det["classes"]),
                                conf=det["conf"], size=det["image_size"], romfs_name=board_name(project),
                                n_rows=n_rows)


BENCH_SCRIPT = '''import csi, time, ml, gc, os
try:
    names = os.listdir("/rom")
except OSError:
    names = []
if "{romfs_name}" not in names:
    print("BENCH,missing," + ";".join(n for n in names if n.endswith(".tflite")))
else:
    cam = csi.CSI()
    cam.reset()
    cam.pixformat(csi.RGB565)
    cam.framesize(csi.QVGA)
    cam.snapshot(time=1500)
    gc.collect()
    free0 = gc.mem_free()
    t0 = time.ticks_ms()
    net = ml.Model("/rom/{romfs_name}")
    gc.collect()
    print("BENCH,load,%d,%d,%d" % (time.ticks_diff(time.ticks_ms(), t0), free0, gc.mem_free()))
    for i in range({frames}):
        img = cam.snapshot()
        t0 = time.ticks_ms()
        arr = net.predict([img])[0]
        ms = time.ticks_diff(time.ticks_ms(), t0)
        best = 0.0
        a = arr.reshape(({n_rows}, {width}))
        for r in range({n_rows}):
            o = float(a[r, 4])
            if o > best:
                best = o
        print("BENCH,frame,%d,%d,%.3f" % (i, ms, best))
        time.sleep_ms(100)
print("BENCH,done")
'''


def bench_script(project, frames=3):
    m = project.metrics().get("detect_export") or {}
    shape = m.get("output", {}).get("shape") or [1, 3087, 5 + len(settings(project)["classes"])]
    return BENCH_SCRIPT.format(romfs_name=board_name(project), frames=frames, n_rows=shape[1], width=shape[2])


def benchmark(project, cam, say=print, frames=3, timeout=120):
    """Run the model from ROMFS on the board for a few frames and time it."""
    import statistics
    if cam is None or getattr(cam, "simulated", False):
        raise RuntimeError("Connect the real board first (not the simulated camera).")
    try:
        cam.cam.streaming(False)
    except Exception:
        pass
    cam.mode = "bench"
    say(f"Running /rom/{board_name(project)} on the board ({frames} frames, about 4 s each)...")
    cam.cam.exec(bench_script(project, frames))
    buf, load, ms, best, done, raw = "", None, [], [], False, []
    t_end = time.time() + timeout
    while time.time() < t_end and not done:
        out = cam.cam.read_stdout()
        if not out:
            time.sleep(0.1)
            continue
        buf += out.decode(errors="replace") if isinstance(out, bytes) else out
        *lines, buf = buf.split("\n")
        for line in lines:
            k = line.find("BENCH,")
            p = line[k:].strip().split(",") if k >= 0 else [line.strip()]
            if p[0] != "BENCH":
                if line.strip():
                    raw.append(line.strip())
                    say("  board: " + line.strip())
                continue
            if p[1] == "missing":
                try:
                    cam.cam.stop(timeout=2)
                except Exception:
                    pass
                found = [n for n in (p[2] if len(p) > 2 else "").split(";") if n]
                raise RuntimeError(
                    f"'{board_name(project)}' is not in the board's ROMFS. Models in ROMFS now: "
                    f"{', '.join(found) or 'none'}. Either type one of those names in 'Model file name in ROMFS', "
                    "or add this model with OpenMV IDE: Tools -> ROM File System -> Edit ROMFS on OpenMV Cam -> "
                    "Add File -> Commit.")
            if p[1] == "load":
                load = dict(ms=int(p[2]), ram_kb=round((int(p[3]) - int(p[4])) / 1024, 1))
                say(f"Loaded from ROMFS in {load['ms']} ms, {load['ram_kb']:,} KB of RAM")
            elif p[1] == "frame":
                ms.append(int(p[3]))
                best.append(float(p[4]))
                say(f"  frame {int(p[2]) + 1}: {int(p[3])} ms, best object score {float(p[4]):.2f}")
            elif p[1] == "done":
                done = True
    try:
        cam.cam.stop(timeout=2)
    except Exception:
        pass
    if not ms:
        raise RuntimeError("No timing from the board. Last output: " + " | ".join(raw[-4:]) +
                           ". If the IDE or app lost the board, unplug and replug it.")
    res = dict(when=time.strftime("%Y-%m-%d %H:%M"), frames=len(ms), ms_median=statistics.median(ms),
               ms_min=min(ms), ms_max=max(ms), fps=round(1000 / statistics.median(ms), 2),
               load_ms=load["ms"] if load else None, ram_kb=load["ram_kb"] if load else None,
               best_obj=round(max(best), 3) if best else None)
    project.save_metrics(detect_bench=res)
    return res


def save_package(project):
    """Zip for the board: model, labels.txt, main.py, how-to."""
    import io
    det = settings(project)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tflite_path(project), board_name(project))
        z.writestr("labels.txt", "\n".join(det["classes"]) + "\n")
        z.writestr("main.py", main_script(project))
        z.writestr("HOW_TO.txt", (
            f"1. OpenMV IDE -> Tools -> ROM File System -> Edit ROMFS on OpenMV Cam\n"
            f"2. Add File -> {board_name(project)}  (about {os.path.getsize(tflite_path(project)) / 1e6:.1f} MB)\n"
            f"   If ROMFS is full, delete OpenMV models you do not need (micro_speech, audio_preprocessor...).\n"
            f"3. Commit -> write to the camera. If a DFU window appears, click Cancel and replug the board.\n"
            f"4. Open main.py in OpenMV IDE and run it (or copy it to the board drive to run at power-on).\n"
            f"5. Mount the camera upright. One frame takes about 4 s on the H7 Plus.\n"))
    return buf.getvalue()
