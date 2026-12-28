"""
Projects and datasets.

A project is a folder:
    projects/<name>/
        config.json                 settings (impulse design, training, deployment)
        data/train/<class>/*.jpg    training images
        data/test/<class>/*.jpg     test images (never used for training)
        models/                     trained model, .tflite files, metrics
"""
import io
import json
import os
import random
import shutil
import time
import zipfile

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "projects")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
# top folders in a zip that mean a split, not a class (val/valid folders go to the test set)
SPLIT_FOLDERS = {"train": "train", "training": "train", "test": "test", "testing": "test",
                 "val": "test", "valid": "test", "validation": "test"}

DEFAULT_CONFIG = {
    "task": "classification",
    "impulse": {
        "image_size": 96,          # model input: image_size x image_size
        "color": "rgb",            # "rgb" or "grayscale"
        "model": "mobilenetv2",    # see core.trainer.ARCH
        "alpha": 0.35,             # MobileNetV2 width
        "mode": "finetune",        # "scratch", "transfer" or "finetune" (see core.trainer.MODES)
    },
    "training": {
        "epochs": 30,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "augmentation": True,
        "unfreeze": 0.3,           # fine-tuning: share of the base network retrained in phase 2
        "validation_split": 0.2,
    },
    "deployment": {
        "variant": "int8",
        "threshold": 0.6,
        "drive": "",
    },
    "test_split": 0.2,             # share of new images that go to the test set
}


def _merge(base, extra):
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


class Project:
    def __init__(self, name):
        self.name = name
        self.path = os.path.join(ROOT, name)
        self.config_path = os.path.join(self.path, "config.json")
        self.models_dir = os.path.join(self.path, "models")

    # ------------------------------------------------------------ projects
    @staticmethod
    def list():
        os.makedirs(ROOT, exist_ok=True)
        return sorted(d for d in os.listdir(ROOT) if os.path.isfile(os.path.join(ROOT, d, "config.json")))

    @staticmethod
    def create(name, task="classification"):
        name = "".join(c for c in name.strip() if c.isalnum() or c in "-_ ").strip().replace(" ", "_")
        if not name:
            raise ValueError("Project name is empty")
        p = Project(name)
        if os.path.exists(p.config_path):
            raise ValueError(f"Project '{name}' already exists")
        for split in ("train", "test"):
            os.makedirs(os.path.join(p.path, "data", split), exist_ok=True)
        os.makedirs(p.models_dir, exist_ok=True)
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg["task"] = task if task in ("classification", "detection") else "classification"
        p.save_config(cfg)
        return p

    def task(self):
        return self.config().get("task", "classification")

    def delete(self):
        shutil.rmtree(self.path, ignore_errors=True)

    # ------------------------------------------------------------ config
    def config(self):
        with open(self.config_path) as f:
            saved = json.load(f)
        # Projects made before training modes existed: keep their old fine-tune choice.
        if "mode" not in saved.get("impulse", {}) and "fine_tune" in saved.get("training", {}):
            saved.setdefault("impulse", {})["mode"] = "finetune" if saved["training"]["fine_tune"] else "transfer"
        return _merge(DEFAULT_CONFIG, saved)

    def save_config(self, cfg):
        os.makedirs(self.path, exist_ok=True)
        with open(self.config_path, "w") as f:
            json.dump(cfg, f, indent=2)

    def update_config(self, section, **values):
        cfg = self.config()
        cfg[section].update(values)
        self.save_config(cfg)
        return cfg

    # ------------------------------------------------------------ data
    def split_dir(self, split):
        return os.path.join(self.path, "data", split)

    def classes(self):
        names = set()
        for split in ("train", "test"):
            d = self.split_dir(split)
            if os.path.isdir(d):
                names.update(n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n)))
        return sorted(names)

    def add_class(self, name):
        name = "".join(c for c in name.strip().lower() if c.isalnum() or c in "-_")
        if not name:
            raise ValueError("Class name is empty")
        for split in ("train", "test"):
            os.makedirs(os.path.join(self.split_dir(split), name), exist_ok=True)
        return name

    def images(self, split, label=None):
        """List of (path, label) for one split."""
        out = []
        d = self.split_dir(split)
        for c in ([label] if label else self.classes()):
            cd = os.path.join(d, c)
            if os.path.isdir(cd):
                out += [(os.path.join(cd, f), c) for f in sorted(os.listdir(cd)) if f.lower().endswith(IMG_EXT)]
        return out

    def stats(self):
        """{class: {"train": n, "test": n}}"""
        return {c: {s: len(self.images(s, c)) for s in ("train", "test")} for c in self.classes()}

    def _pick_split(self, split):
        if split in ("train", "test"):
            return split
        return "test" if random.random() < self.config()["test_split"] else "train"

    def add_image(self, image, label, split="auto", source="img"):
        """Save a PIL image (or bytes) into a class. split: "train", "test" or "auto" (uses test_split)."""
        label = self.add_class(label)
        split = self._pick_split(split)
        if isinstance(image, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image))
        image = image.convert("RGB")
        name = f"{label}.{source}.{int(time.time() * 1000)}{random.randint(0, 999):03d}.jpg"
        path = os.path.join(self.split_dir(split), label, name)
        image.save(path, quality=95)
        return path, split

    def import_zip(self, data, split="auto"):
        """Import a zip of folders named after classes, e.g. dog/1.jpg, cat/2.jpg.
        If the zip has train/ and test/ folders at the top, they are kept as the split."""
        count = 0
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith(IMG_EXT):
                    continue
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p and not p.startswith("__MACOSX")]
                if len(parts) < 2:
                    continue
                label = parts[-2]
                this_split = split
                if len(parts) >= 3 and parts[-3].lower() in SPLIT_FOLDERS:
                    this_split = SPLIT_FOLDERS[parts[-3].lower()]
                try:
                    self.add_image(z.read(info), label, this_split, source="zip")
                    count += 1
                except Exception:
                    pass
        return count

    def move_image(self, path, split):
        label = os.path.basename(os.path.dirname(path))
        dst_dir = os.path.join(self.split_dir(split), label)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(path))
        shutil.move(path, dst)
        return dst

    def delete_image(self, path):
        if os.path.abspath(path).startswith(os.path.abspath(self.path)) and os.path.exists(path):
            os.remove(path)

    def rebalance(self, test_share=None):
        """Re-split all images so about test_share of each class is in the test set."""
        test_share = self.config()["test_split"] if test_share is None else test_share
        rng = random.Random(0)
        for c in self.classes():
            items = [p for p, _ in self.images("train", c) + self.images("test", c)]
            rng.shuffle(items)
            n_test = round(len(items) * test_share)
            for i, p in enumerate(items):
                want = "test" if i < n_test else "train"
                if os.path.basename(os.path.dirname(os.path.dirname(p))) != want:
                    self.move_image(p, want)

    # ------------------------------------------------------------ models
    def model_file(self, name):
        return os.path.join(self.models_dir, name)

    def has_model(self):
        return os.path.exists(self.model_file("model.keras"))

    def metrics(self):
        p = self.model_file("metrics.json")
        return json.load(open(p)) if os.path.exists(p) else {}

    def save_metrics(self, **values):
        m = self.metrics()
        m.update(values)
        os.makedirs(self.models_dir, exist_ok=True)
        with open(self.model_file("metrics.json"), "w") as f:
            json.dump(m, f, indent=2)
