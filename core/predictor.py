"""
Run a trained model on the PC: one picture, or a live camera, before anything goes to the board.

The model can be the Keras float model or any .tflite file made by the Quantization Lab, so you can
see how the int8 model behaves before exporting it. Preprocessing is the same as in training and
on the board: centre square, resize to the input size, scale to the input range.
"""
import os
import time

import numpy as np
from PIL import Image

from . import converter

_CACHE = {}


def sources(project):
    """[(key, label)] of the models that can be tested."""
    out = [("keras", "Keras float model (as trained)")]
    for v in ("float32", "int8", "int8_tf_default", "int8_per_tensor"):
        if os.path.exists(project.model_file(f"model_{v}.tflite")):
            out.append((v, f"TFLite {v}"))
    return out


def _load(project, key):
    path = project.model_file("model.keras" if key == "keras" else f"model_{key}.tflite")
    stamp = (path, os.path.getmtime(path))
    if _CACHE.get("stamp") != stamp:
        if key == "keras":
            from tensorflow import keras
            model = keras.models.load_model(path, compile=False)
        else:
            model = converter._interpreter(path)
        _CACHE.update(stamp=stamp, model=model, key=key)
    return _CACHE["model"]


def preprocess(img, size, color, value_range):
    """PIL image -> float32 array (1, size, size, ch), same steps as training."""
    import tensorflow as tf
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    x = tf.image.resize(np.asarray(img, np.float32)[None], (size, size)).numpy()
    if color == "grayscale":
        x = tf.image.rgb_to_grayscale(x).numpy()
    lo, hi = value_range
    return (x / 255.0 * (hi - lo) + lo).astype(np.float32)


def predict(project, key, img):
    """Returns (probabilities as a list, milliseconds)."""
    m = project.metrics()
    imp = m["impulse"]
    x = preprocess(img, imp["image_size"], imp["color"], tuple(m["input_range"]))
    model = _load(project, key)
    t = time.perf_counter()
    if key == "keras":
        y = model(x, training=False).numpy()[0]
    else:
        i, o = model.get_input_details()[0], model.get_output_details()[0]
        a = x
        if i["dtype"] == np.int8:
            sc, z = i["quantization"]
            a = np.clip(np.round(x / sc + z), -128, 127).astype(np.int8)
        model.set_tensor(i["index"], a)
        model.invoke()
        y = model.get_tensor(o["index"])[0]
        if o["dtype"] == np.int8:
            sc, z = o["quantization"]
            y = (y.astype(np.float32) - z) * sc
    return [float(v) for v in y], (time.perf_counter() - t) * 1000


# ---------------------------------------------------------------- PC webcam (OpenCV)
_WEBCAM = {"cap": None, "index": None}


def webcam_available():
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


def webcam_frame(index=0):
    """Latest frame from the PC webcam as a PIL image, or None."""
    import cv2
    if _WEBCAM["cap"] is None or _WEBCAM["index"] != index:
        webcam_close()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        _WEBCAM.update(cap=cap, index=index)
    ok, frame = _WEBCAM["cap"].read()
    if not ok:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def webcam_close():
    if _WEBCAM["cap"] is not None:
        _WEBCAM["cap"].release()
    _WEBCAM.update(cap=None, index=None)
