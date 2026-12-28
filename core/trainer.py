"""
Training: data pipeline, model zoo, and the training loop with progress reporting.

Preprocessing matches the board exactly: the image is center-cropped to a square
(the board uses the central 240x240 of its 320x240 frame), resized to image_size,
and scaled to the model's input range.
"""
import os
import random
import time

import numpy as np

# The model zoo. Every entry is a classifier that fits the OpenMV Cam H7 Plus.
#   range      pixel range the network expects (the board's Normalization(scale=...) uses the same)
#   sizes      input sizes offered; pretrained = sizes with ImageNet weights (others train from scratch)
#   alphas     width multipliers (None = fixed width)
#   gray       True if the model can take 1-channel grayscale input
ARCH = {
    "mobilenetv2": dict(name="MobileNetV2", family="ImageNet transfer learning", range=(-1.0, 1.0),
                        sizes=(96, 128, 160, 192, 224), pretrained=(96, 128, 160, 192, 224),
                        alphas=(0.35, 0.5, 0.75, 1.0), default_alpha=0.35, default_size=96, gray=False,
                        note="Inverted residual blocks. The usual choice for real objects."),
    "mobilenetv1": dict(name="MobileNetV1", family="ImageNet transfer learning", range=(-1.0, 1.0),
                        sizes=(96, 128, 160, 192, 224), pretrained=(128, 160, 192, 224),
                        alphas=(0.25, 0.5, 0.75, 1.0), default_alpha=0.25, default_size=128, gray=False,
                        note="Plain depthwise-separable stack. Simple, fast, few operator types."),
    "mobilenetv3s": dict(name="MobileNetV3-Small (minimalistic)", family="ImageNet transfer learning",
                         range=(-1.0, 1.0), sizes=(96, 128, 160, 192, 224), pretrained=(96, 128, 160, 192, 224),
                         alphas=(0.75, 1.0), default_alpha=1.0, default_size=96, gray=False,
                         note="Newest MobileNet. 'Minimalistic' drops hard-swish and squeeze-excite, "
                              "which are slow or unsupported on microcontrollers."),
    "resnet8": dict(name="ResNet-8", family="from scratch", range=(0.0, 1.0),
                    sizes=(32, 48, 64, 96), pretrained=(), alphas=None, default_size=64, gray=True,
                    note="Tiny ResNet with skip connections (the MLPerf Tiny image-classification model)."),
    "small_cnn": dict(name="Small CNN", family="from scratch", range=(0.0, 1.0),
                      sizes=(32, 48, 64, 96, 128), pretrained=(), alphas=None, default_size=64, gray=True,
                      note="4 plain convolution layers. The simplest baseline."),
}
INPUT_RANGE = {k: v["range"] for k, v in ARCH.items()}
MOBILENET_SIZES = ARCH["mobilenetv2"]["sizes"]
MOBILENET_ALPHAS = ARCH["mobilenetv2"]["alphas"]


def _tf():
    import tensorflow as tf
    return tf


# How the network learns. "pretrained" networks offer all three; the others only "scratch".
MODES = {
    "scratch": dict(name="Train from scratch",
                    short="from scratch",
                    help="Random starting weights; every layer learns from your images only. "
                         "Needs more images. The only choice for ResNet-8 and Small CNN."),
    "transfer": dict(name="Transfer learning",
                     short="transfer learning",
                     help="Keeps the ImageNet base network frozen and trains only a new classifier on top. "
                          "Fast and safe with small datasets (tens of images per class)."),
    "finetune": dict(name="Fine-tuning",
                     short="fine-tuning",
                     help="Transfer learning first, then also retrains the last part of the base network with a "
                          "10x smaller learning rate. Usually the most accurate with a few hundred images per class."),
}
DEFAULT_MODE = "finetune"


def has_pretrained(impulse):
    """True if ImageNet weights exist for this network at this input size."""
    a = ARCH.get(impulse["model"], ARCH["mobilenetv2"])
    return impulse["image_size"] in a["pretrained"]


def allowed_modes(impulse):
    return list(MODES) if has_pretrained(impulse) else ["scratch"]


def effective_mode(impulse):
    """The mode that training will really use (falls back to scratch when there are no pretrained weights)."""
    mode = impulse.get("mode", DEFAULT_MODE)
    return mode if mode in allowed_modes(impulse) else "scratch"


def describe_model(impulse):
    a = ARCH.get(impulse["model"], ARCH["mobilenetv2"])
    size = impulse["image_size"]
    width = f" alpha {impulse['alpha']}" if a["alphas"] else ""
    mode = effective_mode(impulse)
    how = MODES[mode]["short"] + (" from ImageNet" if mode != "scratch" else "")
    color = impulse["color"] if a["gray"] else "RGB"
    return f"{a['name']}{width} ({how}), {size}x{size} {color}"


def check_impulse(impulse):
    """Return a list of warnings about the chosen settings."""
    a = ARCH.get(impulse["model"])
    w = []
    if a is None:
        return [f"Unknown model {impulse['model']}."]
    if not a["gray"] and impulse["color"] != "rgb":
        w.append(f"{a['name']} needs RGB input; color will be set to RGB.")
    wanted = impulse.get("mode", DEFAULT_MODE)
    if wanted != "scratch" and not has_pretrained(impulse):
        if a["pretrained"]:
            w.append(f"No ImageNet weights for {a['name']} at {impulse['image_size']}x{impulse['image_size']}: "
                     f"it will train from scratch. Use one of {a['pretrained']} for transfer learning or fine-tuning.")
        else:
            w.append(f"{a['name']} has no pretrained weights: it always trains from scratch.")
    return w


# ---------------------------------------------------------------- data
def load_image(path, size, color, value_range):
    tf = _tf()
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    s = tf.minimum(h, w)
    img = tf.image.crop_to_bounding_box(img, (h - s) // 2, (w - s) // 2, s, s)
    img = tf.image.resize(tf.cast(img, tf.float32), (size, size))
    if color == "grayscale":
        img = tf.image.rgb_to_grayscale(img)
    lo, hi = value_range
    return img / 255.0 * (hi - lo) + lo


def load_arrays(items, classes, size, color, value_range):
    """[(path, label)] -> (x, y) numpy arrays."""
    idx = {c: i for i, c in enumerate(classes)}
    x = np.stack([load_image(p, size, color, value_range).numpy() for p, _ in items]) if items else None
    y = np.array([idx[l] for _, l in items], np.int64)
    return x, y


def split_validation(items, share, seed=0):
    """Stratified split of the training images into train / validation."""
    rng = random.Random(seed)
    by_class = {}
    for p, l in items:
        by_class.setdefault(l, []).append((p, l))
    train, val = [], []
    for l, lst in by_class.items():
        lst = lst[:]
        rng.shuffle(lst)
        n_val = max(1, round(len(lst) * share)) if len(lst) >= 5 else 0
        val += lst[:n_val]
        train += lst[n_val:]
    return train, val


# ---------------------------------------------------------------- models
def build_model(impulse, n_classes):
    tf = _tf()
    from tensorflow import keras
    from tensorflow.keras import layers

    size = impulse["image_size"]
    if impulse["model"] == "small_cnn":
        ch = 1 if impulse["color"] == "grayscale" else 3
        inp = keras.Input((size, size, ch))
        x = inp
        # Conv -> BatchNorm -> ReLU: BatchNorm makes training much faster and is folded into the
        # convolution weights when converting to TFLite, so it costs nothing on the board.
        for f in (16, 32, 64):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)   # adapts fast enough for small datasets
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)   # adapts fast enough for small datasets
        x = layers.ReLU()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(n_classes, activation="softmax")(x)
        return keras.Model(inp, out, name="small_cnn"), None

    if impulse["model"] == "resnet8":
        ch = 1 if impulse["color"] == "grayscale" else 3
        inp = keras.Input((size, size, ch))

        def conv_bn(x, f, stride=1, relu=True):
            x = layers.Conv2D(f, 3, strides=stride, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            return layers.ReLU()(x) if relu else x

        x = conv_bn(inp, 16)
        for f, stride in ((16, 1), (32, 2), (64, 2)):            # 3 residual stacks, 1 block each
            y = conv_bn(x, f, stride)
            y = conv_bn(y, f, relu=False)
            if stride != 1 or x.shape[-1] != f:                  # shortcut must match the new shape
                x = layers.Conv2D(f, 1, strides=stride, use_bias=False)(x)
                x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(layers.Add()([x, y]))
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        out = layers.Dense(n_classes, activation="softmax")(x)
        return keras.Model(inp, out, name="resnet8"), None

    a = ARCH[impulse["model"]]
    weights = "imagenet" if effective_mode(impulse) != "scratch" and not impulse.get("_no_weights") else None
    shape = (size, size, 3)
    if impulse["model"] == "mobilenetv1":
        base = keras.applications.MobileNet(input_shape=shape, alpha=impulse["alpha"], include_top=False,
                                            weights=weights, pooling="avg")
    elif impulse["model"] == "mobilenetv3s":
        base = keras.applications.MobileNetV3Small(input_shape=shape, alpha=impulse["alpha"], minimalistic=True,
                                                   include_top=False, weights=weights, pooling="avg",
                                                   include_preprocessing=False)
    else:
        base = keras.applications.MobileNetV2(input_shape=shape, alpha=impulse["alpha"], include_top=False,
                                              weights=weights, pooling="avg")
    base.trainable = weights is None
    inp = keras.Input(shape)
    x = base(inp, training=False) if weights else base(inp)
    x = layers.Flatten()(x)                                    # V3 keeps a 1x1 spatial shape: make it flat
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name=impulse["model"]), base


# ---------------------------------------------------------------- training
def devices():
    """[(key, label)] of the devices TensorFlow can train on: always "cpu", plus every GPU it sees."""
    tf = _tf()
    out = [("cpu", "CPU")]
    for k, g in enumerate(tf.config.list_physical_devices("GPU")):
        name = ""
        try:
            name = tf.config.experimental.get_device_details(g).get("device_name", "")
        except Exception:
            pass
        out.append((f"gpu:{k}", f"GPU {k}" + (f" ({name})" if name else "")))
    return out


def _device_scope(tf, key):
    if key and key.startswith("gpu"):
        k = int(key.split(":")[1])
        if k < len(tf.config.list_physical_devices("GPU")):
            return tf.device(f"/GPU:{k}"), f"GPU {k}"
    return tf.device("/CPU:0"), "CPU"


class Stopped(Exception):
    """Training was stopped before any epoch finished, so there is nothing to keep."""


def train(project, progress=None, say=None, should_stop=None):
    """
    Train on the project's training images. progress(dict) is called after every epoch with
    {"phase", "epoch", "epochs", "loss", "accuracy", "val_loss", "val_accuracy"}.
    say(text) is called with one line of training log text (like the Keras console output).
    should_stop() is checked after every batch: when it returns True, training ends early and
    the best epoch so far is kept (Stopped is raised if no epoch has finished yet).
    Saves models/model.keras, models/train_log.txt and metrics. Returns the metrics dict.
    """
    lines = []

    def out(text=""):
        lines.append(text)
        if say:
            say(text)

    tf = _tf()
    from tensorflow import keras
    from tensorflow.keras import layers

    cfg = project.config()
    imp, tr = dict(cfg["impulse"]), cfg["training"]
    if not ARCH[imp["model"]]["gray"]:
        imp["color"] = "rgb"
    classes = [c for c in project.classes() if project.images("train", c)]
    if len(classes) < 2:
        raise ValueError("Need at least 2 classes with training images.")
    imp["mode"] = effective_mode(imp)
    mode = imp["mode"]
    unfreeze = float(tr.get("unfreeze", 0.3))
    rng_range = INPUT_RANGE[imp["model"]]
    size, color = imp["image_size"], imp["color"]

    items = project.images("train")
    items = [(p, l) for p, l in items if l in classes]
    tr_items, val_items = split_validation(items, tr["validation_split"])
    t_start = time.time()
    out(f"Project      : {project.name}")
    out(f"Model        : {describe_model(imp)}")
    out(f"Input range  : {rng_range[0]} .. {rng_range[1]}  (centre square, resized to {size}x{size})")
    out(f"Classes      : {len(classes)}")
    for c in classes:
        n_t = sum(1 for _, l in tr_items if l == c)
        n_v = sum(1 for _, l in val_items if l == c)
        out(f"  {c:<14} train {n_t:>4}   validation {n_v:>4}")
    out(f"Settings     : epochs {tr['epochs']}, batch {tr['batch_size']}, learning rate {tr['learning_rate']}, "
        f"augmentation {'on' if tr['augmentation'] else 'off'}")
    scope, dev_name = _device_scope(tf, tr.get("device", "cpu"))
    if tr.get("device", "cpu").startswith("gpu") and dev_name == "CPU":
        out("Device       : CPU (the GPU chosen before is not available now)")
    else:
        out(f"Device       : {dev_name}")
    out(f"Training mode: {MODES[mode]['name']}"
        + (f" (then unfreeze the last {unfreeze:.0%} of the base)" if mode == "finetune" else ""))
    out("")
    out("Loading images...")
    x_tr, y_tr = load_arrays(tr_items, classes, size, color, rng_range)
    x_val, y_val = load_arrays(val_items, classes, size, color, rng_range) if val_items else (None, None)

    tf.random.set_seed(0)
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.2),
    ])
    lo, hi = rng_range

    def make_ds(x, y, train_mode):
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if train_mode:
            ds = ds.shuffle(len(x), seed=0)
        ds = ds.batch(tr["batch_size"])
        if train_mode and tr["augmentation"]:
            ds = ds.map(lambda a, b: (tf.clip_by_value(aug(a, training=True), lo, hi), b))
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(x_tr, y_tr, True)
    val_ds = make_ds(x_val, y_val, False) if x_val is not None else None
    out(f"Loaded {len(tr_items)} training and {len(val_items)} validation images "
        f"in {time.time() - t_start:.1f} s.")
    scope.__enter__()
    try:
        return _train_rest(**locals())
    finally:
        scope.__exit__(None, None, None)


def _train_rest(project, progress, say, should_stop, lines, out, tf, keras, layers, cfg, imp, tr, classes,
                mode, unfreeze, rng_range, size, color, items, tr_items, val_items, t_start, x_tr, y_tr,
                x_val, y_val, aug, lo, hi, make_ds, train_ds, val_ds, **_):
    out("Building the model" + (" (downloads ImageNet weights the first time)..." if mode != "scratch" else "..."))
    try:
        model, base = build_model(imp, len(classes))
    except ValueError as e:
        if "used 2 times" not in str(e):
            raise
        keras.backend.clear_session()        # layer-name counters got out of step: start them again
        model, base = build_model(imp, len(classes))
    out(f"Parameters   : {model.count_params():,}")
    monitor = "val_accuracy" if val_ds is not None else "accuracy"

    best = {"value": -1.0, "weights": None, "epoch": 0, "phase": ""}
    history = []

    class Report(keras.callbacks.Callback):
        def __init__(self, phase, total):
            super().__init__()
            self.phase, self.total = phase, total

        def on_train_begin(self, logs=None):
            out("")
            out(f"--- Phase: {self.phase} ({self.total} epochs) ---")

        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.time()

        def on_train_batch_end(self, batch, logs=None):
            if should_stop and should_stop():
                self.model.stop_training = True

        def on_epoch_end(self, epoch, logs=None):
            logs = {k: float(v) for k, v in (logs or {}).items()}
            row = {"phase": self.phase, "epoch": epoch + 1, "epochs": self.total, **logs}
            history.append(row)
            mark = ""
            if logs.get(monitor, -1) > best["value"]:
                best.update(value=logs[monitor], weights=self.model.get_weights(), epoch=epoch + 1, phase=self.phase)
                mark = "  * best, saved"
            text = (f"Epoch {epoch + 1:>3}/{self.total}  {time.time() - self.t0:5.1f}s  "
                    f"loss {logs.get('loss', 0):.4f}  acc {logs.get('accuracy', 0):.4f}")
            if "val_loss" in logs:
                text += f"  val_loss {logs['val_loss']:.4f}  val_acc {logs['val_accuracy']:.4f}"
            if should_stop and should_stop():
                text += "  (stopped)"
                self.model.stop_training = True
            out(text + mark)
            if progress:
                progress(row)

    epochs = int(tr["epochs"])
    model.compile(optimizer=keras.optimizers.Adam(tr["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0, callbacks=[Report({"scratch": "from scratch", "transfer": "transfer learning",
                                         "finetune": "transfer learning"}[mode], epochs)])

    stopped = bool(should_stop and should_stop())
    if stopped and best["weights"] is None:
        raise Stopped("Training stopped before the first epoch finished: nothing was saved.")

    if not stopped and mode == "finetune" and base is not None and not base.trainable:
        ft_epochs = max(1, epochs // 2)
        base.trainable = True
        out("")
        out(f"Unfreezing the last {unfreeze:.0%} of {ARCH[imp['model']]['name']} (BatchNorm stays frozen), "
            f"learning rate / 10.")
        n = len(base.layers)
        for layer in base.layers[: int(n * (1 - unfreeze))]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(tr["learning_rate"] / 10),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, verbose=0,
                  callbacks=[Report("fine-tune", ft_epochs)])

    stopped = bool(should_stop and should_stop())
    model.set_weights(best["weights"])
    out("")
    if stopped:
        out("Stopped by user: the best epoch so far is kept.")
    out(f"Best epoch   : {best['phase']} epoch {best['epoch']}  ({monitor} {best['value']:.4f})")
    out(f"Total time   : {time.time() - t_start:.0f} s")
    os.makedirs(project.models_dir, exist_ok=True)
    model.save(project.model_file("model.keras"))
    with open(project.model_file("labels.txt"), "w") as f:
        f.write("\n".join(classes) + "\n")
    # Stale conversions belong to the previous model.
    for fn in os.listdir(project.models_dir):
        if fn.endswith(".tflite"):
            os.remove(project.model_file(fn))

    metrics = dict(
        classes=classes, impulse=imp, input_range=list(rng_range),
        params=int(model.count_params()), n_train=len(tr_items), n_val=len(val_items),
        best_epoch=f"{best['phase']} epoch {best['epoch']}",
        best_val_accuracy=round(best["value"], 4) if val_ds is not None else None,
        history=history, conversions={}, lab=None, stopped=stopped,
    )
    project.save_metrics(**metrics)
    out(f"Saved        : models/model.keras, models/labels.txt")
    with open(project.model_file("train_log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return metrics
