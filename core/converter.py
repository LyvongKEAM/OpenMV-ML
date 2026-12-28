"""
Conversion to TensorFlow Lite and testing, with checks for the OpenMV board.

Lessons built in (found while testing on the OpenMV Cam H7 Plus, firmware 5.x):
  - Since TensorFlow 2.15 Dense layers are quantized per channel by default; TFLite Micro on the
    OpenMV refuses them ("Failed to allocate tensors"). -> Dense layers are made per-tensor.
  - Per-tensor quantization of MobileNetV2's depthwise convolutions destroys accuracy.
    -> convolutions stay per-channel.
"""
import os

import numpy as np

from . import trainer

VARIANTS = {
    "float32": "No quantization. The reference: 4 bytes per weight.",
    "int8": "Full int8, board-safe: per-channel convolutions, per-tensor Dense. Recommended.",
    "int8_tf_default": "Full int8 with TensorFlow's default settings (per-channel everywhere, Dense too).",
    "int8_per_tensor": "Full int8, one scale per layer (per-tensor everywhere).",
}

# Operators known to run in TFLite Micro on the OpenMV H7 Plus. Anything else is flagged.
BOARD_OPS = {
    "ADD", "AVERAGE_POOL_2D", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE",
    "FULLY_CONNECTED", "HARD_SWISH", "LOGISTIC", "MAX_POOL_2D", "MEAN", "MUL", "PAD", "QUANTIZE",
    "RELU", "RELU6", "RESHAPE", "SOFTMAX", "SUB", "TANH", "TRANSPOSE",
}


def _tf():
    import tensorflow as tf
    return tf


def _test_data(project, metrics, limit=None):
    imp, classes = metrics["impulse"], metrics["classes"]
    items = [(p, l) for p, l in project.images("test") if l in classes]
    if limit:
        items = items[:limit]
    return trainer.load_arrays(items, classes, imp["image_size"], imp["color"], tuple(metrics["input_range"]))


def _rep_data(project, metrics, n=200):
    imp, classes = metrics["impulse"], metrics["classes"]
    items = [(p, l) for p, l in project.images("train") if l in classes]
    rng = np.random.default_rng(0)
    pick = [items[i] for i in rng.choice(len(items), min(n, len(items)), replace=False)]
    x, _ = trainer.load_arrays(pick, classes, imp["image_size"], imp["color"], tuple(metrics["input_range"]))
    return x.astype("float32")


def convert(project, variant):
    """Convert models/model.keras to models/model_<variant>.tflite. Returns the file path."""
    tf = _tf()
    from tensorflow import keras
    metrics = project.metrics()
    model = keras.models.load_model(project.model_file("model.keras"), compile=False)
    inp = keras.Input(shape=model.input_shape[1:], batch_size=1)   # the board runs 1 image at a time
    export = keras.Model(inp, model(inp))
    conv = tf.lite.TFLiteConverter.from_keras_model(export)
    if variant != "float32":
        rep = _rep_data(project, metrics)

        def gen():
            for i in range(len(rep)):
                yield [rep[i:i + 1]]
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        if variant != "int8_tf_default":
            conv._experimental_disable_per_channel_quantization_for_dense_layers = True
        if variant == "int8_per_tensor":
            conv._experimental_disable_per_channel = True
    data = conv.convert()
    path = project.model_file(f"model_{variant}.tflite")
    with open(path, "wb") as f:
        f.write(data)
    return path


def _interpreter(path):
    tf = _tf()
    it = tf.lite.Interpreter(
        model_path=path,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


def board_check(path):
    """Problems that would stop the model from loading or running well on the OpenMV."""
    it = _interpreter(path)
    ops = sorted({o["op_name"] for o in it._get_ops_details()})
    issues = [f"Operator {o} may not be supported by TFLite Micro on the board." for o in ops if o not in BOARD_OPS]
    # Dense layers quantized per channel do not load on the OpenMV.
    for o in it._get_ops_details():
        if o["op_name"] == "FULLY_CONNECTED" and len(o["inputs"]) > 1:
            q = it.get_tensor_details()[o["inputs"][1]]["quantization_parameters"]
            if len(q["scales"]) > 1:
                issues.append("Dense layer is quantized per channel: it will fail to load "
                              "('Failed to allocate tensors').")
                break
    return ops, issues


def predict_tflite(path, x):
    it = _interpreter(path)
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for k in range(len(x)):
        a = x[k:k + 1].astype("float32")
        if i["dtype"] == np.int8:
            s, z = i["quantization"]
            a = np.clip(np.round(a / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], a)
        it.invoke()
        y = it.get_tensor(o["index"])[0]
        if o["dtype"] == np.int8:
            s, z = o["quantization"]
            y = (y.astype(np.float32) - z) * s
        out.append(y)
    return np.stack(out) if out else np.zeros((0, 0))


def confusion(y_true, y_pred, n):
    m = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def per_class(m):
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1


def convert_and_test(project, variant, progress=None):
    """Convert one variant, check it for the board, and test it on the test set. Saves and returns a report."""
    metrics = project.metrics()
    path = convert(project, variant)
    if progress:
        progress(f"Converted {variant}, checking it for the board...")
    ops, issues = board_check(path)
    x, y = _test_data(project, metrics)
    report = dict(variant=variant, size_kb=round(os.path.getsize(path) / 1024, 1), ops=ops, issues=issues)
    if x is not None and len(x):
        if progress:
            progress(f"Testing {variant} on {len(x)} test images...")
        probs = predict_tflite(path, x)
        pred = probs.argmax(1)
        m = confusion(y, pred, len(metrics["classes"]))
        prec, rec, f1 = per_class(m)
        report.update(accuracy=round(float((pred == y).mean()), 4), n_test=int(len(y)),
                      confusion=m.tolist(), precision=prec.round(4).tolist(), recall=rec.round(4).tolist(),
                      f1=f1.round(4).tolist(),
                      mistakes=[dict(index=int(k), true=int(y[k]), pred=int(pred[k]),
                                     conf=round(float(probs[k].max()), 3))
                                for k in np.nonzero(pred != y)[0][:40]])
    conv = metrics.get("conversions", {})
    conv[variant] = report
    project.save_metrics(conversions=conv)
    return report


def test_items(project):
    """Test images in the same order as the arrays used for testing (to show mistakes)."""
    classes = project.metrics().get("classes", [])
    return [(p, l) for p, l in project.images("test") if l in classes]
