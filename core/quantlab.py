"""
Quantization Lab: convert the trained model in several ways and compare them side by side.

For every variant: file size, test accuracy, change vs float32, agreement with float32
(same predicted class), output drift (how much the class probabilities move), and a board check.

Per-layer view: for every convolution / Dense layer, the weights are quantized to int8 in two ways
(one scale per output channel, or one scale for the whole layer) and the signal-to-quantization-noise
ratio (SQNR, in dB) is measured. BatchNorm is folded into the convolution first, as the converter does.
Higher is better; below about 20 dB a layer loses a lot of information.
"""
import os
import time

import numpy as np

from . import converter, trainer


# ---------------------------------------------------------------- per-layer weight error
def _flat_layers(model):
    out = []
    for layer in model.layers:
        if hasattr(layer, "layers") and layer.layers:
            out += _flat_layers(layer)
        else:
            out.append(layer)
    return out


def _sqnr(w, wq):
    noise = np.sum((w - wq) ** 2)
    return float(10 * np.log10(np.sum(w ** 2) / noise)) if noise > 0 else 99.0


def _quant(w, axis):
    """Symmetric int8 quantization. axis=None: one scale; otherwise one scale per index of that axis."""
    if axis is None:
        s = np.max(np.abs(w)) / 127 or 1.0
    else:
        other = tuple(i for i in range(w.ndim) if i != axis)
        s = np.max(np.abs(w), axis=other, keepdims=True) / 127
        s[s == 0] = 1.0
    return np.clip(np.round(w / s), -127, 127) * s


def layer_errors(model):
    """[{layer, kind, per_channel_db, per_tensor_db, spread}] for each Conv / Depthwise / Dense layer."""
    from tensorflow.keras import layers as L
    flat = _flat_layers(model)
    rows = []
    for i, layer in enumerate(flat):
        if isinstance(layer, L.DepthwiseConv2D):
            kind, w, axis = "depthwise", layer.get_weights()[0].astype(np.float64), 2
        elif isinstance(layer, L.Conv2D):
            kind, w, axis = "conv", layer.get_weights()[0].astype(np.float64), 3
        elif isinstance(layer, L.Dense):
            kind, w, axis = "dense", layer.get_weights()[0].astype(np.float64), 1
        else:
            continue
        nxt = flat[i + 1] if i + 1 < len(flat) else None
        if kind != "dense" and isinstance(nxt, L.BatchNormalization):
            p = dict(zip([v.name.split("/")[-1].split(":")[0] for v in nxt.weights], nxt.get_weights()))
            gamma = p.get("gamma", np.ones_like(p["moving_variance"]))
            scale = gamma / np.sqrt(p["moving_variance"] + nxt.epsilon)
            shape = [1] * w.ndim
            shape[axis] = -1
            w = w * scale.reshape(shape)
        ch_max = np.max(np.abs(w), axis=tuple(k for k in range(w.ndim) if k != axis))
        spread = float(ch_max.max() / max(np.median(ch_max), 1e-12))
        rows.append(dict(layer=layer.name, kind=kind,
                         per_channel_db=round(_sqnr(w, _quant(w, axis)), 1),
                         per_tensor_db=round(_sqnr(w, _quant(w, None)), 1),
                         spread=round(spread, 1)))
    return rows


# ---------------------------------------------------------------- the lab run
def run(project, variants, say=None):
    """Convert and test each variant. Saves everything in metrics['lab'] and returns it."""
    from tensorflow import keras
    lines = []

    def out(text=""):
        lines.append(text)
        if say:
            say(text)

    t0 = time.time()
    metrics = project.metrics()
    classes = metrics["classes"]
    out(f"Model        : {trainer.describe_model(metrics['impulse'])}")
    out(f"Variants     : {', '.join(variants)}")
    model = keras.models.load_model(project.model_file("model.keras"), compile=False)

    out("Loading test images...")
    x, y = converter._test_data(project, metrics)
    n = 0 if x is None else len(x)
    out(f"Test images  : {n} (never used in training)")
    ref = model.predict(x, verbose=0) if n else None
    if n:
        out(f"Keras float model accuracy: {(ref.argmax(1) == y).mean():.4f}")

    out("")
    out("Per-layer weight error (int8, BatchNorm folded):")
    errs = layer_errors(model)
    bad = [e for e in errs if e["per_tensor_db"] < 20]
    out(f"  {len(errs)} layers checked; per-channel mean {np.mean([e['per_channel_db'] for e in errs]):.1f} dB, "
        f"per-tensor mean {np.mean([e['per_tensor_db'] for e in errs]):.1f} dB")
    out(f"  {len(bad)} layers fall under 20 dB with per-tensor quantization"
        + (f" (worst: {min(bad, key=lambda e: e['per_tensor_db'])['layer']})" if bad else ""))

    results = {}
    for v in variants:
        out("")
        out(f"--- {v}: {converter.VARIANTS[v]}")
        t = time.time()
        path = converter.convert(project, v)
        size_kb = os.path.getsize(path) / 1024
        out(f"Converted in {time.time() - t:.1f} s  ->  {os.path.basename(path)}  ({size_kb:,.0f} KB)")
        ops, issues = converter.board_check(path)
        out(f"Operators    : {', '.join(ops)}")
        for msg in issues:
            out(f"BOARD CHECK  : FAIL - {msg}")
        if not issues:
            out("BOARD CHECK  : OK")
        r = dict(variant=v, size_kb=round(size_kb, 1), ops=ops, issues=issues)
        if n:
            t = time.time()
            probs = converter.predict_tflite(path, x)
            pred = probs.argmax(1)
            cm = converter.confusion(y, pred, len(classes))
            prec, rec, f1 = converter.per_class(cm)
            r.update(
                accuracy=round(float((pred == y).mean()), 4), n_test=n,
                agreement=round(float((pred == ref.argmax(1)).mean()), 4),
                drift=round(float(np.abs(probs - ref).mean()), 4),
                confusion=cm.tolist(), precision=prec.round(4).tolist(), recall=rec.round(4).tolist(),
                f1=f1.round(4).tolist(),
                mistakes=[dict(index=int(k), true=int(y[k]), pred=int(pred[k]), conf=round(float(probs[k].max()), 3))
                          for k in np.nonzero(pred != y)[0][:40]])
            out(f"Accuracy {r['accuracy']:.4f}   agreement with float {r['agreement']:.4f}   "
                f"output drift {r['drift']:.4f}   ({time.time() - t:.1f} s)")
        results[v] = r

    out("")
    out(f"Done in {time.time() - t0:.0f} s.")
    lab = dict(results=results, layers=errs, log=lines, classes=classes)
    project.save_metrics(lab=lab, conversions=results)
    with open(project.model_file("quantization_lab_log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lab


def recommend(results):
    """Best int8 variant that passes the board check: highest accuracy, then closest to float32.
    On a tie the board-safe int8 wins: a small test set often cannot separate the variants."""
    ok = [r for r in results.values() if not r["issues"] and r["variant"] != "float32" and "accuracy" in r]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["accuracy"], r["agreement"], r["variant"] == "int8", -r["drift"]))["variant"]
