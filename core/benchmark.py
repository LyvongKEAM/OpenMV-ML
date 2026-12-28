"""
Real board benchmark: run the converted model ON the OpenMV Cam and measure it.

How it works:
  1. The PC copies the model and a set of test images (already cut to the model input size) into a
     "bench" folder on the board's USB drive.
  2. The PC sends a benchmark script to the board over USB (openmv library) and reads what it prints.
  3. The board loads the model, classifies every test image, then runs the live camera loop.
  4. The PC runs the same .tflite file on the same image files, so any difference comes from the board.

Measured: model load time, RAM used by the model, inference time per image (min / median / max),
camera loop FPS, accuracy on the board, and agreement with the PC on the same inputs.
"""
import os
import shutil
import statistics
import time

import numpy as np
from PIL import Image

from . import converter, trainer

BENCH_DIR = "bench"
MAX_IMAGES = 40
CAMERA_FRAMES = 50

SCRIPT = '''
import gc, time, image, ml, csi
from ml.preprocessing import Normalization
FILES = {files}
print("BENCH,start")
gc.collect()
free0 = gc.mem_free()
t0 = time.ticks_ms()
ok = True
try:
    model = ml.Model("{bench}/model.tflite")
except Exception as e:
    print("BENCH,error,load,%s" % e)
    ok = False
if ok:
    load_ms = time.ticks_diff(time.ticks_ms(), t0)
    gc.collect()
    print("BENCH,load,%d,%d,%d" % (load_ms, free0, gc.mem_free()))
    norm = Normalization(scale=({lo}, {hi}))
    for i, name in enumerate(FILES):
        try:
            img = image.Image("{bench}/" + name, copy_to_fb=False)
        except TypeError:
            img = image.Image("{bench}/" + name)
        t1 = time.ticks_us()
        s = model.predict([norm(img)])[0].flatten().tolist()
        dt = time.ticks_diff(time.ticks_us(), t1)
        b = max(range(len(s)), key=lambda k: s[k])
        print("TEST,%d,%d,%.4f,%d" % (i, b, s[b], dt))
        del img
        gc.collect()
    cam = csi.CSI()
    cam.reset()
    cam.pixformat(csi.{pixformat})
    cam.framesize(csi.QVGA)
    cam.snapshot(time=1000)
    cnorm = Normalization(scale=({lo}, {hi}), roi=(40, 0, 240, 240))
    clock = time.clock()
    for k in range({frames}):
        clock.tick()
        img = cam.snapshot()
        t1 = time.ticks_us()
        s = model.predict([cnorm(img)])[0].flatten().tolist()
        dt = time.ticks_diff(time.ticks_us(), t1)
        print("CAM,%d,%d,%.2f" % (k, dt, clock.fps()))
print("BENCH,done")
'''


def prepare(project, drive, variant, say=print):
    """Copy model + test images to <drive>/bench. Returns (files, labels, pc_predictions)."""
    m = project.metrics()
    imp, classes = m["impulse"], m["classes"]
    size, color = imp["image_size"], imp["color"]
    src = project.model_file(f"model_{variant}.tflite")
    if not os.path.exists(src):
        raise ValueError(f"Run the Quantization Lab with '{variant}' first.")
    if not drive or not os.path.isdir(drive):
        raise ValueError(f"Board drive not found: {drive!r}. Plug the board in and pick its drive.")

    folder = os.path.join(drive, BENCH_DIR)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)
    try:
        shutil.copyfile(src, os.path.join(folder, "model.tflite"))
    except OSError as e:
        raise ValueError(f"Could not copy the model to the board drive ({e}). The board's drive may be full: "
                         "delete old .tflite files from it, or insert an SD card.") from e
    say(f"Copied {os.path.basename(src)} ({os.path.getsize(src) / 1024:,.0f} KB) to {folder}")

    # An even spread of test images over the classes.
    items = [(p, l) for p, l in project.images("test") if l in classes]
    by_class = {}
    for p, l in items:
        by_class.setdefault(l, []).append((p, l))
    picked, k = [], 0
    while len(picked) < min(MAX_IMAGES, len(items)):
        for c in classes:
            if k < len(by_class.get(c, [])) and len(picked) < MAX_IMAGES:
                picked.append(by_class[c][k])
        k += 1

    files, labels, local = [], [], []
    tmp = project.model_file("bench_inputs")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    for i, (p, l) in enumerate(picked):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.BILINEAR)
        if color == "grayscale":
            img = img.convert("L")
        name = f"t{i:03d}.jpg"
        img.save(os.path.join(tmp, name), quality=92)
        shutil.copyfile(os.path.join(tmp, name), os.path.join(folder, name))
        files.append(name)
        labels.append(classes.index(l))
        local.append(os.path.join(tmp, name))
    say(f"Copied {len(files)} test images ({size}x{size}) to {folder}")

    # The PC runs the same .tflite on the same files: the reference for the board.
    x = np.stack([trainer.load_image(f, size, color, tuple(m["input_range"])).numpy() for f in local]) if local else None
    pc = converter.predict_tflite(src, x).argmax(1).tolist() if x is not None else []
    return files, labels, pc


def script(project, files):
    m = project.metrics()
    lo, hi = m["input_range"]
    gray = m["impulse"]["color"] == "grayscale"
    return SCRIPT.format(files=repr(files), bench=BENCH_DIR, lo=float(lo), hi=float(hi),
                         pixformat="GRAYSCALE" if gray else "RGB565", frames=CAMERA_FRAMES)


def run(project, cam, drive, variant, say=print, timeout=240):
    """Full benchmark. cam is a core.camera.CameraSession. Saves metrics['benchmark'] and returns it."""
    m = project.metrics()
    classes = m["classes"]
    say(f"Variant      : {variant}")
    files, labels, pc = prepare(project, drive, variant, say)
    if cam.simulated:
        raise ValueError("The benchmark needs the real board: connect it (not the simulated camera).")

    say("Sending the benchmark script to the board...")
    try:
        cam.cam.streaming(False)
    except Exception:
        pass
    cam.mode = "bench"
    cam.cam.exec(script(project, files))

    tests, frames, load, error, raw = {}, [], None, None, []
    buf = ""
    t_end = time.time() + timeout
    done = False
    while time.time() < t_end and not done:
        out = cam.cam.read_stdout()
        if not out:
            time.sleep(0.05)
            continue
        buf += out.decode(errors="replace") if isinstance(out, bytes) else out
        *lines, buf = buf.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            if p[0] == "TEST" and len(p) == 5:
                i = int(p[1])
                tests[i] = dict(pred=int(p[2]), conf=float(p[3]), ms=int(p[4]) / 1000)
                if len(tests) % 10 == 0 or len(tests) == len(files):
                    say(f"  board classified {len(tests)}/{len(files)} images...")
            elif p[0] == "CAM" and len(p) == 4:
                frames.append(dict(ms=int(p[2]) / 1000, fps=float(p[3])))
                if len(frames) % 25 == 0:
                    say(f"  camera loop: {len(frames)}/{CAMERA_FRAMES} frames, {float(p[3]):.1f} FPS")
            elif p[0] == "BENCH" and len(p) >= 2:
                if p[1] == "load":
                    load = dict(ms=int(p[2]), ram_kb=(int(p[3]) - int(p[4])) / 1024)
                    say(f"Model loaded on the board in {load['ms']} ms, using {load['ram_kb']:,.0f} KB of RAM")
                elif p[1] == "error":
                    error = ",".join(p[3:])
                    say(f"BOARD ERROR  : {error}")
                elif p[1] == "done":
                    done = True
            else:
                raw.append(line)
                say(f"  board: {line}")
    try:
        cam.cam.stop(timeout=2)
    except Exception:
        pass
    if error:
        raise RuntimeError(f"The board could not load the model: {error}. "
                           "If the file was just copied, unplug and replug the board, then try again.")
    if not done:
        raise RuntimeError("No answer from the board in time. Check the console messages above.")
    if not tests:
        raise RuntimeError("The board did not classify any image. Board output: " + " | ".join(raw[-5:]))

    ms = [t["ms"] for t in tests.values()]
    idx = sorted(tests)
    board_pred = [tests[i]["pred"] for i in idx]
    truth = [labels[i] for i in idx]
    pc_pred = [pc[i] for i in idx]
    res = dict(
        variant=variant, when=time.strftime("%Y-%m-%d %H:%M"), n_images=len(idx),
        load_ms=load["ms"] if load else None, ram_kb=round(load["ram_kb"], 1) if load else None,
        ms_min=round(min(ms), 2), ms_median=round(statistics.median(ms), 2), ms_max=round(max(ms), 2),
        ms_per_image=[round(v, 2) for v in ms],
        cam_ms=round(statistics.median([f["ms"] for f in frames]), 2) if frames else None,
        fps=round(frames[-1]["fps"], 2) if frames else 0.0,
        board_accuracy=round(float(np.mean(np.array(board_pred) == np.array(truth))), 4),
        pc_accuracy=round(float(np.mean(np.array(pc_pred) == np.array(truth))), 4),
        agreement=round(float(np.mean(np.array(board_pred) == np.array(pc_pred))), 4),
        size_kb=round(os.path.getsize(project.model_file(f"model_{variant}.tflite")) / 1024, 1),
        disagreements=[dict(file=files[i], true=classes[labels[i]], board=classes[tests[i]["pred"]],
                            pc=classes[pc[i]]) for i in idx if tests[i]["pred"] != pc[i]][:20],
    )
    say("")
    say(f"Inference    : median {res['ms_median']} ms  (min {res['ms_min']}, max {res['ms_max']})")
    say(f"Camera loop  : {res['fps']} FPS  (snapshot + inference)")
    say(f"Accuracy     : board {res['board_accuracy']:.1%}   PC {res['pc_accuracy']:.1%}   "
        f"same answer {res['agreement']:.1%}  on {res['n_images']} images")
    project.save_metrics(benchmark=res)
    return res
