"""
Detection datasets in any common format -> YOLO format.

scan(folder)    finds the format and the classes:
                  - YOLO txt   images/<split> + labels/<split>, <split>/images + <split>/labels
                               (split names like train, val, valid, test, train2017, val2017),
                               or images and .txt files side by side in one folder (LabelImg)
                  - COCO JSON  instances_*.json / _annotations.coco.json with images, annotations, categories
                  - Pascal VOC one .xml per image (<annotation><object><bndbox>)
convert(...)    writes images/{train,val} + labels/{train,val} with the chosen classes only (renumbered 0..n-1).
                Images are hard-linked when possible (no extra disk space, instant), otherwise copied.
"""
import json
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]

SPLIT_RE = re.compile(r"^(train|val|valid|validation|test)(\d{4})?$", re.I)


def split_name(name):
    m = SPLIT_RE.match(name)
    if not m:
        return None
    s = m.group(1).lower()
    return {"valid": "val", "validation": "val"}.get(s, s)


def _imgs(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def _read_names(yaml_path):
    try:
        import yaml
        d = yaml.safe_load(open(yaml_path, encoding="utf-8")) or {}
        names = d.get("names", [])
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
        return [str(n) for n in names]
    except ImportError:
        text = open(yaml_path, encoding="utf-8").read()
        m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
        if m:
            return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
        found = re.findall(r"^\s+(\d+)\s*:\s*(.+)$", text, re.M)
        return [n.strip().strip("'\"") for _, n in sorted(found, key=lambda x: int(x[0]))]
    except Exception:
        return []


def _find_yaml_names(root):
    best = None
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.endswith((".yaml", ".yml")):
                names = _read_names(os.path.join(dirpath, f))
                if names and (best is None or len(os.path.join(dirpath, f)) < len(best[0])):
                    best = (os.path.join(dirpath, f), names)
        if dirpath.count(os.sep) - root.count(os.sep) >= 2:
            break
    return best[1] if best else []


# ---------------------------------------------------------------- YOLO txt
def _yolo_splits(root):
    """{split: [(image_path, label_path)]} for the YOLO layouts."""
    out = {}
    for dirpath, dirnames, _ in os.walk(root):
        base, parent = os.path.basename(dirpath), os.path.basename(os.path.dirname(dirpath))
        s = split_name(base)
        if s and parent.lower() == "images":                                  # images/train2017
            lab = os.path.join(os.path.dirname(os.path.dirname(dirpath)), "labels", base)
            if os.path.isdir(lab):
                out.setdefault(s, []).extend(
                    (os.path.join(dirpath, f), os.path.join(lab, os.path.splitext(f)[0] + ".txt")) for f in _imgs(dirpath))
        s = split_name(parent)
        if s and base.lower() == "images":                                    # train/images (Roboflow)
            lab = os.path.join(os.path.dirname(dirpath), "labels")
            if os.path.isdir(lab):
                out.setdefault(s, []).extend(
                    (os.path.join(dirpath, f), os.path.join(lab, os.path.splitext(f)[0] + ".txt")) for f in _imgs(dirpath))
    if out:
        return out
    # the user picked .../images or .../labels itself: look one level up
    if os.path.basename(root).lower() in ("images", "labels"):
        return _yolo_splits(os.path.dirname(root))
    # flat folder: a.jpg + a.txt side by side
    for dirpath, _, files in os.walk(root):
        txt = {os.path.splitext(f)[0] for f in files if f.endswith(".txt")}
        pairs = [(os.path.join(dirpath, f), os.path.join(dirpath, os.path.splitext(f)[0] + ".txt"))
                 for f in sorted(files) if f.lower().endswith(IMG_EXT) and os.path.splitext(f)[0] in txt]
        if len(pairs) >= 5:
            out.setdefault("all", []).extend(pairs)
    return out


def _scan_yolo(root, say):
    splits = _yolo_splits(root)
    if not splits:
        return None
    counts = {}
    n = 0
    for items in splits.values():
        for _, lab in items:
            n += 1
            if n % 20000 == 0:
                say(f"  read {n:,} label files...")
            if not os.path.exists(lab):
                continue
            for line in open(lab):
                p = line.split()
                if len(p) >= 5 and p[0].isdigit():
                    counts[int(p[0])] = counts.get(int(p[0]), 0) + 1
    names = _find_yaml_names(root if os.path.basename(root).lower() not in ("images", "labels")
                             else os.path.dirname(root))
    note = ""
    top = max(counts) + 1 if counts else 0
    if len(names) < top:
        first = next(iter(splits.values()))[0][0].lower() if splits else ""
        if top <= 80 and ("coco" in root.lower() or "2017" in first or top > 20):
            names, note = list(COCO80), "No data.yaml: using the 80 COCO class names (COCO-style folder)."
        else:
            names = names + [f"class{i}" for i in range(len(names), top)]
            note = "No class names found: they are called class0, class1... (add a data.yaml to name them)."
    return dict(format="YOLO txt", root=root, classes=names, counts=[counts.get(i, 0) for i in range(len(names))],
                images={s: len(v) for s, v in splits.items()}, note=note, _items=splits)


# ---------------------------------------------------------------- COCO JSON
def _scan_coco(root, say):
    jsons = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.endswith(".json") and os.path.getsize(os.path.join(dirpath, f)) > 200:
                path = os.path.join(dirpath, f)
                with open(path, encoding="utf-8") as fh:
                    head = fh.read(4000)
                if '"images"' in head or '"annotations"' in head or '"categories"' in head or '"info"' in head:
                    jsons.append(path)
    if not jsons:
        return None
    index = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                index.setdefault(f, os.path.join(dirpath, f))
    cats, items, counts = {}, {}, {}
    for jp in jsons:
        say(f"  reading {os.path.basename(jp)}...")
        d = json.load(open(jp, encoding="utf-8"))
        if "annotations" not in d or "images" not in d:
            continue
        for c in d.get("categories", []):
            cats.setdefault(c["id"], c["name"])
        name = os.path.basename(jp).lower()
        split = "val" if ("val" in name or "valid" in name) else "test" if "test" in name else \
            split_name(os.path.basename(os.path.dirname(jp))) or "train"
        imgs = {im["id"]: im for im in d["images"]}
        boxes = {}
        for a in d["annotations"]:
            if a.get("iscrowd", 0) or "bbox" not in a:
                continue
            boxes.setdefault(a["image_id"], []).append((a["category_id"], a["bbox"]))
        for iid, im in imgs.items():
            fn = os.path.basename(im["file_name"])
            path = index.get(fn)
            if path is None:
                continue
            items.setdefault(split, []).append((path, dict(w=im["width"], h=im["height"], boxes=boxes.get(iid, []))))
            for cid, _ in boxes.get(iid, []):
                counts[cid] = counts.get(cid, 0) + 1
    if not items:
        return None
    ids = sorted(cats)
    return dict(format="COCO JSON", root=root, classes=[cats[i] for i in ids], counts=[counts.get(i, 0) for i in ids],
                images={s: len(v) for s, v in items.items()}, note="", _items=items, _ids=ids)


# ---------------------------------------------------------------- Pascal VOC
def _scan_voc(root, say):
    xmls = []
    for dirpath, _, files in os.walk(root):
        xmls += [os.path.join(dirpath, f) for f in files if f.endswith(".xml")]
    if not xmls:
        return None
    index = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                index.setdefault(f, os.path.join(dirpath, f))
                index.setdefault(os.path.splitext(f)[0], os.path.join(dirpath, f))
    sets = {}
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) == "Main":
            for f in files:
                s = split_name(os.path.splitext(f)[0])
                if s:
                    sets.update({ln.strip(): s for ln in open(os.path.join(dirpath, f)) if ln.strip()})
    names, counts, items = [], {}, {}
    for i, xp in enumerate(xmls):
        if i and i % 5000 == 0:
            say(f"  read {i:,} xml files...")
        try:
            r = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        if r.tag != "annotation":
            continue
        fn = (r.findtext("filename") or "").strip()
        stem = os.path.splitext(os.path.basename(xp))[0]
        path = index.get(fn) or index.get(stem)
        size = r.find("size")
        if path is None or size is None:
            continue
        w, h = float(size.findtext("width") or 0), float(size.findtext("height") or 0)
        boxes = []
        for o in r.findall("object"):
            n = (o.findtext("name") or "").strip()
            b = o.find("bndbox")
            if not n or b is None:
                continue
            if n not in names:
                names.append(n)
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append((n, [x1, y1, x2 - x1, y2 - y1]))
            counts[n] = counts.get(n, 0) + 1
        split = sets.get(stem) or split_name(os.path.basename(os.path.dirname(xp))) or "all"
        items.setdefault(split, []).append((path, dict(w=w, h=h, boxes=boxes)))
    if not items:
        return None
    return dict(format="Pascal VOC XML", root=root, classes=names, counts=[counts[n] for n in names],
                images={s: len(v) for s, v in items.items()}, note="", _items=items, _ids=names)


def scan(root, say=print):
    """Detect the format of a dataset folder. Returns a dict, or raises ValueError."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise ValueError(f"Folder not found: {root}")
    for fn in (_scan_yolo, _scan_coco, _scan_voc):
        res = fn(root, say)
        if res:
            res["total"] = sum(res["images"].values())
            return res
    raise ValueError("No labelled dataset found here. Supported: YOLO txt, COCO JSON, Pascal VOC XML. "
                     "Plain images without labels must be labelled first (e.g. with Roboflow or CVAT).")


def public(info):
    """scan() result without the big internal lists (safe to show or store)."""
    return {k: v for k, v in info.items() if not k.startswith("_")}


# ---------------------------------------------------------------- convert
def _place(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)                     # hard link: no extra space, instant (same drive)
    except OSError:
        shutil.copy2(src, dst)


def convert(info, keep, out_dir, val_share=0.15, background=0.0, say=print, seed=0):
    """
    Write a YOLO dataset with only the classes in `keep` (names, in the order given = new ids).
    background: share of images without any kept object to keep as negatives (0 = drop them).
    Returns {"train": n, "val": n, "boxes": [...]}.
    """
    fmt, items = info["format"], info["_items"]
    names = info["classes"]
    keep_idx = {names.index(k): j for j, k in enumerate(keep)}           # old index -> new id
    rng = random.Random(seed)

    pool = []                                                            # (split or None, img, [lines])
    for split, lst in items.items():
        s = split if split in ("train", "val") else None                 # test / all -> re-split
        for img, src in lst:
            lines = []
            if fmt == "YOLO txt":
                if os.path.exists(src):
                    for line in open(src):
                        p = line.split()
                        if len(p) >= 5 and p[0].isdigit() and int(p[0]) in keep_idx:
                            lines.append(" ".join([str(keep_idx[int(p[0])])] + p[1:5]))
            else:
                w, h = src["w"], src["h"]
                if not w or not h:
                    continue
                for cid, (x, y, bw, bh) in src["boxes"]:
                    k = info["_ids"].index(cid) if fmt == "COCO JSON" else names.index(cid)
                    if k in keep_idx and bw > 0 and bh > 0:
                        cx, cy = min(1, max(0, (x + bw / 2) / w)), min(1, max(0, (y + bh / 2) / h))
                        lines.append(f"{keep_idx[k]} {cx:.6f} {cy:.6f} {min(1, bw / w):.6f} {min(1, bh / h):.6f}")
            if lines or (background and rng.random() < background):
                pool.append((s, img, lines))
    if not pool:
        raise ValueError(f"No image contains {', '.join(keep)}.")
    if not any(s == "val" for s, _, _ in pool):                          # no validation split: make one
        idx = list(range(len(pool)))
        rng.shuffle(idx)
        n_val = max(1, int(len(pool) * val_share))
        val = set(idx[:n_val])
        pool = [("val" if i in val else "train", img, l) for i, (_, img, l) in enumerate(pool)]
        say(f"No validation split: {n_val:,} images ({val_share:.0%}) moved to val.")
    pool = [(s or "train", img, l) for s, img, l in pool]

    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
    boxes = [0] * len(keep)
    done = {"train": 0, "val": 0}
    used = set()
    for i, (split, img, lines) in enumerate(pool):
        base = os.path.basename(img)
        stem, ext = os.path.splitext(base)
        if (split, base) in used:                                        # same file name in two folders
            base = f"{stem}_{i}{ext}"
            stem = os.path.splitext(base)[0]
        used.add((split, base))
        _place(img, os.path.join(out_dir, "images", split, base))
        with open(os.path.join(out_dir, "labels", split, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        for line in lines:
            boxes[int(line.split()[0])] += 1
        done[split] += 1
        if (i + 1) % 10000 == 0:
            say(f"  written {i + 1:,} / {len(pool):,} images...")
    say(f"Converted: {done['train']:,} train + {done['val']:,} val images, classes {keep}.")
    return dict(train=done["train"], val=done["val"], boxes=boxes)
