"""CurveLanes: VGG16 + SCNN + decoder

Converted from notebooks/curvelanes2.ipynb.
"""


# %% Cell 1
import os, sys, json, time, math, random, copy, pickle, hashlib, shutil, subprocess, warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
cv2.setNumThreads(0)      # avoid CPU over-subscription inside DataLoader workers

print("PyTorch:", torch.__version__, "| OpenCV:", cv2.__version__, "| NumPy:", np.__version__)
print("CUDA available:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"GPU memory: {free_b / 2**30:.1f} GiB free of {total_b / 2**30:.1f} GiB")
    torch.backends.cudnn.benchmark = True
else:
    print("WARNING: no GPU found. Colab: Runtime > Change runtime type > T4 GPU. Kaggle: Settings > Accelerator > GPU.")


# %% Cell 2
DEBUG = False     # True = tiny subsets + 2 epochs, only to test that the pipeline runs. DEBUG metrics are PRELIMINARY.

CONFIG = {
    "model": "scnn_vgg16",                    # "scnn_only" or "scnn_vgg16"
    # ---- data / preprocessing (identical in both notebooks) ----
    "image_width": 800, "image_height": 448, "line_width": 5,
    "train_subset": 30000, "val_subset": 2000, "holdout_subset": 2000,   # None = use everything available
    "num_workers": min(4, os.cpu_count() or 1), "seed": 42,
    # ---- training ----
    "batch_size": 8, "epochs": 15, "warmup_epochs": 1,
    "learning_rate": 3e-4, "weight_decay": 1e-4, "grad_clip": 5.0,
    "early_stopping_patience": 6, "use_amp": True, "max_train_minutes": 480,
    "use_ema": True, "ema_decay": 0.999,
    "select_metric": "f1",                   # checkpoint selection on validation: "f1" (strict pixel F1) or "tol_f1"
    # ---- loss ----
    "bce_weight": 1.0, "dice_weight": 1.0, "pos_weight": "auto",
    # ---- augmentation (applied to image and lane points together) ----
    "augment": True, "hflip_prob": 0.5, "affine_prob": 0.7, "rotate_deg": 4.0, "scale_range": 0.06,
    "translate_frac": 0.04, "photometric_prob": 0.8, "brightness": 25.0, "contrast": 0.25, "gamma_prob": 0.3,
    # ---- evaluation ----
    "threshold": 0.5, "tolerance_px": 3, "tta_flip": True,
    # ---- SCNN message passing ----
    "scnn_channels": 128, "scnn_kernel": 9,
    # ---- VGG16 backbone ----
    "vgg_use_bn": True,                      # torchvision vgg16_bn (ImageNet weights); False -> plain vgg16
    "freeze_backbone_epochs": 1,             # backbone frozen for the first N epochs (only the new layers learn), then unfrozen
    "backbone_lr_mult": 0.1,                 # fine-tuning: backbone LR = learning_rate x this
}
if DEBUG:
    CONFIG.update(train_subset=240, val_subset=80, holdout_subset=80, epochs=2, warmup_epochs=1,
                  early_stopping_patience=2, max_train_minutes=15)
MODEL_NAME = CONFIG["model"] + ("_debug" if DEBUG else "")
RESUME = True     # continue from last.pt if it exists and the CONFIG is unchanged (useful after a disconnect)
print("MODEL_NAME:", MODEL_NAME, "| DEBUG:", DEBUG)


# %% Cell 3
DATA_SOURCE = "auto"      # "auto" | "kaggle" | "kagglehub" | "drive" | "local"
DATA_ROOT = None          # set it manually to override, e.g. "/content/drive/MyDrive/CurveLanes"
KAGGLE_INPUT_PATH = "/kaggle/input/datasets/bnyadmohammed/curvelanes"   # when the dataset is attached to a Kaggle notebook
KAGGLE_SLUG = "bnyadmohammed/curvelanes"                                # used by "kagglehub" (Colab download)
DRIVE_DATA_DIR = "/content/drive/MyDrive/CurveLanes"                    # used by "drive"
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SCNN_Lane_Detection_Project"

ON_KAGGLE = Path("/kaggle/input").exists()
ON_COLAB = "google.colab" in sys.modules
if DATA_SOURCE == "auto":
    DATA_SOURCE = "kaggle" if ON_KAGGLE else ("drive" if ON_COLAB else "local")

DRIVE_OK = False
if ON_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_OK = os.path.isdir("/content/drive/MyDrive")
    except Exception as e:
        print("Google Drive could not be mounted:", e)

if ON_KAGGLE:
    PROJECT_DIR = Path("/kaggle/working/SCNN_Lane_Detection_Project")
elif DRIVE_OK:
    PROJECT_DIR = Path(DRIVE_PROJECT_DIR)
else:
    PROJECT_DIR = Path("SCNN_Lane_Detection_Project").resolve()
OUTPUT_ROOT = PROJECT_DIR / "outputs"
MODEL_DIR = OUTPUT_ROOT / MODEL_NAME
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/tmp/scnn_cache"); CACHE_DIR.mkdir(parents=True, exist_ok=True)

if DATA_ROOT is None:
    if DATA_SOURCE == "kaggle":
        DATA_ROOT = KAGGLE_INPUT_PATH
    elif DATA_SOURCE == "kagglehub":
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "kagglehub"], check=False)
        import kagglehub
        try:
            DATA_ROOT = kagglehub.dataset_download(KAGGLE_SLUG)
        except Exception as e:
            print("Kaggle asked for credentials:", repr(e)[:200])
            from google.colab import files
            files.upload()                                       # choose your kaggle.json
            os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
            shutil.move("kaggle.json", os.path.expanduser("~/.kaggle/kaggle.json"))
            os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
            DATA_ROOT = kagglehub.dataset_download(KAGGLE_SLUG)
    elif DATA_SOURCE == "drive":
        DATA_ROOT = DRIVE_DATA_DIR
    else:
        DATA_ROOT = "./CurveLanes"
DATA_ROOT = Path(DATA_ROOT)
if not DATA_ROOT.exists():
    if ON_KAGGLE:
        print("Folders under /kaggle/input:", [str(p) for p in Path("/kaggle/input").glob("*")][:20])
    raise FileNotFoundError(f"DATA_ROOT does not exist: {DATA_ROOT}. Set DATA_ROOT (or DATA_SOURCE) in this cell.")

print("DATA_SOURCE:", DATA_SOURCE, "| DATA_ROOT:", DATA_ROOT)
print("Outputs (checkpoints, history, results):", MODEL_DIR)
print("Free disk (GB):", round(shutil.disk_usage(str(CACHE_DIR)).free / 1e9, 1))


# %% Cell 4
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLIT_NAMES = {"train": "train", "training": "train", "valid": "valid", "val": "valid",
               "validation": "valid", "test": "test", "testing": "test"}
COORDS_NORMALIZED = False   # set True if the annotation coordinates are fractions in [0, 1] instead of pixels


# ---------------------------------------------------------------- annotation parsers (modular)
class AnnotationFormatError(Exception):
    """Raised when an annotation file does not follow a known format (never silently ignored)."""


def _as_lane(points, source):
    lane = []
    for p in points:
        if isinstance(p, dict) and "x" in p and "y" in p:
            x, y = float(p["x"]), float(p["y"])
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = float(p[0]), float(p[1])
        else:
            raise AnnotationFormatError(f"{source}: cannot read lane point {p!r}")
        lane.append((x, y))
    return np.asarray(lane, np.float32).reshape(-1, 2)


def parse_curvelanes_json(obj, source=""):
    """CurveLanes: {"Lines": [[{"x": "..", "y": ".."}, ...], ...]} in original pixel coordinates."""
    lanes = [_as_lane(line, source) for line in obj["Lines"]]
    return [l for l in lanes if len(l) >= 2]


def parse_tusimple_json(obj, source=""):
    """TuSimple: {"lanes": [[x per row, -2 = missing], ...], "h_samples": [y per row]}."""
    lanes = []
    for xs in obj["lanes"]:
        pts = [(x, y) for x, y in zip(xs, obj["h_samples"]) if x >= 0]
        if len(pts) >= 2:
            lanes.append(np.asarray(pts, np.float32))
    return lanes


def parse_culane_txt(text, source=""):
    """CULane: one lane per line, 'x1 y1 x2 y2 ...'."""
    lanes = []
    for line in text.strip().splitlines():
        v = [float(t) for t in line.split()]
        if len(v) % 2:
            raise AnnotationFormatError(f"{source}: odd number of values in a lane line")
        if len(v) >= 4:
            lanes.append(np.asarray(v, np.float32).reshape(-1, 2))
    return lanes


def parse_annotation(path):
    """Returns (format_name, lanes) where lanes is a list of float32 arrays of shape (N, 2).
    To support another format, add a parser above and a branch here."""
    path = Path(path)
    name = path.name.lower()
    try:
        if name.endswith(".json"):
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "Lines" in obj:
                return "curvelanes_json", parse_curvelanes_json(obj, str(path))
            if isinstance(obj, dict) and "lanes" in obj and "h_samples" in obj:
                return "tusimple_json", parse_tusimple_json(obj, str(path))
            keys = list(obj)[:8] if isinstance(obj, dict) else type(obj).__name__
            raise AnnotationFormatError(f"{path}: unknown JSON schema (keys: {keys})")
        if name.endswith(".lines.txt"):
            return "culane_txt", parse_culane_txt(path.read_text(), str(path))
    except AnnotationFormatError:
        raise
    except (ValueError, KeyError, TypeError) as e:        # JSONDecodeError is a ValueError
        raise AnnotationFormatError(f"{path}: {e!r}") from e
    raise AnnotationFormatError(f"{path}: unsupported annotation file type")


# ---------------------------------------------------------------- scanning and matching
def split_of(rel_parts):
    for p in rel_parts[:-1]:
        if p.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[p.lower()]
    return "unknown"


def scan_dataset(root):
    images, annots, lists, other = [], [], [], Counter()
    for dirpath, _, files in os.walk(root):
        for f in files:
            low, p = f.lower(), Path(dirpath) / f
            if low.endswith(IMG_EXTS):
                images.append(p)
            elif low.endswith(".json") or low.endswith(".lines.txt"):
                annots.append(p)
            elif low.endswith(".txt"):
                lists.append(p)                           # split lists such as train.txt
            else:
                other[Path(f).suffix.lower() or "<none>"] += 1
    return images, annots, lists, other


def print_tree(root, max_depth=3, max_children=6):
    def rec(d, depth):
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except PermissionError:
            return
        dirs = [e for e in entries if e.is_dir()]
        ext = Counter(Path(e.name).suffix.lower() for e in entries if e.is_file())
        print("  " * depth + f"{Path(d).name}/   files: {dict(ext) if ext else 0}")
        if depth >= max_depth:
            if dirs:
                print("  " * (depth + 1) + f"... {len(dirs)} sub-folders not expanded")
            return
        for e in dirs[:max_children]:
            rec(e.path, depth + 1)
        if len(dirs) > max_children:
            print("  " * (depth + 1) + f"... {len(dirs) - max_children} more folders")
    rec(str(root), 0)


def label_stem(name):
    low = name.lower()
    for s in (".lines.json", ".lines.txt", ".json"):
        if low.endswith(s):
            return name[: -len(s)]
    return Path(name).stem


def find_pairs(root, images, annots):
    """Match every annotation to its image (labels/ -> images/ mirror first, then same split + file stem)."""
    root = Path(root)
    img_set = {str(p): p for p in images}
    by_stem = {}
    for p in images:
        by_stem.setdefault((split_of(p.relative_to(root).parts), p.stem), []).append(p)
    pairs, unmatched = [], []
    for lp in annots:
        rel = lp.relative_to(root).parts
        split, stem = split_of(rel), label_stem(lp.name)
        parts = ["images" if q.lower() in ("labels", "label", "annotations", "annos") else q for q in rel[:-1]]
        found = None
        for ext in IMG_EXTS:
            cand = str(root.joinpath(*parts, stem + ext))
            if cand in img_set:
                found = img_set[cand]
                break
        if found is None:
            c = by_stem.get((split, stem), [])
            if len(c) == 1:
                found = c[0]
        if found is None:
            unmatched.append(lp)
        else:
            pairs.append({"split": split, "image": found, "label": lp})
    pairs.sort(key=lambda p: str(p["image"]))
    used = {str(p["image"]) for p in pairs}
    unlabeled = [p for p in images if str(p) not in used and split_of(p.relative_to(root).parts) in ("train", "valid")]
    return pairs, unmatched, unlabeled


def verify_pairs(pairs, n_per_split=300, seed=0, full=False):
    """Open images and parse annotations to detect corrupted files / format problems."""
    rng = random.Random(seed)
    rep = {"checked": 0, "bad_image": [], "bad_annotation": [], "empty_annotation": 0,
           "formats": Counter(), "out_of_bounds": 0, "looks_normalized": 0}
    chosen = []
    for s in ("train", "valid"):
        ps = [p for p in pairs if p["split"] == s]
        chosen += ps if full else rng.sample(ps, min(n_per_split, len(ps)))
    for p in tqdm(chosen, desc="verifying files"):
        try:
            with Image.open(p["image"]) as im:
                im.verify()
            with Image.open(p["image"]) as im:
                w, h = im.size
        except Exception as e:
            rep["bad_image"].append((str(p["image"]), repr(e)))
            continue
        try:
            fmt, lanes = parse_annotation(p["label"])
        except Exception as e:
            rep["bad_annotation"].append((str(p["label"]), repr(e)))
            continue
        rep["formats"][fmt] += 1
        rep["checked"] += 1
        if not lanes:
            rep["empty_annotation"] += 1
            continue
        allp = np.concatenate(lanes)
        if allp.max() <= 1.5:
            rep["looks_normalized"] += 1
        if (allp[:, 0].min() < -0.05 * w or allp[:, 0].max() > 1.05 * w
                or allp[:, 1].min() < -0.05 * h or allp[:, 1].max() > 1.05 * h):
            rep["out_of_bounds"] += 1
    return rep


# %% Cell 5
t0 = time.time()
images, annots, list_files, other_ext = scan_dataset(DATA_ROOT)
print_tree(DATA_ROOT)
print(f"\nimages: {len(images)} | annotation files: {len(annots)} | split-list files: {len(list_files)} "
      f"| other files: {dict(other_ext)} | scan {time.time() - t0:.0f}s")
if list_files:
    print("split lists found:", [str(p.relative_to(DATA_ROOT)) for p in list_files][:6])

pairs, unmatched_ann, unlabeled_imgs = find_pairs(DATA_ROOT, images, annots)
print("matched image/annotation pairs per split:", dict(Counter(p["split"] for p in pairs)))
print("annotations without an image:", len(unmatched_ann),
      "| train/valid images without an annotation:", len(unlabeled_imgs))
if not pairs:
    raise RuntimeError("No image/annotation pairs found. Check DATA_ROOT and the folder layout printed above, "
                       "then adapt parse_annotation() / find_pairs() in the previous cell.")

report = verify_pairs(pairs, n_per_split=300, full=False)     # full=True checks every file (slow)
print("\nverification (sampled):", {k: (len(v) if isinstance(v, list) else dict(v) if isinstance(v, Counter) else v)
                                    for k, v in report.items()})
if report["bad_annotation"]:
    print("First annotation problems:", report["bad_annotation"][:3])
    raise RuntimeError("Some annotations could not be parsed with the known formats. Do NOT continue with empty masks: "
                       "add a parser for your format to parse_annotation() in the previous cell.")
if report["bad_image"]:
    print("WARNING - unreadable images (they will be excluded when caching):", report["bad_image"][:3])
if report["looks_normalized"] > 0.5 * max(1, report["checked"]):
    print("WARNING: coordinates look normalised to [0, 1]. Set COORDS_NORMALIZED = True in the previous cell and re-run.")
if report["out_of_bounds"]:
    print(f"NOTE: {report['out_of_bounds']} sampled annotations have points outside the image (clipped when drawing).")
print("annotation format(s):", dict(report["formats"]))

# ---- show samples with their annotations
sample_pool = [p for p in pairs if p["split"] in ("train", "valid")] or pairs
print("\nRaw annotation snippet:", sample_pool[0]["label"].name, "->", sample_pool[0]["label"].read_text()[:240].replace("\n", " "), "...")
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, p in zip(axes.ravel(), random.Random(1).sample(sample_pool, min(4, len(sample_pool)))):
    with Image.open(p["image"]) as im:
        ow, oh = im.size
        im.draft("RGB", (960, 540))
        disp = np.asarray(im.convert("RGB")).copy()
    fmt, lanes = parse_annotation(p["label"])
    sc = (np.array([disp.shape[1], disp.shape[0]], np.float32) if COORDS_NORMALIZED
          else np.array([disp.shape[1] / ow, disp.shape[0] / oh], np.float32))
    for lane in lanes:
        cv2.polylines(disp, [np.round(lane * sc).astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 0), 4)
    ax.imshow(disp); ax.axis("off"); ax.set_title(f"{p['split']}: {p['image'].name} | {len(lanes)} lanes | {ow}x{oh}")
plt.tight_layout(); plt.show()


# %% Cell 6
def rel_path(p):
    return Path(p["image"]).relative_to(DATA_ROOT).as_posix()


def build_splits(pairs, cfg):
    """Deterministic train / validation (model selection + threshold) / hold-out (final report) split.
    Validation and hold-out are disjoint subsets of the OFFICIAL valid split. The test set is never used."""
    rng = random.Random(cfg["seed"])
    tr = sorted([p for p in pairs if p["split"] == "train"], key=rel_path)
    va = sorted([p for p in pairs if p["split"] == "valid"], key=rel_path)
    note = "official train / valid folders"
    if not tr or not va:
        warnings.warn("Official train/valid folders not both found: carving 10% of all labelled pairs as validation.")
        allp = sorted([p for p in pairs if p["split"] != "test"], key=rel_path)
        rng.shuffle(allp)
        cut = max(1, len(allp) // 10)
        va, tr = allp[:cut], sorted(allp[cut:], key=rel_path)
        note = "random 90/10 split of all labelled pairs (no official valid folder)"
    rng.shuffle(tr); rng.shuffle(va)
    n_tr, n_va, n_ho = cfg["train_subset"], cfg["val_subset"], cfg["holdout_subset"]
    train = tr[:n_tr] if n_tr else tr
    if n_va is None and n_ho is None:
        n_va = len(va) // 2
    n_va = n_va if n_va is not None else max(1, len(va) - n_ho)
    val = va[:n_va]
    hold = va[n_va:n_va + n_ho] if n_ho else va[n_va:]
    if not train or not val or not hold:
        raise RuntimeError(f"Empty split (train={len(train)}, val={len(val)}, holdout={len(hold)}). Reduce val_subset/holdout_subset.")
    key = "|".join(rel_path(p) for p in train) + "##" + "|".join(rel_path(p) for p in val) + "##" + "|".join(rel_path(p) for p in hold)
    return {"train": train, "val": val, "holdout": hold, "note": note, "hash": hashlib.sha1(key.encode()).hexdigest()[:12]}


splits = build_splits(pairs, CONFIG)
print(f"train: {len(splits['train'])} | validation: {len(splits['val'])} | hold-out: {len(splits['holdout'])} "
      f"| split hash: {splits['hash']} | {splits['note']}")
json.dump({"hash": splits["hash"], "note": splits["note"], "seed": CONFIG["seed"],
           "sizes": {k: len(splits[k]) for k in ("train", "val", "holdout")},
           "holdout_files": [rel_path(p) for p in splits["holdout"]][:50]},
          open(MODEL_DIR / "split.json", "w"), indent=1)


# ---------------------------------------------------------------- cache: resized JPEG bytes + lane points
def encode_sample(pair, cfg):
    """Read one image, resize it to the network resolution, JPEG-encode it (quality 95) and scale its lanes."""
    W, H = cfg["image_width"], cfg["image_height"]
    with Image.open(pair["image"]) as im:
        ow, oh = im.size
        im.draft("RGB", (W, H))                            # fast reduced-size JPEG decoding (no-op for PNG)
        rgb = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))
    fmt, lanes = parse_annotation(pair["label"])          # raises if the format is unknown - never silent
    sc = np.array([W, H], np.float32) if COORDS_NORMALIZED else np.array([W / ow, H / oh], np.float32)
    lanes = [(l * sc).astype(np.float32) for l in lanes]
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes(), lanes


def build_cache(pairs, name, cfg):
    W, H = cfg["image_width"], cfg["image_height"]
    key = hashlib.md5(json.dumps([W, H, COORDS_NORMALIZED, [rel_path(p) for p in pairs]]).encode()).hexdigest()[:12]
    blob_p, meta_p = CACHE_DIR / f"{name}_{key}.bin", CACHE_DIR / f"{name}_{key}.pkl"
    if blob_p.exists() and meta_p.exists():
        meta = pickle.load(open(meta_p, "rb"))
        print(f"[{name}] using existing cache ({len(meta['lanes'])} samples)")
        return {"blob": blob_p, **meta}

    def work(i):
        try:
            return i, encode_sample(pairs[i], cfg), None
        except Exception as e:
            return i, None, f"{pairs[i]['image']}: {e!r}"

    offsets, lengths, lanes_all, rels, errors, pos = [], [], [], [], [], 0
    with ThreadPoolExecutor(max_workers=max(4, cfg["num_workers"] * 2)) as ex, open(blob_p, "wb") as f:
        for i, res, err in tqdm(ex.map(work, range(len(pairs))), total=len(pairs), desc=f"caching {name}"):
            if err:
                errors.append(err)
                continue
            data, lanes = res
            f.write(data)
            offsets.append(pos); lengths.append(len(data)); pos += len(data)
            lanes_all.append(lanes); rels.append(rel_path(pairs[i]))
    if len(errors) > max(1, 0.01 * len(pairs)):
        raise RuntimeError(f"{len(errors)}/{len(pairs)} samples failed while caching. First errors: {errors[:3]}")
    if errors:
        print(f"WARNING: {len(errors)} unreadable samples were excluded from '{name}':", errors[:3])
    meta = {"offsets": np.array(offsets, np.int64), "lengths": np.array(lengths, np.int64), "lanes": lanes_all, "rel": rels}
    pickle.dump(meta, open(meta_p, "wb"))
    print(f"[{name}] cached {len(lanes_all)} samples, {pos / 1e9:.2f} GB")
    return {"blob": blob_p, **meta}


cache_train = build_cache(splits["train"], "train", CONFIG)
cache_val = build_cache(splits["val"], "val", CONFIG)
cache_hold = build_cache(splits["holdout"], "holdout", CONFIG)


# %% Cell 7
def rasterize_lanes(lanes, W, H, line_width):
    """Draw lane polylines (already in network-resolution pixels) into a binary mask."""
    mask = np.zeros((H, W), np.uint8)
    for l in lanes:
        if len(l) >= 2:
            pts = np.round(np.clip(l, -1e4, 1e4)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts], False, 1, line_width)
    return mask


def augment(img, lanes, cfg):
    """Geometric transforms are applied to the image AND to the lane points (so they stay exactly aligned);
    the mask is rasterised afterwards. Horizontal flip is safe here because lanes are a class-agnostic binary mask."""
    H, W = img.shape[:2]
    if random.random() < cfg["affine_prob"]:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), random.uniform(-cfg["rotate_deg"], cfg["rotate_deg"]),
                                    1 + random.uniform(-cfg["scale_range"], cfg["scale_range"]))
        M[0, 2] += random.uniform(-1, 1) * cfg["translate_frac"] * W
        M[1, 2] += random.uniform(-1, 1) * cfg["translate_frac"] * H
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        A, t = M[:, :2].T.astype(np.float32), M[:, 2].astype(np.float32)
        lanes = [l @ A + t for l in lanes]
    if random.random() < cfg["hflip_prob"]:
        img = img[:, ::-1]
        lanes = [np.stack([(W - 1) - l[:, 0], l[:, 1]], 1) for l in lanes]
    img = np.ascontiguousarray(img)
    if random.random() < cfg["photometric_prob"]:
        img = cv2.convertScaleAbs(img, alpha=1 + random.uniform(-cfg["contrast"], cfg["contrast"]),
                                  beta=random.uniform(-cfg["brightness"], cfg["brightness"]))
    if random.random() < cfg["gamma_prob"]:
        g = random.uniform(0.7, 1.5)
        lut = (255.0 * (np.arange(256) / 255.0) ** g).astype(np.uint8)
        img = cv2.LUT(img, lut)
    return img, lanes


class LaneDataset(Dataset):
    """Same dataset class and preprocessing for both architectures."""
    def __init__(self, cache, train, cfg):
        self.blob_path, self.offsets, self.lengths = cache["blob"], cache["offsets"], cache["lengths"]
        self.lanes, self.train, self.cfg = cache["lanes"], train, cfg
        self.W, self.H = cfg["image_width"], cfg["image_height"]
        self._blob = None

    def __len__(self):
        return len(self.lanes)

    def raw(self, i):
        """RGB uint8 image (H, W, 3) and the lane polylines at network resolution."""
        if self._blob is None:                               # opened lazily inside each worker process
            self._blob = np.memmap(self.blob_path, dtype=np.uint8, mode="r")
        o, n = int(self.offsets[i]), int(self.lengths[i])
        bgr = cv2.imdecode(np.asarray(self._blob[o:o + n]), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.lanes[i]

    def __getitem__(self, i):
        img, lanes = self.raw(i)
        if self.train and self.cfg["augment"]:
            img, lanes = augment(img, lanes, self.cfg)
        mask = rasterize_lanes(lanes, self.W, self.H, self.cfg["line_width"])
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1), torch.from_numpy(mask)[None]   # uint8 tensors


def worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed); cv2.setNumThreads(0)


def make_loader(ds, shuffle, cfg, batch_size=None):
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    nw = cfg["num_workers"]
    return DataLoader(ds, batch_size=batch_size or cfg["batch_size"], shuffle=shuffle, drop_last=shuffle,
                      num_workers=nw, pin_memory=device.type == "cuda", worker_init_fn=worker_init,
                      generator=g, persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)


train_ds = LaneDataset(cache_train, True, CONFIG)
val_ds = LaneDataset(cache_val, False, CONFIG)
hold_ds = LaneDataset(cache_hold, False, CONFIG)
train_loader = make_loader(train_ds, True, CONFIG)
val_loader = make_loader(val_ds, False, CONFIG, batch_size=16)
hold_loader = make_loader(hold_ds, False, CONFIG, batch_size=16)

# class imbalance: fraction of lane pixels (measured on training annotations) -> BCE positive weight
_idx = range(0, len(train_ds), max(1, len(train_ds) // 300))
LANE_FRACTION = float(np.mean([rasterize_lanes(train_ds.lanes[i], CONFIG["image_width"], CONFIG["image_height"],
                                               CONFIG["line_width"]).mean() for i in _idx]))
POS_WEIGHT = (float(np.clip(np.sqrt((1 - LANE_FRACTION) / LANE_FRACTION), 1.0, 10.0))
              if CONFIG["pos_weight"] == "auto" else float(CONFIG["pos_weight"]))
print(f"lane pixels: {100 * LANE_FRACTION:.2f}% of all pixels -> BCE pos_weight = {POS_WEIGHT:.2f}")

# preview: augmented image + mask must stay aligned
fig, axes = plt.subplots(2, 3, figsize=(16, 6))
for k in range(3):
    xb, yb = train_ds[k]
    im = xb.permute(1, 2, 0).numpy().copy()
    axes[0, k].imshow(im); axes[0, k].set_title("augmented training image"); axes[0, k].axis("off")
    ov = im.copy(); ov[yb[0].numpy() > 0] = (255, 0, 0)
    axes[1, k].imshow(ov); axes[1, k].set_title("same image + lane mask (must align)"); axes[1, k].axis("off")
plt.tight_layout(); plt.show()


# %% Cell 8
def cbr(cin, cout, k=3, s=1, d=1):
    """Conv + BatchNorm + ReLU."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SCNNMessagePassing(nn.Module):
    """Spatial CNN message passing. The feature map is cut into slices (rows or columns); every slice receives a
    ReLU(conv(previous slice)) message from its neighbour, one slice after the other, in four directions:
    top->bottom, bottom->top, left->right, right->left. This lets thin, long lane structures share information
    across the whole image even when parts of them are occluded or faded."""
    def __init__(self, channels=128, kernel=9):
        super().__init__()
        self.down = nn.Conv2d(channels, channels, (1, kernel), padding=(0, kernel // 2), bias=False)
        self.up = nn.Conv2d(channels, channels, (1, kernel), padding=(0, kernel // 2), bias=False)
        self.right = nn.Conv2d(channels, channels, (kernel, 1), padding=(kernel // 2, 0), bias=False)
        self.left = nn.Conv2d(channels, channels, (kernel, 1), padding=(kernel // 2, 0), bias=False)

    @staticmethod
    def _sweep(x, conv, dim, reverse):
        s = list(x.split(1, dim=dim))                        # list of slices -> autograd-safe (no in-place ops)
        order = range(len(s) - 2, -1, -1) if reverse else range(1, len(s))
        for i in order:
            prev = s[i + 1] if reverse else s[i - 1]
            s[i] = s[i] + F.relu(conv(prev))
        return torch.cat(s, dim=dim)

    def forward(self, x):                                    # x: (B, C, H, W)
        # Messages are accumulated slice after slice, so values can grow large: run this module in float32
        # (outside mixed precision) to avoid fp16 overflow.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            x = self._sweep(x, self.down, 2, reverse=False)  # top    -> bottom (slices along H, kernel along W)
            x = self._sweep(x, self.up, 2, reverse=True)     # bottom -> top
            x = self._sweep(x, self.right, 3, reverse=False) # left   -> right  (slices along W, kernel along H)
            x = self._sweep(x, self.left, 3, reverse=True)   # right  -> left
        return x


class LaneDecoder(nn.Module):
    """Recovers resolution with two skip connections (stride 4 and stride 2) so thin lines are located to ~1 px.
    Without such skips, a stride-8 map upsampled x8 can only place a lane within a few pixels (low strict F1)."""
    def __init__(self, c_in, c4, c2):
        super().__init__()
        self.r4, self.r2 = cbr(c4, 48, k=1), cbr(c2, 24, k=1)
        self.f4 = nn.Sequential(cbr(c_in + 48, 96), cbr(96, 64))
        self.f2 = nn.Sequential(cbr(64 + 24, 48), cbr(48, 32))
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x, s4, s2, out_size):
        x = F.interpolate(x, size=s4.shape[-2:], mode="bilinear", align_corners=False)      # stride 8 -> 4
        x = self.f4(torch.cat([x, self.r4(s4)], 1))
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)      # stride 4 -> 2
        x = self.f2(torch.cat([x, self.r2(s2)], 1))
        return F.interpolate(self.head(x), size=out_size, mode="bilinear", align_corners=False)   # logits, full res


class LaneNet(nn.Module):
    """encoder -> channel adapter -> SCNN message passing -> decoder -> lane logits.
    The two notebooks differ ONLY in the encoder."""
    def __init__(self, encoder, c8, c4, c2, cfg):
        super().__init__()
        C = cfg["scnn_channels"]
        self.encoder = encoder
        self.neck = cbr(c8, C)                               # adapts encoder channels to the SCNN channels
        self.scnn = SCNNMessagePassing(C, cfg["scnn_kernel"])
        self.decoder = LaneDecoder(C, c4, c2)

    def forward(self, x):                                    # x: (B, 3, H, W) -> (B, 1, H, W) logits
        f8, s4, s2 = self.encoder(x)
        return self.decoder(self.scnn(self.neck(f8)), s4, s2, x.shape[-2:])


# %% Cell 9
FREEZABLE = True         # the VGG16 backbone can be frozen for the first epochs, then fine-tuned


class VGG16Encoder(nn.Module):
    """torchvision VGG16 pretrained on ImageNet; the original classification head is discarded.
    Features are taken at three depths: conv2_2 (stride 2, 128 ch), conv3_3 (stride 4, 256 ch), conv4_3 (stride 8, 512 ch)."""
    c8, c4, c2 = 512, 256, 128

    def __init__(self, use_bn=True, pretrained=True):
        super().__init__()
        try:
            if use_bn:
                vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
            else:
                vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception as e:
            raise RuntimeError("Could not load the ImageNet VGG16 weights (they are downloaded from the internet). "
                               "On Kaggle turn Internet ON (notebook Settings > Internet); on Colab check the connection. "
                               f"Original error: {e!r}") from e
        feats = vgg.features                                      # vgg.classifier / avgpool are not used
        pools = [i for i, m in enumerate(feats) if isinstance(m, nn.MaxPool2d)]   # 5 max-pools
        self.stage2 = feats[:pools[1]]                            # conv1_x + pool1 + conv2_x            -> stride 2
        self.stage4 = feats[pools[1]:pools[2]]                    # pool2 + conv3_x                      -> stride 4
        self.stage8 = feats[pools[2]:pools[3]]                    # pool3 + conv4_x                      -> stride 8

    def forward(self, x):
        s2 = self.stage2(x)
        s4 = self.stage4(s2)
        return self.stage8(s4), s4, s2


def build_model(cfg, pretrained=True):
    enc = VGG16Encoder(cfg["vgg_use_bn"], pretrained)
    return LaneNet(enc, enc.c8, enc.c4, enc.c2, cfg)


def param_groups(model, cfg):
    """Pretrained backbone: smaller learning rate (fine-tuning). New layers (neck, SCNN, decoder): full learning rate."""
    bb = list(model.encoder.parameters())
    ids = {id(p) for p in bb}
    head = [p for p in model.parameters() if id(p) not in ids]
    return [{"params": bb, "lr": cfg["learning_rate"] * cfg["backbone_lr_mult"]},
            {"params": head, "lr": cfg["learning_rate"]}]


def set_backbone_trainable(model, flag):
    for p in model.encoder.parameters():
        p.requires_grad_(flag)


model_probe = build_model(CONFIG, pretrained=False)
n_bb = sum(p.numel() for p in model_probe.encoder.parameters())
n_all = sum(p.numel() for p in model_probe.parameters())
print(f"SCNN+VGG16 parameters: {n_all / 1e6:.2f} M (VGG16 backbone {n_bb / 1e6:.2f} M)")
del model_probe


# %% Cell 10
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
AMP_EVAL = bool(CONFIG["use_amp"]) and device.type == "cuda"


def normalize(x_uint8):
    return (x_uint8.to(device, non_blocking=True).float() / 255.0 - MEAN) / STD


def prep(x, y):
    return normalize(x), y.to(device, non_blocking=True).float()


# ---------------------------------------------------------------- loss
def make_loss(cfg, pos_weight):
    pw = torch.tensor(float(pos_weight), device=device)

    def loss_fn(logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        dice = 1 - (2 * inter + 1) / (p.sum() + target.sum() + 1)       # batch-level soft Dice (close to dataset F1)
        return cfg["bce_weight"] * bce + cfg["dice_weight"] * dice
    return loss_fn


# ---------------------------------------------------------------- metrics (identical for both notebooks)
def pixel_counts(pred, gt, tol):
    """pred, gt: float {0,1} tensors (B,1,H,W). Returns [TP, #pred, #gt, pred within tol of gt, gt within tol of pred]."""
    near = lambda z: F.max_pool2d(z, 2 * tol + 1, stride=1, padding=tol)
    return torch.stack([(pred * gt).sum(), pred.sum(), gt.sum(), (pred * near(gt)).sum(), (gt * near(pred)).sum()]).double()


def _div(a, b):
    return a / b if b > 0 else 0.0


def counts_to_metrics(c):
    """c is accumulated over the COMPLETE evaluation set (never an average of per-image scores)."""
    tp, npred, ngt, pred_ok, gt_ok = [float(v) for v in c]
    fp, fn = npred - tp, ngt - tp
    P, R = _div(tp, tp + fp), _div(tp, tp + fn)
    tP, tR = _div(pred_ok, npred), _div(gt_ok, ngt)
    return {"precision": P, "recall": R, "f1": _div(2 * P * R, P + R), "iou": _div(tp, tp + fp + fn),
            "tol_precision": tP, "tol_recall": tR, "tol_f1": _div(2 * tP * tR, tP + tR),
            "tp": tp, "fp": fp, "fn": fn}


class EMA:
    """Exponential moving average of the weights (and BN statistics): a cheap, reliable accuracy gain."""
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


@torch.no_grad()
def predict_probs(net, x, tta=False, return_logits=False):
    """Probability map (optionally averaged with the horizontally flipped prediction = TTA)."""
    with torch.autocast(device.type, enabled=AMP_EVAL):
        logits = net(x).float()
        p = torch.sigmoid(logits)
        if tta:
            p = 0.5 * (p + torch.sigmoid(net(x.flip(3)).float()).flip(3))
    return (p, logits) if return_logits else p


@torch.no_grad()
def evaluate(net, loader, cfg, loss_fn=None, thresholds=None, tta=None):
    """Accumulates TP/FP/FN over the whole loader for every threshold. Returns {threshold: metrics}.
    The reported loss is always computed on the plain (non-TTA) logits."""
    net.eval()
    ths = [float(t) for t in (thresholds or [cfg["threshold"]])]
    tta = cfg["tta_flip"] if tta is None else tta
    acc = {t: torch.zeros(5, dtype=torch.float64, device=device) for t in ths}
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = prep(x, y)
        p, logits = predict_probs(net, x, tta, return_logits=True)
        if loss_fn is not None:
            loss_sum += float(loss_fn(logits, y)) * x.size(0)
            n += x.size(0)
        for t in ths:
            acc[t] += pixel_counts((p > t).float(), y, cfg["tolerance_px"])
    out = {}
    for t in ths:
        m = counts_to_metrics(acc[t])
        m["loss"] = loss_sum / max(n, 1) if loss_fn is not None else None
        out[t] = m
    return out


# %% Cell 11
# Sanity checks before the long run: tensor shapes, one forward pass, one real training step.
loss_fn_probe = make_loss(CONFIG, POS_WEIGHT)
probe = build_model(CONFIG, pretrained=False).to(device)
H_, W_ = CONFIG["image_height"], CONFIG["image_width"]
with torch.no_grad():
    probe.eval()
    out = probe(torch.zeros(2, 3, H_, W_, device=device))
    f8, s4, s2 = probe.encoder(torch.zeros(1, 3, H_, W_, device=device))
print("encoder outputs  stride8:", tuple(f8.shape), "| stride4:", tuple(s4.shape), "| stride2:", tuple(s2.shape))
assert out.shape == (2, 1, H_, W_), out.shape
assert f8.shape[-2:] == (H_ // 8, W_ // 8), "stride-8 feature map has an unexpected size"

xb, yb = next(iter(train_loader))
print("batch:", tuple(xb.shape), xb.dtype, "| mask:", tuple(yb.shape), yb.dtype, "| lane ratio:", float(yb.float().mean()))
assert xb.shape[1:] == (3, H_, W_) and yb.shape[1:] == (1, H_, W_)
probe.train()
opt_probe = torch.optim.AdamW(probe.parameters(), lr=1e-4)
x, y = prep(xb, yb)
with torch.autocast(device.type, enabled=AMP_EVAL):
    logits = probe(x)
loss = loss_fn_probe(logits.float(), y)
loss.backward(); opt_probe.step()
assert torch.isfinite(loss), "loss is not finite"
print(f"one training step OK | loss {loss.item():.4f}")
del probe, opt_probe, x, y, logits, loss, out
if device.type == "cuda":
    torch.cuda.empty_cache()


# %% Cell 12
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_lambda_factory(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1 + math.cos(math.pi * prog)))        # cosine decay
    return f


RESUME_IGNORE = ("max_train_minutes", "early_stopping_patience", "num_workers")


def run_training(cfg, out_dir, train_loader, val_loader, pos_weight, resume=True):
    """Full training loop. Saves best.pt / last.pt / final.pt / history.json / model_config.json in out_dir."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    use_amp = bool(cfg["use_amp"]) and device.type == "cuda"
    model = build_model(cfg, pretrained=True).to(device)
    ema = EMA(model, cfg["ema_decay"]) if cfg["use_ema"] else None
    loss_fn = make_loss(cfg, pos_weight)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(cfg["epochs"] * steps_per_epoch, max(1, int(cfg["warmup_epochs"] * steps_per_epoch))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    state = {"epoch": 0, "step": 0, "best": -1.0, "best_epoch": -1, "bad": 0, "elapsed": 0.0, "history": [], "gpu_mem_mb": 0.0}

    ck_path = out_dir / "last.pt"
    if resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        if all(ck["config"].get(k) == v for k, v in cfg.items() if k not in RESUME_IGNORE):
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"]); state = ck["state"]
            if ema is not None:
                ema.module.load_state_dict(ck["ema"])
            print(f"Resuming from epoch {state['epoch']} (best {cfg['select_metric']} so far: {state['best']:.4f})")
        else:
            print("An existing checkpoint was made with a different CONFIG -> starting from scratch.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, base_elapsed = time.time(), state["elapsed"]
    stop_reason = "finished all epochs"
    try:
        for ep in range(state["epoch"], cfg["epochs"]):
            frozen = FREEZABLE and ep < cfg.get("freeze_backbone_epochs", 0)
            if FREEZABLE:
                set_backbone_trainable(model, not frozen)
            model.train()
            if frozen:
                model.encoder.eval()                              # keep BatchNorm statistics of the frozen backbone
            run_loss = torch.zeros((), device=device)
            tc = torch.zeros(5, dtype=torch.float64, device=device)
            for x, y in tqdm(train_loader, desc=f"epoch {ep + 1}/{cfg['epochs']}" + (" (backbone frozen)" if frozen else ""), leave=False):
                x, y = prep(x, y)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    logits = model(x)
                logits = logits.float()
                loss = loss_fn(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("The loss became NaN/inf. Lower 'learning_rate' or 'grad_clip'.")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(opt); scaler.update(); sched.step()
                if ema is not None:
                    ema.update(model, state["step"])
                state["step"] += 1
                run_loss += loss.detach()
                with torch.no_grad():
                    tc += pixel_counts((torch.sigmoid(logits) > cfg["threshold"]).float(), y, cfg["tolerance_px"])

            net = ema.module if ema is not None else model
            vm = evaluate(net, val_loader, cfg, loss_fn, [cfg["threshold"]], tta=False)[float(cfg["threshold"])]
            tm = counts_to_metrics(tc)
            state["elapsed"] = base_elapsed + (time.time() - t0) / 60
            rec = {"epoch": ep + 1, "train_loss": float(run_loss) / steps_per_epoch, "train_f1": tm["f1"],
                   "val_loss": vm["loss"], "val_precision": vm["precision"], "val_recall": vm["recall"],
                   "val_f1": vm["f1"], "val_iou": vm["iou"], "val_tol_f1": vm["tol_f1"],
                   "lr": opt.param_groups[-1]["lr"], "minutes": state["elapsed"]}
            state["history"].append(rec)
            score = vm[cfg["select_metric"]]
            if score > state["best"] + 1e-4:
                state.update(best=score, best_epoch=ep + 1, bad=0)
                torch.save({"model": net.state_dict(), "config": cfg, "epoch": ep + 1, "val_metrics": vm,
                            "threshold": cfg["threshold"]}, out_dir / "best.pt")
            else:
                state["bad"] += 1
            state["epoch"] = ep + 1
            if device.type == "cuda":
                state["gpu_mem_mb"] = max(state["gpu_mem_mb"], torch.cuda.max_memory_allocated() / 2**20)
            print(f"epoch {ep + 1:>2}/{cfg['epochs']} | train loss {rec['train_loss']:.4f} F1 {rec['train_f1']:.4f} | "
                  f"val loss {rec['val_loss']:.4f} P {rec['val_precision']:.4f} R {rec['val_recall']:.4f} "
                  f"F1 {rec['val_f1']:.4f} IoU {rec['val_iou']:.4f} (tol-F1 {rec['val_tol_f1']:.4f}) | "
                  f"{state['elapsed']:.1f} min" + ("  *best*" if state["best_epoch"] == ep + 1 else ""))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "ema": ema.module.state_dict() if ema is not None else None,
                        "state": state, "config": cfg}, ck_path)
            json.dump(state["history"], open(out_dir / "history.json", "w"), indent=1)
            if state["bad"] >= cfg["early_stopping_patience"]:
                stop_reason = f"early stopping (no improvement for {state['bad']} epochs)"
                break
            if state["elapsed"] > cfg["max_train_minutes"]:
                stop_reason = "time budget reached (max_train_minutes)"
                break
    except torch.cuda.OutOfMemoryError:
        print("CUDA out of memory: lower 'batch_size' (e.g. 4) or the image size in CONFIG, then run again.")
        raise
    torch.save({"model": (ema.module if ema is not None else model).state_dict(), "config": cfg,
                "epoch": state["epoch"]}, out_dir / "final.pt")
    json.dump({**cfg, "pos_weight_value": float(pos_weight)}, open(out_dir / "model_config.json", "w"), indent=1)
    print("Training stopped:", stop_reason)
    return {"history": state["history"], "best_epoch": state["best_epoch"], "best_score": state["best"],
            "train_time_min": state["elapsed"], "gpu_mem_mb": state["gpu_mem_mb"],
            "epochs_run": state["epoch"], "stopped_reason": stop_reason}


# %% Cell 13
# OPTIONAL controlled tuning (one factor at a time) on a SMALL budget. It uses only the VALIDATION set, never the hold-out.
RUN_SWEEP = False
SWEEP_EPOCHS, SWEEP_TRAIN_IMAGES, SWEEP_VAL_IMAGES = 3, 4000, 500
SWEEP_GRID = {"learning_rate": [1e-4, 3e-4, 1e-3],
              "dice_weight": [0.5, 1.0, 2.0],
              "bce_weight": [0.5, 1.0]}

if RUN_SWEEP:
    sweep_train = make_loader(torch.utils.data.Subset(train_ds, range(min(SWEEP_TRAIN_IMAGES, len(train_ds)))), True, CONFIG)
    sweep_val = make_loader(torch.utils.data.Subset(val_ds, range(min(SWEEP_VAL_IMAGES, len(val_ds)))), False, CONFIG, batch_size=16)
    rows = []
    for key, values in SWEEP_GRID.items():
        for v in values:
            cfg = {**CONFIG, key: v, "epochs": SWEEP_EPOCHS, "warmup_epochs": 1, "early_stopping_patience": 99, "max_train_minutes": 60}
            info = run_training(cfg, MODEL_DIR / "sweeps" / f"{key}_{v}", sweep_train, sweep_val, POS_WEIGHT, resume=False)
            rows.append((key, v, info["best_score"]))
    print("\nSweep result (validation " + CONFIG["select_metric"] + "; short runs, use as a guide only):")
    for key, v, sc in rows:
        print(f"  {key:>14} = {v:<8} -> {sc:.4f}")
    print("Copy the best value of each parameter into CONFIG, set RUN_SWEEP = False and run the full training below.")
else:
    print("RUN_SWEEP is False: skipping the optional hyper-parameter sweep.")


# %% Cell 14
train_info = run_training(CONFIG, MODEL_DIR, train_loader, val_loader, POS_WEIGHT, resume=RESUME)
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in train_info.items() if k != "history"})
if DEBUG:
    print("\n*** DEBUG run: every number from this run is PRELIMINARY and must not be reported as a result. ***")


# %% Cell 15
# Load the best checkpoint (selected on VALIDATION), pick the threshold on VALIDATION, report the HOLD-OUT set once.
ckpt = torch.load(MODEL_DIR / "best.pt", map_location=device, weights_only=False)
final_model = build_model(CONFIG, pretrained=False).to(device)
final_model.load_state_dict(ckpt["model"])
final_model.eval()
final_loss_fn = make_loss(CONFIG, POS_WEIGHT)
print(f"best checkpoint: epoch {ckpt['epoch']} (validation {CONFIG['select_metric']} = {ckpt['val_metrics'][CONFIG['select_metric']]:.4f})")

candidates = [round(float(t), 2) for t in np.arange(0.20, 0.801, 0.05)]
val_sweep = evaluate(final_model, val_loader, CONFIG, final_loss_fn, candidates)
print("\nValidation threshold sweep (pixel-level; TTA " + ("on" if CONFIG["tta_flip"] else "off") + ")")
for t, m in val_sweep.items():
    print(f"  thr {t:.2f} | P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} IoU {m['iou']:.4f} | tol-F1 {m['tol_f1']:.4f}")
best_thr = max(val_sweep, key=lambda t: val_sweep[t][CONFIG["select_metric"]])
print("selected threshold (validation only):", best_thr)

thr_default = float(CONFIG["threshold"])
hold_default = evaluate(final_model, hold_loader, CONFIG, final_loss_fn, [thr_default])[thr_default]
hold_tuned = evaluate(final_model, hold_loader, CONFIG, final_loss_fn, [best_thr])[best_thr]
hold_no_tta = evaluate(final_model, hold_loader, CONFIG, final_loss_fn, [best_thr], tta=False)[best_thr]


def show_metrics(title, m):
    print(f"{title:<34} P {m['precision']:.4f} | R {m['recall']:.4f} | F1 {m['f1']:.4f} | IoU {m['iou']:.4f} | "
          f"tolerant-F1 (+-{CONFIG['tolerance_px']}px) {m['tol_f1']:.4f}")


print("\n=== HOLD-OUT results (images never used for training, checkpoint choice or threshold) ===")
show_metrics(f"threshold {thr_default} (default)", hold_default)
show_metrics(f"threshold {best_thr} (val-tuned)", hold_tuned)
show_metrics(f"threshold {best_thr}, no TTA", hold_no_tta)
print("\nNOTE: these are PIXEL-level scores on binary lane masks. They are NOT the official CurveLanes lane-level F1.")
if DEBUG:
    print("*** DEBUG run -> PRELIMINARY numbers only ***")


def measure_inference_ms(net, ds, n=50, warmup=10):
    net.eval()
    xs = [normalize(ds[i][0][None]) for i in range(min(n + warmup, len(ds)))]
    warmup = min(warmup, len(xs) // 2)
    times = []
    with torch.no_grad():
        for i, x in enumerate(xs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast(device.type, enabled=AMP_EVAL):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t) * 1000)
    return float(np.mean(times))


n_params = int(sum(p.numel() for p in final_model.parameters()))
infer_ms = measure_inference_ms(final_model, hold_ds)
print(f"parameters: {n_params / 1e6:.2f} M | inference: {infer_ms:.1f} ms/image (batch 1, {'AMP ' if AMP_EVAL else ''}{device.type}) "
      f"| training time: {train_info['train_time_min']:.1f} min | peak training GPU memory: {train_info['gpu_mem_mb']:.0f} MiB")

results = {
    "model": CONFIG["model"], "preliminary_debug_run": bool(DEBUG), "metric_level": "pixel-level (NOT official lane-level F1)",
    "threshold_selected_on_validation": float(best_thr), "threshold_default": thr_default,
    "holdout_tuned": hold_tuned, "holdout_default": hold_default, "holdout_tuned_no_tta": hold_no_tta,
    "validation_sweep": {str(t): m for t, m in val_sweep.items()},
    "best_epoch": train_info["best_epoch"], "epochs_run": train_info["epochs_run"], "stopped_reason": train_info["stopped_reason"],
    "train_time_min": float(train_info["train_time_min"]), "gpu_mem_mb": float(train_info["gpu_mem_mb"]),
    "inference_ms": infer_ms, "parameters": n_params, "pos_weight": POS_WEIGHT,
    "split_hash": splits["hash"], "split_note": splits["note"],
    "sizes": {"train": len(train_ds), "val": len(val_ds), "holdout": len(hold_ds)},
    "config": CONFIG,
}
json.dump(results, open(MODEL_DIR / "results.json", "w"), indent=1)
print("saved:", MODEL_DIR / "results.json")


# %% Cell 16
def load_model_for_inference(ckpt_path, map_location=None):
    """Rebuild the architecture from the config stored in the checkpoint and load its weights."""
    ck = torch.load(ckpt_path, map_location=map_location or device, weights_only=False)
    net = build_model(ck["config"], pretrained=False).to(device)
    net.load_state_dict(ck["model"])
    return net.eval(), ck["config"]


def predict_array(net, rgb, threshold=0.5, tta=False):
    """rgb: uint8 image already at the network resolution (H, W, 3) -> (probability map, binary mask, overlay)."""
    x = normalize(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None])
    prob = predict_probs(net, x, tta)[0, 0].cpu().numpy()
    mask = (prob > threshold).astype(np.uint8)
    overlay = rgb.copy()
    overlay[mask > 0] = (0.35 * overlay[mask > 0] + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
    return prob, mask, overlay


def predict_image(image, net, cfg, threshold=None, tta=None):
    """image: a file path or an RGB uint8 array of any size. Returns (probability map, binary mask, overlay)
    at the network resolution cfg['image_width'] x cfg['image_height']."""
    W, H = cfg["image_width"], cfg["image_height"]
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            im.draft("RGB", (W, H))
            rgb = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))
    else:
        rgb = cv2.resize(np.asarray(image), (W, H), interpolation=cv2.INTER_AREA)
    threshold = results["threshold_selected_on_validation"] if threshold is None else threshold
    return predict_array(net, rgb, threshold, cfg["tta_flip"] if tta is None else tta)


# reload from disk exactly as a future user would, and test on one hold-out image
reloaded, reloaded_cfg = load_model_for_inference(MODEL_DIR / "best.pt")
example = splits["holdout"][0]["image"]
prob, mask, overlay = predict_image(example, reloaded, reloaded_cfg)
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for a, im, t in zip(ax, (overlay, prob, mask), ("overlay", "lane probability", "binary mask")):
    a.imshow(im, cmap=None if im.ndim == 3 else "gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(MODEL_DIR / "inference_example.png", dpi=110); plt.show()


# %% Cell 17
history = json.load(open(MODEL_DIR / "history.json"))
ep = [h["epoch"] for h in history]
fig, ax = plt.subplots(1, 3, figsize=(19, 4))
ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="training loss")
ax[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="validation loss")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(ep, [h["train_f1"] for h in history], marker="o", label="training F1 (augmented batches)")
ax[1].plot(ep, [h["val_f1"] for h in history], marker="o", label="validation F1 (pixel)")
ax[1].plot(ep, [h["val_tol_f1"] for h in history], marker="o", linestyle="--", label=f"validation tolerant F1 (+-{CONFIG['tolerance_px']}px)")
ax[1].set_title("F1"); ax[1].legend()
ax[2].plot(ep, [h["val_precision"] for h in history], marker="o", label="precision")
ax[2].plot(ep, [h["val_recall"] for h in history], marker="o", label="recall")
ax[2].plot(ep, [h["val_iou"] for h in history], marker="o", label="IoU")
ax[2].set_title("Validation precision / recall / IoU"); ax[2].legend()
for a in ax:
    a.set_xlabel("epoch"); a.grid(True)
plt.tight_layout(); plt.savefig(MODEL_DIR / "training_curves.png", dpi=120); plt.show()

print("Hold-out summary (val-tuned threshold %.2f):" % best_thr)
for k in ("precision", "recall", "f1", "iou", "tol_f1"):
    print(f"  {k:<10} {hold_tuned[k]:.4f}")

# ---- correct predictions and failure cases (per-image pixel F1 on the first hold-out images)
@torch.no_grad()
def per_image_f1(net, ds, thr, n=300):
    n = min(n, len(ds))
    loader = make_loader(torch.utils.data.Subset(ds, range(n)), False, CONFIG, batch_size=16)
    out = []
    for x, y in loader:
        x, y = prep(x, y)
        p = (predict_probs(net, x, CONFIG["tta_flip"]) > thr).float()
        tp, den = (p * y).sum((1, 2, 3)), p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        out += torch.where(den > 0, 2 * tp / den.clamp(min=1), torch.ones_like(den)).cpu().tolist()
    return out


scores = per_image_f1(final_model, hold_ds, best_thr)
order = np.argsort(scores)
picks = [("failure case", int(i)) for i in order[:3]] + [("correct prediction", int(i)) for i in order[-3:][::-1]]
fig, axes = plt.subplots(len(picks), 4, figsize=(20, 3.4 * len(picks)))
for r, (kind, i) in enumerate(picks):
    rgb, lanes = hold_ds.raw(i)
    gt = rasterize_lanes(lanes, CONFIG["image_width"], CONFIG["image_height"], CONFIG["line_width"])
    prob, mask, overlay = predict_array(final_model, rgb, best_thr, CONFIG["tta_flip"])
    for a, im, t in zip(axes[r], (rgb, gt, mask, overlay),
                        ("original image", "ground-truth mask", "predicted mask", f"overlay | {kind} | F1 {scores[i]:.3f}")):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(MODEL_DIR / "predictions.png", dpi=110); plt.show()
print("per-image F1 on", len(scores), "hold-out images: mean %.3f, median %.3f" % (np.mean(scores), np.median(scores)))
print("All outputs are in:", MODEL_DIR)
