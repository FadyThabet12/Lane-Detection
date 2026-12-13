"""CurveLanes: simple CNN + SCNN + decoder

Converted from notebooks/curvelanes_improved_v2_colab_nokey__1_.ipynb.
"""


# # CurveLanes lane segmentation: improved training pipeline (v2, Google Colab)
# **Run order:** Runtime > Change runtime type > **T4 GPU**, then run all cells top to bottom. Everything is stored on Colab's local disk (no Google Drive). Training resumes if the runtime is still alive, but if Colab recycles the runtime, local files are lost, so **run the last cell to download your results**.
# **v2 changes:** sky crop (auto-measured) so lanes get more pixels, a 1/4-resolution decoder with a skip connection (sharper, thinner lanes),
# wider channels, lower positive weight (less over-thick predictions), longer training, fixed overlay colours, new checkpoint names.
# Earlier changes vs. the original notebook: lazy DataLoader (no RAM cache, so far more data fits), 800x288 input,
# warmup + cosine LR, richer augmentation, batch-level Dice loss, EMA weights, flip TTA, resumable training,
# and a **held-out split that is never used for checkpoint or threshold selection** (final numbers are honest).


# ## 0. Colab setup: output folder and data (no Google Drive)


# %% Cell 1
import os, sys, shutil, subprocess, json
from pathlib import Path

# ---------- 1) Output folder on the local Colab disk (lost if the runtime is recycled: download results at the end) ----------
OUT_DIR = Path("/content/curvelanes_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 2) Where the data comes from (no Kaggle account, API key or Google Drive needed) ----------
DATA_SOURCE = "kaggle_subset"   # "kaggle_subset": download ONLY some train/valid/test files | "kagglehub": the FULL dataset |
                                # "url": direct link to a .zip/.tar(.gz) | "local": data already in LOCAL_DATA
KAGGLE_SLUG = "bnyadmohammed/curvelanes"       # check this matches the dataset page URL on Kaggle
DL_TRAIN = 30000            # train images to fetch (keep >= N_TRAIN used below)
DL_VAL   = 4000             # valid images to fetch (keep >= N_VAL + N_HOLDOUT used below)
DL_TEST  = 500              # test images to fetch (the notebook trains/evaluates on train + valid; test is optional)
DATA_URL = ""               # for DATA_SOURCE = "url"; public Google Drive share links also work
LOCAL_DATA  = "/content/curvelanes"
CLEAN_KAGGLEHUB_CACHE = True   # delete a leftover (partial) full download from an earlier attempt

def free_gb(path="/content"):
    return shutil.disk_usage(path).free / 1e9

def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="")
    if p.wait() != 0: raise RuntimeError("Command failed: " + " ".join(cmd))

# ---------- Selective downloader: reads a remote .zip with HTTP Range requests and extracts only chosen files ----------
import io, time, random, struct, zlib, zipfile, threading
import concurrent.futures as cf
import requests

class RangeReader:
    """Read-only, seekable file-like object over HTTP Range requests, so zipfile can read a remote zip without downloading it."""
    def __init__(self, resolve_url):
        self.resolve_url, self.lock, self.local = resolve_url, threading.Lock(), threading.local()
        self.url, self.pos = resolve_url(), 0
        self.size = int(self._request(0, 0).headers["Content-Range"].split("/")[-1])
    def _request(self, a, b):
        last = None
        for attempt in range(5):
            try:
                if not hasattr(self.local, "s"): self.local.s = requests.Session()
                r = self.local.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=120)
                code = r.status_code
                if code == 206:
                    r.content                      # read the (small) body now
                    return r
                r.close()
                if code == 200:
                    raise RuntimeError("The server ignored the Range header, so partial download is not possible.")
                if code in (400, 401, 403):        # the signed link probably expired
                    with self.lock: self.url = self.resolve_url()
                last = f"HTTP {code}"
            except requests.RequestException as e:
                last = repr(e)
            time.sleep(1 + attempt)
        raise RuntimeError(f"Range request failed: {last}")
    def get(self, a, b): return self._request(a, b).content
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        end = min(self.pos + n, self.size) - 1
        if end < self.pos: return b""
        data = self.get(self.pos, end); self.pos += len(data); return data
    def close(self): pass

def split_of(parts):
    for p in [x.lower() for x in parts[:-1]]:
        if p in ("train", "training"): return "train"
        if p in ("valid", "val", "validation"): return "valid"
        if p == "test": return "test"
    return None

def choose_members(infos, counts, seed=42):
    imgs, labs = {}, {}
    for i in infos:
        if i.is_dir(): continue
        parts = i.filename.split("/"); sp = split_of(parts)
        if sp is None: continue
        base = parts[-1]; low = base.lower()
        if low.endswith(".lines.json"): labs[(sp, base[:-len(".lines.json")])] = i
        elif low.endswith((".jpg", ".jpeg", ".png")): imgs[(sp, os.path.splitext(base)[0])] = i
    rng, chosen = random.Random(seed), []
    for sp, n in counts.items():
        keys = sorted(k for k in imgs if k[0] == sp)
        pool = [k for k in keys if k in labs] or keys          # the test split often has no labels
        rng.shuffle(pool)
        picked = pool[:n]
        print(f"  {sp}: {len(picked)} images selected (of {len(keys)}), {sum(k in labs for k in picked)} with labels")
        for k in picked:
            chosen.append(imgs[k])
            if k in labs: chosen.append(labs[k])
    return chosen

def download_subset(resolve_url, counts, dest, workers=24):
    rr = RangeReader(resolve_url)
    print(f"Remote archive: {rr.size / 1e9:.1f} GB (NOT downloaded; only the selected files are read)")
    infos = zipfile.ZipFile(rr).infolist()
    print("Files in archive:", len(infos))
    chosen = choose_members(infos, counts)
    need_gb = sum(i.file_size for i in chosen) / 1e9
    print(f"Selected {len(chosen)} files, about {need_gb:.1f} GB on disk. Free disk: {free_gb():.0f} GB")
    assert chosen, "No train/valid/test images found in the archive: check its folder names."
    assert need_gb < free_gb() - 3, "Not enough free disk: lower the DL_* counts."
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True); root = dest.resolve()

    def fetch(i):
        out = (dest / i.filename).resolve()
        if root not in out.parents: raise RuntimeError("unsafe path in archive: " + i.filename)
        if out.exists() and out.stat().st_size == i.file_size: return                # already there (resume)
        a = i.header_offset
        b = min(a + 30 + len(i.filename.encode("utf-8")) + 1024 + i.compress_size, rr.size) - 1
        data = rr.get(a, b)
        if data[:4] != b"PK": raise RuntimeError("bad local header")
        nlen, elen = struct.unpack("<HH", data[26:30])
        s = 30 + nlen + elen; e = s + i.compress_size
        if e > len(data): data = rr.get(a, a + e - 1)
        raw = data[s:e]
        content = raw if i.compress_type == 0 else zlib.decompress(raw, -15)
        if i.compress_type not in (0, 8): raise RuntimeError(f"unsupported compression {i.compress_type}")
        if (zlib.crc32(content) & 0xFFFFFFFF) != i.CRC: raise RuntimeError("CRC mismatch")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part"); tmp.write_bytes(content); os.replace(tmp, out)

    todo = chosen
    for attempt in range(3):
        failed = []
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(fetch, i): i for i in todo}
            for k, f in enumerate(cf.as_completed(futs), 1):
                try: f.result()
                except Exception as e: failed.append((futs[f], repr(e)))
                if k % 2000 == 0: print(f"  {k}/{len(todo)} files")
        if not failed: break
        print(f"{len(failed)} files failed (e.g. {failed[0][1]}); retrying...")
        todo = [i for i, _ in failed]
    assert not failed, f"{len(failed)} files could not be downloaded"
    print("Subset ready in", dest)
    return dest

def kaggle_resolve():
    r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}",
                     allow_redirects=False, stream=True, timeout=60)
    code, loc = r.status_code, r.headers.get("Location"); r.close()
    if code in (301, 302, 303, 307, 308) and loc: return loc
    raise RuntimeError(f"Kaggle did not return a download link (HTTP {code}). Anonymous access may be blocked: "
                       "use DATA_SOURCE='url' or 'local' instead.")

print(f"Free disk on /content: {free_gb():.0f} GB")
cache = Path.home() / ".cache/kagglehub"
if CLEAN_KAGGLEHUB_CACHE and DATA_SOURCE != "kagglehub" and cache.exists():
    print("Removing old kagglehub cache to free disk...")
    shutil.rmtree(cache, ignore_errors=True)
    print(f"Free disk now: {free_gb():.0f} GB")

if DATA_SOURCE == "kaggle_subset":
    download_subset(kaggle_resolve, {"train": DL_TRAIN, "valid": DL_VAL, "test": DL_TEST}, LOCAL_DATA)
    DATA_ROOT = Path(LOCAL_DATA)
elif DATA_SOURCE == "kagglehub":
    run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
    import kagglehub
    DATA_ROOT = Path(kagglehub.dataset_download(KAGGLE_SLUG))      # downloads EVERYTHING (needs a lot of disk)
elif DATA_SOURCE == "url":
    import zipfile, tarfile
    assert DATA_URL, "Set DATA_URL first."
    Path(LOCAL_DATA).mkdir(parents=True, exist_ok=True)
    archive = "/content/dataset_download"
    if "drive.google.com" in DATA_URL:
        run([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        run(["gdown", "--fuzzy", DATA_URL, "-O", archive])
    else:
        run(["wget", "-q", "--show-progress", "-O", archive, DATA_URL])
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z: z.extractall(LOCAL_DATA)
    else:
        with tarfile.open(archive, "r:*") as t: t.extractall(LOCAL_DATA)
    os.remove(archive)
    DATA_ROOT = Path(LOCAL_DATA)
else:   # "local": e.g. upload a zip in the Files panel, then: shutil.unpack_archive("/content/x.zip", LOCAL_DATA)
    DATA_ROOT = Path(LOCAL_DATA)
print("DATA_ROOT:", DATA_ROOT, "| free disk now:", round(free_gb()), "GB")


# %% Cell 2
import os, json, time, random, math, copy, csv, warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(0)          # avoid CPU oversubscription inside DataLoader workers
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| Device:", dev)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          "| memory (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
else:
    print("WARNING: no GPU. Runtime > Change runtime type > T4 GPU, then restart and run again.")

# ---------------- Configuration ----------------
W, H = 800, 288            # input resolution (was 512 x 288)
LINE_W = 5                 # lane mask thickness at this resolution
CROP_TOP = 0.0             # fraction of the image height cut from the top; measured automatically below
CHANNELS = (48, 96, 192, 384)   # backbone widths (old model: 32, 64, 128, 256). Go back to the old values if too slow
POS_W = 1.5                # BCE positive weight (was 3.0, which encouraged over-thick predictions)
TOL = 3                    # pixel tolerance for the tolerant F1
N_TRAIN = 30000            # None = all ~100K training images
N_VAL = 2000               # used for checkpoint + threshold selection
N_HOLDOUT = 2000           # NEVER used for selection; final reported score
EPOCHS = 15
BATCH = 8                  # use 4 if you hit CUDA OOM
LR = 3e-4                  # peak LR (reached after warmup)
WARMUP_EPOCHS = 1
WEIGHT_DECAY = 1e-4
PATIENCE = 8
MAX_MIN = 0                # 0 = no time limit
EMA_DECAY = 0.999
FOCAL_W = 0.0              # try 0.5 if recall is low; threshold sweep compensates calibration
SELECT_METRIC = "tolerant_f1"   # or "strict_f1"
TTA_FLIP = True            # average prediction with horizontally flipped input at eval
RESUME = True              # continue from OUT_DIR/last_v2.pt if it exists
NUM_WORKERS = min(4, os.cpu_count() or 1)   # Colab usually has only 2 CPUs: image decoding may be the bottleneck
USE_AMP = (dev.type == "cuda")


# %% Cell 3
def find_dataset_root(preferred):
    if preferred.exists():
        return preferred
    base = Path("/content")
    print("Configured path not found. Searching under", base)
    if base.exists():
        for p in base.rglob("*.lines.json"):
            return p.parent.parent if p.parent.name.lower() == "labels" else p.parent
    raise FileNotFoundError(f"Could not find CurveLanes at {preferred}. Check the setup cell.")

DATA_ROOT = find_dataset_root(DATA_ROOT)
print("Using DATA_ROOT:", DATA_ROOT)

label_files = sorted(DATA_ROOT.rglob("*.lines.json"))
print("JSON annotation files:", len(label_files))
assert label_files, "No *.lines.json files found."

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
image_index = {}
for p in DATA_ROOT.rglob("*"):
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
        image_index.setdefault(p.stem, p)

pairs, missing_images = [], []
for lp in label_files:
    ip = image_index.get(lp.name[:-len(".lines.json")])
    (missing_images.append(str(lp)) if ip is None else pairs.append((ip, lp)))
print("Matched pairs:", len(pairs), "| annotations without image:", len(missing_images))
assert pairs

def split_name(path):
    parts = [x.lower() for x in path.parts]
    if "train" in parts: return "train"
    if "valid" in parts or "val" in parts or "validation" in parts: return "valid"
    if "test" in parts: return "test"
    return "unknown"

train_pairs = [p for p in pairs if split_name(p[1]) == "train"]
val_pairs   = [p for p in pairs if split_name(p[1]) == "valid"]
if not train_pairs or not val_pairs:
    print("Official train/valid folders not both detected; creating a deterministic 90/10 split.")
    shuffled = pairs.copy(); random.Random(SEED).shuffle(shuffled)
    cut = max(1, int(0.9 * len(shuffled)))
    train_pairs, val_pairs = shuffled[:cut], shuffled[cut:]

rng = random.Random(SEED)
rng.shuffle(train_pairs); rng.shuffle(val_pairs)
if N_TRAIN: train_pairs = train_pairs[:N_TRAIN]

# Disjoint validation (selection) and hold-out (final report) sets
if len(val_pairs) < N_VAL + N_HOLDOUT:
    cut = len(val_pairs) // 2
    holdout_pairs, val_pairs = val_pairs[cut:], val_pairs[:cut]
else:
    holdout_pairs, val_pairs = val_pairs[N_VAL:N_VAL + N_HOLDOUT], val_pairs[:N_VAL]
print(f"Train: {len(train_pairs)} | Val (selection): {len(val_pairs)} | Hold-out (final): {len(holdout_pairs)}")

sample_annotation = json.loads(train_pairs[0][1].read_text(encoding="utf-8"))
print("Annotation keys:", list(sample_annotation.keys()), "| lanes:", len(sample_annotation.get("Lines", [])))


# %% Cell 4
# ---- Free disk space (optional, irreversible for this Colab copy) ----
# Training only reads the images in train_pairs / val_pairs / holdout_pairs (N_TRAIN + N_VAL + N_HOLDOUT images).
# Everything else (the rest of train, and the test split) can be deleted to free tens of GB.
FREE_UNUSED = False          # set True when the disk is nearly full

def disk_report():
    u = shutil.disk_usage("/content"); print(f"Disk: used {u.used/1e9:.1f} GB | free {u.free/1e9:.1f} GB")
disk_report()
if FREE_UNUSED:
    keep = {str(i) for i, _ in train_pairs + val_pairs + holdout_pairs}
    freed, n = 0, 0
    for p in image_index.values():                          # every image not used for training/evaluation
        if str(p) not in keep:
            try: freed += p.stat().st_size; p.unlink(); n += 1
            except FileNotFoundError: pass
    keep_labels = {str(l) for _, l in train_pairs + val_pairs + holdout_pairs}
    for _, lp in pairs:                                     # and their label files
        if str(lp) not in keep_labels:
            try: freed += lp.stat().st_size; lp.unlink()
            except FileNotFoundError: pass
    print(f"Deleted {n} unused images, freed {freed/1e9:.1f} GB")
    disk_report()


# %% Cell 5
def read_lanes(label_path):
    ann = json.loads(Path(label_path).read_text(encoding="utf-8"))
    lanes = []
    for lane in ann.get("Lines", []):
        pts = [[float(p["x"]), float(p["y"])] for p in lane
               if isinstance(p, dict) and "x" in p and "y" in p]
        if len(pts) >= 2:
            lanes.append(np.asarray(pts, dtype=np.float32))
    return lanes

def augment(img, lanes):
    """Geometric + photometric augmentation. Labels are transformed as points, then rasterised."""
    if random.random() < 0.8:                                   # mild affine
        M = cv2.getRotationMatrix2D((W / 2, H / 2), random.uniform(-5, 5), random.uniform(0.9, 1.1))
        M[0, 2] += random.uniform(-0.06, 0.06) * W
        M[1, 2] += random.uniform(-0.04, 0.04) * H
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        lanes = [l @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32) for l in lanes]
    if random.random() < 0.5:                                   # horizontal flip
        img = img[:, ::-1]
        lanes = [np.stack([(W - 1) - l[:, 0], l[:, 1]], 1) for l in lanes]
    img = np.ascontiguousarray(img).astype(np.float32)
    if random.random() < 0.8:                                   # brightness / contrast
        img = img * random.uniform(0.7, 1.3) + random.uniform(-25, 25)
    if random.random() < 0.3:                                   # gamma (night / glare)
        g = random.uniform(0.7, 1.5)
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** g
    if random.random() < 0.3:                                   # random shadow polygon
        x1, x2 = sorted(random.sample(range(W), 2))
        poly = np.array([[x1, 0], [x2, 0], [random.randint(0, W), H], [random.randint(0, W), H]], np.int32)
        shade = np.zeros((H, W), np.float32); cv2.fillPoly(shade, [poly], 1.0)
        img = img * (1.0 - shade[..., None] * random.uniform(0.2, 0.5))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    if random.random() < 0.2:
        img = np.clip(img.astype(np.float32) + np.random.randn(*img.shape).astype(np.float32) * 6, 0, 255).astype(np.uint8)
    return img, lanes

def load_sample(image_path, label_path, train):
    # REDUCED_2 decodes the 2650x1440 JPEG at half size: ~2-3x faster than full decode.
    img = cv2.imread(image_path, cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        raise RuntimeError(f"Could not read {image_path}")
    rh, rw = img.shape[:2]
    crop_r = int(CROP_TOP * rh)                                  # rows removed from the top (reduced px)
    img = img[crop_r:]
    ow, oh = rw * 2, (rh - crop_r) * 2                           # size of the cropped region in original px
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    scale = np.array([W / ow, H / oh], dtype=np.float32)
    shift = np.array([0.0, crop_r * 2.0], dtype=np.float32)      # crop offset in original px
    lanes = [(l - shift) * scale for l in read_lanes(label_path)]
    if train:
        img, lanes = augment(img, lanes)
    mask = np.zeros((H, W), dtype=np.uint8)
    for l in lanes:
        cv2.polylines(mask, [np.round(l).astype(np.int32)], False, 1, LINE_W)
    return np.ascontiguousarray(img), mask


# %% Cell 6
# Measure where lanes start (top of the lane region) and crop the empty sky above it.
_ys = []
for ip, lp in random.Random(1).sample(train_pairs, min(300, len(train_pairs))):
    h = cv2.imread(str(ip), cv2.IMREAD_REDUCED_COLOR_2).shape[0] * 2
    for l in read_lanes(lp):
        _ys.append(float(l[:, 1].min()) / h)
p1, p5 = np.percentile(_ys, [1, 5])
CROP_TOP = float(np.clip(math.floor((p1 - 0.03) * 20) / 20, 0.0, 0.6))   # keep a 3% margin, round down to 0.05
print(f"Lane top (fraction of image height): 1st pct={p1:.3f}, 5th pct={p5:.3f}  ->  CROP_TOP = {CROP_TOP}")


# %% Cell 7
class CurveLanesDS(Dataset):
    def __init__(self, pairs, train):
        self.pairs = [(str(i), str(l)) for i, l in pairs]
        self.train = train
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        img, mask = load_sample(*self.pairs[idx], self.train)
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(mask)[None]   # uint8 tensors

def make_loader(pairs, train):
    return DataLoader(CurveLanesDS(pairs, train), batch_size=BATCH, shuffle=train,
                      num_workers=NUM_WORKERS, pin_memory=(dev.type == "cuda"),
                      drop_last=train, persistent_workers=NUM_WORKERS > 0,
                      prefetch_factor=4 if NUM_WORKERS > 0 else None)

train_loader   = make_loader(train_pairs, True)
val_loader     = make_loader(val_pairs, False)
holdout_loader = make_loader(holdout_pairs, False)

# Check decode/augment speed and look at augmented samples
t0 = time.time(); xb, yb = next(iter(train_loader))
print("First batch:", tuple(xb.shape), tuple(yb.shape), "| seconds:", round(time.time() - t0, 1))
print("Lane-pixel ratio in batch:", round(float(yb.float().mean()), 5))
assert yb.sum() > 0, "Masks are empty - verify the JSON parser."
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for i, ax in enumerate(axes.flat):
    ax.imshow(xb[i].permute(1, 2, 0).numpy()); ax.imshow(np.ma.masked_where(yb[i, 0].numpy() == 0, yb[i, 0].numpy()), cmap="autumn", alpha=0.7)
    ax.set_title(f"Augmented train sample {i}"); ax.axis("off")
plt.tight_layout(); plt.show()


# %% Cell 8
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.block(x)

class SCNNPass(nn.Module):
    """Four-direction spatial message passing over feature-map rows and columns."""
    def __init__(self, channels=128, kernel_size=9):
        super().__init__()
        k = kernel_size
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, (1, k), padding=(0, k // 2), bias=False),
            nn.Conv2d(channels, channels, (1, k), padding=(0, k // 2), bias=False),
            nn.Conv2d(channels, channels, (k, 1), padding=(k // 2, 0), bias=False),
            nn.Conv2d(channels, channels, (k, 1), padding=(k // 2, 0), bias=False)])
    def sweep(self, x, conv, dim, reverse=False):
        slices = list(x.split(1, dim=dim))
        order = range(len(slices) - 2, -1, -1) if reverse else range(1, len(slices))
        for i in order:
            neighbor = slices[i + 1] if reverse else slices[i - 1]
            slices[i] = slices[i] + F.relu(conv(neighbor))
        return torch.cat(slices, dim=dim)
    def forward(self, x):
        x = self.sweep(x, self.convs[0], dim=2, reverse=False)
        x = self.sweep(x, self.convs[1], dim=2, reverse=True)
        x = self.sweep(x, self.convs[2], dim=3, reverse=False)
        x = self.sweep(x, self.convs[3], dim=3, reverse=True)
        return x

class SCNNDecoder(nn.Module):
    """SCNN trained from scratch (no pretrained weights) + a light decoder.
    Message passing runs at 1/8 resolution; the result is upsampled to 1/4 and fused with
    early 1/4-resolution features, so the output is sharper than the old 1/8 -> x8 bilinear head."""
    def __init__(self, ch=(48, 96, 192, 384)):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.layers = nn.ModuleList([ConvBlock(3, c1, stride=2),      # 1/2
                                     ConvBlock(c1, c2, stride=2),     # 1/4  (skip features)
                                     ConvBlock(c2, c3, stride=2),     # 1/8
                                     ConvBlock(c3, c4, stride=1)])    # 1/8
        self.neck = nn.Sequential(
            nn.Conv2d(c4, c4, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(c4), nn.ReLU(inplace=True),
            nn.Conv2d(c4, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.scnn = SCNNPass(128)
        self.fuse = ConvBlock(128 + c2, 64)
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(64, 1, 1))
    def forward(self, x):
        f1 = self.layers[0](x); f2 = self.layers[1](f1)
        f4 = self.layers[3](self.layers[2](f2))
        z = self.scnn(self.neck(f4))
        z = F.interpolate(z, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        out = self.head(self.fuse(torch.cat([z, f2], 1)))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

ARCHITECTURE = "SCNN_Decoder"
model = SCNNDecoder(CHANNELS).to(dev)
print("Parameters (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 2))
with torch.no_grad():
    print("Dummy output:", model(torch.zeros(1, 3, H, W, device=dev)).shape)


# %% Cell 9
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def prep(xb, yb):
    xb = xb.to(dev, non_blocking=True).float() / 255.0
    return (xb - MEAN) / STD, yb.to(dev, non_blocking=True).float()

def metric_counts(pred, target):
    dilate = lambda z: F.max_pool2d(z, 2 * TOL + 1, stride=1, padding=TOL)
    tp = (pred * target).sum()
    return torch.stack([tp, pred.sum(), target.sum(),
                        (pred * dilate(target)).sum(), (target * dilate(pred)).sum()]).double()

def metrics_from_counts(c):
    tp, pc, tc, tol_pred, tol_target = [float(v) for v in c]
    precision = tol_pred / max(pc, 1e-9)
    recall = tol_target / max(tc, 1e-9)
    return {"strict_f1": 2 * tp / max(pc + tc, 1e-9),
            "tolerant_f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "precision": precision, "recall": recall, "iou": tp / max(pc + tc - tp, 1e-9)}

def loss_fn(logits, target):
    pos_w = POS_W
    bce_el = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = (bce_el * (1 + (pos_w - 1) * target)).mean()            # == BCE with pos_weight=3
    p = torch.sigmoid(logits)
    inter_i = (p * target).sum(dim=(1, 2, 3)); den_i = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_img = (1 - (2 * inter_i + 1) / (den_i + 1)).mean()          # per-image Dice
    dice_batch = 1 - (2 * inter_i.sum() + 1) / (den_i.sum() + 1)     # batch Dice: closer to dataset-level F1
    loss = loss + 0.5 * dice_img + 0.5 * dice_batch
    if FOCAL_W > 0:
        pt = p * target + (1 - p) * (1 - target)
        loss = loss + FOCAL_W * (((1 - pt) ** 2) * bce_el).mean()
    return loss

class EMA:
    """Exponential moving average of weights (and BN stats); usually +0.5-1.5 F1 for free."""
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters(): p.requires_grad_(False)
        self.decay = decay
    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point: e.mul_(d).add_(m.detach(), alpha=1 - d)
            else: e.copy_(m)

@torch.no_grad()
def evaluate(net, loader, thresholds=(0.5,), tta=False):
    net.eval()
    totals = {t: torch.zeros(5, dtype=torch.float64, device=dev) for t in thresholds}
    for xb, yb in loader:
        xb, yb = prep(xb, yb)
        with torch.autocast(device_type=dev.type, enabled=USE_AMP):
            probs = torch.sigmoid(net(xb)).float()
            if tta:
                probs = 0.5 * (probs + torch.sigmoid(net(xb.flip(3))).float().flip(3))
        for t in thresholds:
            totals[t] += metric_counts((probs >= t).float(), yb)
    return {t: metrics_from_counts(v) for t, v in totals.items()}


# %% Cell 10
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
steps_per_epoch = len(train_loader)
total_steps = EPOCHS * steps_per_epoch
warmup_steps = max(1, WARMUP_EPOCHS * steps_per_epoch)
scheduler = SequentialLR(
    optimizer,
    [LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
     CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6)],
    milestones=[warmup_steps])
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
ema = EMA(model, EMA_DECAY)

best_path, last_path = OUT_DIR / "best_model_v2.pt", OUT_DIR / "last_v2.pt"
history = {"train_loss": [], "val_strict_f1": [], "val_tolerant_f1": [], "val_iou": [], "lr": []}
best_score, start_epoch, bad_epochs, global_step = -1.0, 0, 0, 0

if RESUME and last_path.exists():
    ck = torch.load(last_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.module.load_state_dict(ck["ema"])
    optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"]); history = ck["history"]
    best_score, start_epoch, bad_epochs, global_step = ck["best_score"], ck["epoch"] + 1, ck["bad_epochs"], ck["global_step"]
    print(f"Resumed from epoch {start_epoch}, best {SELECT_METRIC}={best_score:.4f}")

print(f"Steps/epoch: {steps_per_epoch} | total steps: {total_steps} | warmup steps: {warmup_steps}")
t_start = time.time()

for epoch in range(start_epoch, EPOCHS):
    model.train(); running, seen, t_ep = 0.0, 0, time.time()
    for xb, yb in train_loader:
        xb, yb = prep(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, enabled=USE_AMP):
            logits = model(xb)
        loss = loss_fn(logits.float(), yb)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        if scaler.get_scale() >= scale_before:        # optimizer step was not skipped by AMP
            scheduler.step()
        global_step += 1
        ema.update(model, global_step)
        running += float(loss.item()); seen += 1
        if seen % 500 == 0:
            print(f"  step {seen}/{steps_per_epoch} | loss {running / seen:.4f} | {(time.time() - t_ep) / seen:.2f}s/step")

    res = evaluate(ema.module, val_loader)[0.5]       # evaluate the EMA weights
    history["train_loss"].append(running / max(seen, 1)); history["lr"].append(optimizer.param_groups[0]["lr"])
    history["val_strict_f1"].append(res["strict_f1"]); history["val_tolerant_f1"].append(res["tolerant_f1"])
    history["val_iou"].append(res["iou"])
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | loss={history['train_loss'][-1]:.4f} | strict F1={res['strict_f1']:.4f} | "
          f"tolerant F1={res['tolerant_f1']:.4f} | IoU={res['iou']:.4f} | lr={history['lr'][-1]:.2e} | "
          f"{(time.time() - t_ep) / 60:.1f} min")

    if res[SELECT_METRIC] > best_score:
        best_score, bad_epochs = res[SELECT_METRIC], 0
        torch.save({"model_state_dict": ema.module.state_dict(),
                    "config": {"W": W, "H": H, "architecture": ARCHITECTURE, "channels": CHANNELS, "crop_top": CROP_TOP},
                    f"best_val_{SELECT_METRIC}": best_score}, best_path)
        print("  Saved best checkpoint")
    else:
        bad_epochs += 1
    torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
                "best_score": best_score, "epoch": epoch, "bad_epochs": bad_epochs, "global_step": global_step}, last_path)
    if bad_epochs >= PATIENCE:
        print("Early stopping."); break
    if MAX_MIN and (time.time() - t_start) / 60 > MAX_MIN:
        print("Time limit reached."); break

print("Training minutes:", round((time.time() - t_start) / 60, 2), "| best val", SELECT_METRIC, round(best_score, 4))


# %% Cell 11
# Load best EMA weights, pick the threshold on the VALIDATION set, then report once on the HOLD-OUT set.
final_model = SCNNDecoder(CHANNELS).to(dev)
final_model.load_state_dict(torch.load(best_path, map_location=dev, weights_only=False)["model_state_dict"])

thresholds = tuple(round(float(t), 2) for t in np.arange(0.20, 0.801, 0.05))
val_results = evaluate(final_model, val_loader, thresholds, tta=TTA_FLIP)
for t, r in val_results.items():
    print(f"val thr={t:.2f} | strict={r['strict_f1']:.4f} | tolerant={r['tolerant_f1']:.4f} | "
          f"P={r['precision']:.4f} R={r['recall']:.4f} IoU={r['iou']:.4f}")
best_threshold = max(val_results, key=lambda t: val_results[t][SELECT_METRIC])
print("\nSelected threshold (validation):", best_threshold)

hold = evaluate(final_model, holdout_loader, (best_threshold,), tta=TTA_FLIP)[best_threshold]
print("HOLD-OUT (unbiased):", {k: round(v, 4) for k, v in hold.items()})
hold_no_tta = evaluate(final_model, holdout_loader, (best_threshold,), tta=False)[best_threshold]
print("HOLD-OUT without TTA:", {k: round(v, 4) for k, v in hold_no_tta.items()})


# %% Cell 12
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(history["train_loss"], marker="o"); axes[0].set_title("Training loss"); axes[0].grid(True)
axes[1].plot(history["val_tolerant_f1"], marker="o", label="Tolerant F1")
axes[1].plot(history["val_strict_f1"], marker="o", label="Strict F1")
axes[1].set_title("Validation F1 (EMA weights)"); axes[1].legend(); axes[1].grid(True)
axes[2].plot(history["lr"], marker="o"); axes[2].set_title("LR at end of epoch"); axes[2].grid(True)
for a in axes: a.set_xlabel("Epoch")
plt.tight_layout(); plt.savefig(str(OUT_DIR / "training_curves.png"), dpi=140); plt.show()

final_model.eval()
xb, yb = next(iter(holdout_loader))
xn, yn = prep(xb[:4], yb[:4])
with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=USE_AMP):
    probs = torch.sigmoid(final_model(xn)).float()
pred = (probs >= best_threshold).float().cpu().numpy()[:, 0]
fig, axes = plt.subplots(4, 3, figsize=(15, 13))
for i in range(4):
    img = xb[i].permute(1, 2, 0).numpy()
    axes[i, 0].imshow(img); axes[i, 0].set_title("Input")
    axes[i, 1].imshow(yb[i, 0].numpy(), cmap="gray"); axes[i, 1].set_title("Ground truth")
    axes[i, 2].imshow(img); axes[i, 2].imshow(np.ma.masked_where(pred[i] == 0, pred[i]), cmap="autumn", alpha=0.8); axes[i, 2].set_title("Prediction")
    for a in axes[i]: a.axis("off")
plt.tight_layout(); plt.savefig(str(OUT_DIR / "prediction_examples.png"), dpi=140); plt.show()

with open(str(OUT_DIR / "evaluation_results.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["split", "threshold", "strict_f1", "tolerant_f1", "precision", "recall", "iou"])
    for t, r in val_results.items():
        wr.writerow(["val", t, r["strict_f1"], r["tolerant_f1"], r["precision"], r["recall"], r["iou"]])
    wr.writerow(["holdout_tta", best_threshold, *[hold[k] for k in ("strict_f1", "tolerant_f1", "precision", "recall", "iou")]])
torch.save({"model_state_dict": final_model.state_dict(), "best_threshold": best_threshold,
            "history": history, "architecture": ARCHITECTURE, "W": W, "H": H,
            "channels": CHANNELS, "crop_top": CROP_TOP},
           str(OUT_DIR / "final_model_and_results.pt"))
print("Saved:", [p.name for p in OUT_DIR.glob("*")])


# ## Download results (run before the session ends)


# %% Cell 13
bundle = shutil.make_archive(str(OUT_DIR) + "_results", "zip", OUT_DIR)   # model, curves, predictions, CSV
print("Bundle:", bundle, "| MB:", round(os.path.getsize(bundle) / 1e6, 1))
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(bundle)
