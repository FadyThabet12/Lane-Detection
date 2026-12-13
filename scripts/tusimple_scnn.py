"""TuSimple: simple CNN + SCNN

Converted from notebooks/SCNN_TuSimple_simple.ipynb.
"""


# # Lane Detection with Spatial CNN (SCNN) on TuSimple
#
# **Goal:** F1-score ≥ 90% on the TuSimple test set.
#
# **Pipeline:** image → simple CNN → **SCNN message passing** → (1) lane segmentation + (2) lane existence → lane points → TuSimple F1.
#
# | Split | Files | Images | Used for |
# |---|---|---|---|
# | Train | `label_data_0313.json`, `label_data_0601.json` | 3268 | learning the weights |
# | Validation | `label_data_0531.json` | 358 | best checkpoint and threshold tuning |
# | Test | `test_label.json` | 2782 | final result only |
#
# **Run on a GPU** (Colab: *Runtime → Change runtime type → T4 GPU*).


# ## 1. Setup and settings


# %% Cell 1
import os, glob, json, math, time, copy, random
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

SMOKE = os.environ.get("TUSIMPLE_SMOKE") == "1"   # quick code test on a few images
USE_DRIVE = False   # True on Colab = keep checkpoints in Google Drive (safe if the session disconnects)
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK_DIR = os.environ.get("TUSIMPLE_WORK",
    "/content/drive/MyDrive/scnn_tusimple" if USE_DRIVE else "./scnn_work")
os.makedirs(WORK_DIR, exist_ok=True)

BACKBONE   = "simple"         # "simple" = plain CNN trained from zero, "vgg16_bn" = pretrained, as in the SCNN paper
PRETRAINED = BACKBONE == "vgg16_bn" and not SMOKE
ORIG_H, ORIG_W = 720, 1280
CROP_TOP   = 160              # the top rows are sky: no lane labels there
IMG_H, IMG_W = 288, 800
MAX_LANES  = 6                # 3 slots left of the car + 3 slots right
NUM_CLASSES = MAX_LANES + 1   # + background
LANE_WIDTH = 12               # thickness of the drawn training mask (pixels)

BATCH_SIZE  = 8 if device.type == "cuda" else 2
EPOCHS      = 1 if SMOKE else 60      # a network trained from zero needs more epochs
LR_BACKBONE = 1e-4 if BACKBONE == "vgg16_bn" else 1e-3   # small only for pretrained weights
LR_HEAD     = 1e-3
NUM_WORKERS = 0 if SMOKE else 2
AMP = device.type == "cuda"   # mixed precision = faster, less memory

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)


# ## 2. Download and read the dataset
# If Kaggle asks for a login, create an API token in your Kaggle account. You can also set `TUSIMPLE_DIR` to a folder you already downloaded.


# %% Cell 2
DATA_DIR = os.environ.get("TUSIMPLE_DIR")
if not DATA_DIR:
    import kagglehub
    DATA_DIR = kagglehub.dataset_download("manideep1108/tusimple")
print("Dataset folder:", DATA_DIR)

# find every folder that contains "clips" and every label file, whatever the folder layout is
CLIP_ROOTS, JSONS = [], {}
for dp, dirs, files in os.walk(DATA_DIR):
    if "clips" in dirs:
        CLIP_ROOTS.append(dp)
        dirs.remove("clips")          # no need to walk through thousands of frames
    for f in files:
        if f.endswith(".json"):
            JSONS[f] = os.path.join(dp, f)
print("Label files:", sorted(JSONS))

def load_records(names, is_test=False):
    roots = sorted(CLIP_ROOTS, key=lambda r: ("test" in os.path.relpath(r, DATA_DIR).lower()) != is_test)
    records = []
    for name in names:
        with open(JSONS[name]) as f:
            for line in f:
                r = json.loads(line)
                r["path"] = next(os.path.join(x, r["raw_file"]) for x in roots
                                 if os.path.exists(os.path.join(x, r["raw_file"])))
                records.append(r)
    return records

train_records = load_records(["label_data_0313.json", "label_data_0601.json"])
val_records   = load_records(["label_data_0531.json"])
test_records  = load_records(["test_label.json"], is_test=True)
if SMOKE:
    train_records, val_records, test_records = train_records[:8], val_records[:4], test_records[:4]
print(f"train={len(train_records)}  val={len(val_records)}  test={len(test_records)}")


# ## 3. Labels and augmentation
# TuSimple gives each lane as x positions at fixed image rows (`h_samples`, `-2` = no point). We draw them as a mask.
#
# Each lane gets a **slot** from its position: slots 1-3 are left of the car, 4-6 are right. So a given class always means the same lane.
#
# Augmentation (as in the CamVid notebook: flip, rotate, shift, scale, colour) is applied to the **points first**, then the mask is drawn, so labels stay correct after a flip.


# %% Cell 3
def record_to_lanes(r):
    # list of (N,2) point arrays in network-input coordinates
    sx, sy = IMG_W / ORIG_W, IMG_H / (ORIG_H - CROP_TOP)
    lanes = []
    for xs in r["lanes"]:
        pts = [(x * sx, (y - CROP_TOP) * sy) for x, y in zip(xs, r["h_samples"]) if x >= 0 and y >= CROP_TOP]
        if len(pts) >= 2:
            lanes.append(np.array(pts, np.float32))
    return lanes

def assign_slots(lanes):
    # extend each lane to the bottom of the image and order lanes by that x position
    left, right = [], []
    for pts in lanes:
        low = pts[np.argsort(pts[:, 1])][-10:]          # the lowest points
        if np.ptp(low[:, 1]) < 1:
            xb = low[:, 0].mean()
        else:
            a, b = np.polyfit(low[:, 1], low[:, 0], 1)
            xb = a * IMG_H + b
        (left if xb < IMG_W / 2 else right).append((xb, pts))
    slots = [None] * MAX_LANES
    for i, (_, p) in enumerate(sorted(left, key=lambda t: -t[0])[:3]):
        slots[2 - i] = p
    for i, (_, p) in enumerate(sorted(right, key=lambda t: t[0])[:3]):
        slots[3 + i] = p
    return slots

def draw_mask(slots):
    mask = np.zeros((IMG_H, IMG_W), np.uint8)
    exist = np.zeros(MAX_LANES, np.float32)
    for i, pts in enumerate(slots):
        if pts is None:
            continue
        cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, i + 1, LANE_WIDTH)
        exist[i] = 1
    return mask, exist

def read_image(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(img[CROP_TOP:], (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)

def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())

def augment(img, lanes):
    if random.random() < 0.5:                                   # horizontal flip
        img = img[:, ::-1].copy()
        lanes = [np.stack([IMG_W - 1 - p[:, 0], p[:, 1]], 1) for p in lanes]
    M = cv2.getRotationMatrix2D((IMG_W / 2, IMG_H / 2), random.uniform(-6, 6), random.uniform(0.9, 1.1))
    M[0, 2] += random.uniform(-0.05, 0.05) * IMG_W
    M[1, 2] += random.uniform(-0.04, 0.04) * IMG_H
    img = cv2.warpAffine(img, M, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
    lanes = [(p @ M[:, :2].T + M[:, 2]).astype(np.float32) for p in lanes]
    alpha, beta = random.uniform(0.7, 1.3), random.uniform(-30, 30)   # contrast, brightness
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.15:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img, lanes

class TuSimpleDataset(Dataset):
    def __init__(self, records, train=False):
        self.records, self.train = records, train
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        img, lanes = read_image(r["path"]), record_to_lanes(r)
        if self.train:
            img, lanes = augment(img, lanes)
        mask, exist = draw_mask(assign_slots(lanes))
        return to_tensor(img), torch.from_numpy(mask).long(), torch.from_numpy(exist)

train_loader = DataLoader(TuSimpleDataset(train_records, train=True), batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=AMP, drop_last=True)


# %% Cell 4
PALETTE = np.array([[0,0,0],[255,0,0],[0,255,0],[0,0,255],[255,255,0],[255,0,255],[0,255,255]], np.uint8)

def denorm(x):
    return np.clip(x.cpu().numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)

def overlay(img, mask):
    out = img.copy()
    m = mask > 0
    out[m] = 0.3 * out[m] + 0.7 * PALETTE[mask[m]] / 255.0
    return out

sample_ds = TuSimpleDataset(train_records, train=True)
n = min(3, len(sample_ds))
fig, axes = plt.subplots(1, n, figsize=(6 * n, 3), squeeze=False)
for i in range(n):
    x, m, e = sample_ds[i]
    axes[0, i].imshow(overlay(denorm(x), m.numpy())); axes[0, i].axis("off")
    axes[0, i].set_title(f"exist = {e.int().tolist()}")
plt.tight_layout(); plt.show()


# ## 4. The model: backbone + Spatial CNN
# A normal CNN looks at small local areas. Lanes are **long and thin**, and often hidden by cars or dashed.
#
# **SCNN** passes information slice by slice through the feature map in four directions: **down, up, right, left**. Each row (or column) receives a message from the one before it:
#
# $$X'_j = X_j + \mathrm{ReLU}(\mathrm{Conv}(X'_{j-1}))$$
#
# This lets a visible part of a lane help find its hidden part.
#
# - **Backbone:** a plain CNN (convolution, batch norm, ReLU, pooling). No ResNet. Features are at 1/8 resolution.
# - **Segmentation head:** 7 classes (background + 6 lanes).
# - **Existence head:** is each of the 6 lanes present?


# %% Cell 5
class SCNN(nn.Module):
    def __init__(self, ch=128, k=9):
        super().__init__()
        def conv(ks):
            return nn.Conv2d(ch, ch, ks, padding=(ks[0] // 2, ks[1] // 2), bias=False)
        self.down, self.up = conv((1, k)), conv((1, k))
        self.right, self.left = conv((k, 1)), conv((k, 1))
        bound = math.sqrt(2.0 / (ch * k * 5))       # small initial weights, as in the paper
        for m in (self.down, self.up, self.right, self.left):
            nn.init.uniform_(m.weight, -bound, bound)

    @staticmethod
    def pass_messages(x, conv, dim, reverse):
        slices = list(x.split(1, dim=dim))
        if reverse:
            slices = slices[::-1]
        out = [slices[0]]
        for s in slices[1:]:
            out.append(s + F.relu(conv(out[-1])))
        if reverse:
            out = out[::-1]
        return torch.cat(out, dim=dim)

    def forward(self, x):
        x = self.pass_messages(x, self.down, 2, False)
        x = self.pass_messages(x, self.up, 2, True)
        x = self.pass_messages(x, self.right, 3, False)
        x = self.pass_messages(x, self.left, 3, True)
        return x

class ConvBlock(nn.Module):
    # two 3x3 convolutions (same block as in the CamVid notebook)
    def __init__(self, in_ch, out_ch, d=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.conv(x)

def make_backbone(name):
    if name == "simple":                      # output: 256 channels at 1/8 of the image size
        return nn.Sequential(ConvBlock(3, 32), nn.MaxPool2d(2),
                             ConvBlock(32, 64), nn.MaxPool2d(2),
                             ConvBlock(64, 128), nn.MaxPool2d(2),
                             ConvBlock(128, 256),
                             ConvBlock(256, 256, d=2))   # dilation = sees a wider area
    w = torchvision.models.VGG16_BN_Weights.IMAGENET1K_V1 if PRETRAINED else None
    feats = list(torchvision.models.vgg16_bn(weights=w).features)
    for i in (34, 37, 40):
        feats[i].dilation, feats[i].padding = (2, 2), (2, 2)
    return nn.Sequential(*(feats[:33] + feats[34:43]))           # drop the last two poolings

class LaneSCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = make_backbone(BACKBONE)
        def block(i, o, k, d=1):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        ch = 512 if BACKBONE == "vgg16_bn" else 256
        self.reduce = nn.Sequential(block(ch, 256, 3, 2), block(256, 128, 1))
        self.scnn = SCNN(128, 9)
        self.seg = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(128, NUM_CLASSES, 1))
        self.pool = nn.AvgPool2d(2)
        self.exist = nn.Sequential(nn.Linear(NUM_CLASSES * (IMG_H // 16) * (IMG_W // 16), 128),
                                   nn.ReLU(inplace=True), nn.Linear(128, MAX_LANES))

    def forward(self, x):
        f = self.scnn(self.reduce(self.backbone(x)))
        low = self.seg(f)
        e = self.exist(self.pool(low.float().softmax(1)).flatten(1))
        seg = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return seg, e

model = LaneSCNN().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")


# ## 5. Loss function
# `loss = weighted cross-entropy + Dice + 0.1 × existence BCE`
#
# - Lanes are a tiny part of the image, so the background weight is **0.4** (value from the SCNN paper).
# - **Dice loss** (from the CamVid notebook) helps with thin classes.


# %% Cell 6
ce_weight = torch.tensor([0.4] + [1.0] * MAX_LANES, device=device)

def dice_loss(logits, target, eps=1.0):
    probs = logits.softmax(1)[:, 1:]
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0             # only lanes that appear in this batch
    if not present.any():
        return logits.sum() * 0
    return 1 - ((2 * inter + eps) / (denom + eps))[present].mean()

def total_loss(seg, exist, mask, exist_gt):
    seg, exist = seg.float(), exist.float()
    return (F.cross_entropy(seg, mask, weight=ce_weight)
            + dice_loss(seg, mask)
            + 0.1 * F.binary_cross_entropy_with_logits(exist, exist_gt))


# ## 6. From model output to lane points
# For each lane that exists, we take the most likely x position on every `h_samples` row. A polynomial fit then fills small gaps (dashed lines, cars).
#
# **TTA** (test-time augmentation): also predict on the flipped image and average the two results.


# %% Cell 7
@torch.no_grad()
def predict(model, x, tta=True):
    with torch.autocast(device.type, enabled=AMP):
        seg, e = model(x)
        prob, ex = seg.float().softmax(1), e.float().sigmoid()
        if tta:
            seg2, e2 = model(x.flip(-1))
            p2 = seg2.float().softmax(1).flip(-1)
            p2 = torch.cat([p2[:, :1], p2[:, 1:].flip(1)], 1)   # left lanes <-> right lanes
            prob = (prob + p2) / 2
            ex = (ex + e2.float().sigmoid().flip(1)) / 2
    return prob.cpu().numpy(), ex.cpu().numpy()

def decode(prob, exist, h_samples, cfg):
    lanes = []
    for c in np.argsort(-exist):                     # most confident lane first
        if exist[c] < cfg["exist_thr"] or len(lanes) == 5:
            continue
        pm = cv2.GaussianBlur(prob[c + 1], (9, 9), 0)
        xs, ys, idx = [], [], []
        for i, y in enumerate(h_samples):
            ny = int(round((y - CROP_TOP) * IMG_H / (ORIG_H - CROP_TOP)))
            if ny < 0:
                continue
            row = pm[min(ny, IMG_H - 1)]
            j = int(row.argmax())
            if row[j] < cfg["point_thr"]:
                continue
            lo, hi = max(0, j - 6), min(IMG_W, j + 7)
            sub = (row[lo:hi] * np.arange(lo, hi)).sum() / row[lo:hi].sum()   # sub-pixel x
            xs.append(sub * ORIG_W / IMG_W); ys.append(y); idx.append(i)
        if len(xs) < 5:
            continue
        lane = [-2] * len(h_samples)
        if cfg["degree"]:
            coef = np.polyfit(ys, xs, cfg["degree"])
            for i in range(min(idx), max(idx) + 1):
                x = float(np.polyval(coef, h_samples[i]))
                if 0 <= x < ORIG_W:
                    lane[i] = x
        else:
            for i, x in zip(idx, xs):
                lane[i] = float(x)
        lanes.append(lane)
    return lanes


# ## 7. The TuSimple metric
# This follows the official TuSimple evaluation script:
#
# - A predicted point is correct if it is within **20 px** (adjusted for the lane angle) of the ground truth.
# - A lane is **matched** if at least **85%** of its points are correct.
# - FP = share of predicted lanes that are wrong. FN = share of real lanes that were missed.
#
# Then, as commonly reported in papers: Precision = 1 − FP, Recall = 1 − FN, **F1 = 2PR / (P + R)**.


# %% Cell 8
def score_image(pred, gt, h_samples):
    if len(gt) + 2 < len(pred):
        return 0.0, 0.0, 1.0
    ys = np.array(h_samples, float)
    accs, fn = [], 0
    for g in gt:
        g = np.array(g, float)
        v = g >= 0
        k = np.polyfit(ys[v], g[v], 1)[0] if v.sum() > 1 else 0.0
        thr = 20 / np.cos(np.arctan(k))
        g2 = np.where(v, g, -100)
        best = 0.0
        for p in pred:
            p = np.array(p, float)
            p = np.where(p >= 0, p, -100)
            best = max(best, float((np.abs(p - g2) < thr).mean()))
        fn += best < 0.85
        accs.append(best)
    fp = len(pred) - (len(gt) - fn)
    total = sum(accs)
    if len(gt) > 4:
        total -= min(accs)
        if fn > 0:
            fn -= 1
    denom = max(min(4.0, len(gt)), 1.0)
    return total / denom, (fp / len(pred) if pred else 0.0), fn / denom

def summarize(scores):
    acc, fp, fn = np.mean(scores, axis=0)
    p, r = 1 - fp, 1 - fn
    return {"F1": float(2 * p * r / max(p + r, 1e-9)), "Accuracy": float(acc), "FP": float(fp), "FN": float(fn)}

DEFAULT_CFG = {"exist_thr": 0.5, "point_thr": 0.3, "degree": 3}

def evaluate(model, records, cfg=DEFAULT_CFG, tta=False, return_preds=False):
    model.eval()
    loader = DataLoader(TuSimpleDataset(records), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    scores, preds, i = [], [], 0
    for x, _, _ in loader:
        probs, exists = predict(model, x.to(device), tta)
        for prob, ex in zip(probs, exists):
            r = records[i]; i += 1
            lanes = decode(prob, ex, r["h_samples"], cfg)
            scores.append(score_image(lanes, r["lanes"], r["h_samples"]))
            preds.append({"raw_file": r["raw_file"], "lanes": lanes, "h_samples": r["h_samples"]})
    result = summarize(scores)
    return (result, preds) if return_preds else result

# sanity check: the ground truth scored against itself must give F1 = 1
r0 = val_records[0]
gt0 = [l for l in r0["lanes"] if any(x >= 0 for x in l)]
assert summarize([score_image(gt0, gt0, r0["h_samples"])])["F1"] > 0.999


# ## 8. Training
# - **AdamW** optimizer (a smaller backbone learning rate is used only with pretrained VGG16).
# - **Warm-up + polynomial decay** of the learning rate.
# - **Mixed precision** and **gradient clipping**.
# - **EMA** (a moving average of the weights), which is usually more stable than the last weights.
# - The best model is chosen by **validation F1**, and training **resumes** if the session stops.


# %% Cell 9
backbone_params = list(model.backbone.parameters())
ids = {id(p) for p in backbone_params}
head_params = [p for p in model.parameters() if id(p) not in ids]
optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": LR_BACKBONE},
                               {"params": head_params, "lr": LR_HEAD}], weight_decay=1e-4)
total_iters = EPOCHS * len(train_loader)
warmup = min(500, total_iters // 10 + 1)

def lr_lambda(it):
    if it < warmup:
        return (it + 1) / warmup
    return max(1 - (it - warmup) / max(total_iters - warmup, 1), 0) ** 0.9

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = torch.amp.GradScaler(device.type, enabled=AMP)
ema = copy.deepcopy(model).eval()

@torch.no_grad()
def update_ema(step):
    decay = min(0.998, (1 + step) / (10 + step))
    for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(decay).add_(m, alpha=1 - decay)
        else:
            e.copy_(m)

best_path = os.path.join(WORK_DIR, f"scnn_{BACKBONE}_best.pth")
last_path = os.path.join(WORK_DIR, f"scnn_{BACKBONE}_last.pth")
history, best_f1, start, step = [], -1.0, 1, 0
if os.path.exists(last_path) and not SMOKE:
    ck = torch.load(last_path, map_location=device)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    optimizer.load_state_dict(ck["opt"]); scheduler.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    history, best_f1, start, step = ck["history"], ck["best_f1"], ck["epoch"] + 1, ck["step"]
    print("Resuming after epoch", ck["epoch"])

for epoch in range(start, EPOCHS + 1):
    model.train(); t0, running = time.time(), 0.0
    for x, mask, exist_gt in train_loader:
        x, mask, exist_gt = x.to(device), mask.to(device), exist_gt.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=AMP):
            seg, exist = model(x)
        loss = total_loss(seg, exist, mask, exist_gt)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        if scaler.get_scale() >= old_scale:      # the optimizer really stepped
            scheduler.step()
        step += 1; update_ema(step)
        running += loss.item()

    val = evaluate(ema, val_records)
    history.append({"epoch": epoch, "loss": running / len(train_loader), **val})
    print(f"epoch {epoch:02d}/{EPOCHS} | loss {history[-1]['loss']:.4f} | val F1 {val['F1']:.4f} "
          f"| acc {val['Accuracy']:.4f} | FP {val['FP']:.4f} | FN {val['FN']:.4f} | {time.time() - t0:.0f}s")
    if val["F1"] > best_f1:
        best_f1 = val["F1"]
        torch.save({"model": ema.state_dict(), "epoch": epoch, "val": val}, best_path)
        print("   saved new best model")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": optimizer.state_dict(),
                "sched": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
                "best_f1": best_f1, "epoch": epoch, "step": step}, last_path)

pd.DataFrame(history).to_csv(os.path.join(WORK_DIR, "history.csv"), index=False)


# %% Cell 10
h = pd.DataFrame(history)
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
ax[0].plot(h.epoch, h.loss); ax[0].set_title("Training loss")
ax[1].plot(h.epoch, h.F1, label="F1"); ax[1].plot(h.epoch, h.Accuracy, label="Accuracy")
ax[1].axhline(0.90, color="red", ls="--", label="target 90%"); ax[1].set_title("Validation"); ax[1].legend()
ax[2].plot(h.epoch, h.FP, label="FP"); ax[2].plot(h.epoch, h.FN, label="FN"); ax[2].set_title("Errors"); ax[2].legend()
plt.show()


# ## 9. Tune the post-processing (validation set only)
# This often adds F1 without retraining. We never tune on the test set, because that would make the test result unfair.


# %% Cell 11
model.load_state_dict(torch.load(best_path, map_location=device)["model"])
model.eval()

# run the network once, store probabilities as uint8 to save memory
cache = []
for i in range(0, len(val_records), BATCH_SIZE):
    batch = torch.stack([to_tensor(read_image(r["path"])) for r in val_records[i:i + BATCH_SIZE]])
    probs, exists = predict(model, batch.to(device), tta=True)
    cache += [((p * 255).round().astype(np.uint8), e) for p, e in zip(probs, exists)]

results = []
grid = [{"exist_thr": e, "point_thr": p, "degree": d}
        for e in ([0.5] if SMOKE else [0.3, 0.4, 0.5, 0.6, 0.7])
        for p in ([0.3] if SMOKE else [0.15, 0.25, 0.35, 0.5])
        for d in ([3] if SMOKE else [0, 2, 3])]
for cfg in grid:
    scores = [score_image(decode(p.astype(np.float32) / 255, e, r["h_samples"], cfg), r["lanes"], r["h_samples"])
              for (p, e), r in zip(cache, val_records)]
    results.append({**cfg, **summarize(scores)})

table = pd.DataFrame(results).sort_values("F1", ascending=False)
print(table.head(10).to_string(index=False))
top = table.iloc[0]
BEST_CFG = {"exist_thr": float(top.exist_thr), "point_thr": float(top.point_thr), "degree": int(top.degree)}
print("Best settings:", BEST_CFG)


# ## 10. Final result on the test set


# %% Cell 12
test_result, test_preds = evaluate(model, test_records, BEST_CFG, tta=True, return_preds=True)
print("-" * 10)
for k, v in test_result.items():
    print(f"Test {k:9s}: {v * 100:.2f}%")
print("-" * 10)

with open(os.path.join(WORK_DIR, "test_predictions.json"), "w") as f:
    f.writelines(json.dumps(p) + "\n" for p in test_preds)
with open(os.path.join(WORK_DIR, "test_result.json"), "w") as f:
    json.dump({**test_result, "settings": BEST_CFG}, f, indent=2)


# ## 11. Visual results (green = ground truth, red = prediction)


# %% Cell 13
idx = random.sample(range(len(test_records)), min(6, len(test_records)))
fig, axes = plt.subplots(len(idx), 1, figsize=(10, 5.5 * len(idx)), squeeze=False)
for ax, i in zip(axes[:, 0], idx):
    r = test_records[i]
    img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
    for lanes, color in ((r["lanes"], (0, 255, 0)), (test_preds[i]["lanes"], (255, 0, 0))):
        for lane in lanes:
            pts = [(int(x), int(y)) for x, y in zip(lane, r["h_samples"]) if x >= 0]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, color, 4)
    ax.imshow(img); ax.axis("off"); ax.set_title(r["raw_file"])
plt.tight_layout(); plt.show()
