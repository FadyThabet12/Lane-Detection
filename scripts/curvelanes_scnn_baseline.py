"""CurveLanes: simple CNN + SCNN baseline

Converted from notebooks/Tre1.ipynb.
"""


# %% Cell 1
import os, json, time, random, math, shutil, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__)
print("Device:", dev)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
else:
    print("WARNING: GPU is not enabled. Select a GPU accelerator in Kaggle settings.")

# Initial settings: safe starting point for a Kaggle GPU.
W, H = 512, 288
LINE_W = 5
TOL = 3
N_TRAIN = 2000
N_VAL = 500
EPOCHS = 10
BATCH = 4
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5
MAX_MIN = 0                 # 0 means no time limit
USE_AMP = (dev.type == "cuda")
HORIZONTAL_FLIP = True


# %% Cell 2
DATA_ROOT = Path("/kaggle/input/datasets/bnyadmohammed/curvelanes")

def find_dataset_root(preferred):
    if preferred.exists():
        return preferred
    base = Path("/kaggle/input")
    print("Configured path not found. Searching under", base)
    candidates = []
    if base.exists():
        for p in base.rglob("*.lines.json"):
            candidates.append(p.parent.parent if p.parent.name.lower() == "labels" else p.parent)
            if len(candidates) >= 1:
                break
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not find CurveLanes at {preferred}. "
        "Check the Kaggle Input panel and update DATA_ROOT."
    )

DATA_ROOT = find_dataset_root(DATA_ROOT)
print("Using DATA_ROOT:", DATA_ROOT)
print("Top-level entries:", [p.name for p in list(DATA_ROOT.iterdir())[:20]])

label_files = sorted(DATA_ROOT.rglob("*.lines.json"))
print("JSON annotation files:", len(label_files))
assert label_files, (
    "No *.lines.json files found. Inspect the dataset's annotation format "
    "and update the parser before training."
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
image_index = {}
for p in DATA_ROOT.rglob("*"):
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
        image_index.setdefault(p.stem, p)

pairs = []
missing_images = []
for lp in label_files:
    stem = lp.name[:-len(".lines.json")]
    ip = image_index.get(stem)
    if ip is None:
        missing_images.append(str(lp))
    else:
        pairs.append((ip, lp))

print("Matched image/annotation pairs:", len(pairs))
print("Annotations without matching image:", len(missing_images))
assert pairs, "No image/annotation pairs matched. Check folder names and file naming."

def split_name(path):
    parts = [x.lower() for x in path.parts]
    if "train" in parts:
        return "train"
    if "valid" in parts or "val" in parts or "validation" in parts:
        return "valid"
    if "test" in parts:
        return "test"
    return "unknown"

train_pairs = [p for p in pairs if split_name(p[1]) == "train"]
val_pairs = [p for p in pairs if split_name(p[1]) == "valid"]

if not train_pairs or not val_pairs:
    print("Official train/valid folders were not both detected; creating a deterministic 90/10 split.")
    shuffled = pairs.copy()
    random.Random(SEED).shuffle(shuffled)
    cut = max(1, int(0.9 * len(shuffled)))
    train_pairs, val_pairs = shuffled[:cut], shuffled[cut:]

random.shuffle(train_pairs)
random.shuffle(val_pairs)
train_pairs = train_pairs[:min(N_TRAIN, len(train_pairs))]
val_pairs = val_pairs[:min(N_VAL, len(val_pairs))]

print(f"Training pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)}")
print("Example image:", train_pairs[0][0])
print("Example annotation:", train_pairs[0][1])


# %% Cell 3
# Inspect one annotation before loading the full subset.
sample_annotation = json.loads(train_pairs[0][1].read_text(encoding="utf-8"))
print("Top-level annotation keys:", list(sample_annotation.keys()))
print("Number of annotated lanes:", len(sample_annotation.get("Lines", [])))
if sample_annotation.get("Lines"):
    print("First lane sample:", sample_annotation["Lines"][0][:3])

sample_img = Image.open(train_pairs[0][0]).convert("RGB")
plt.figure(figsize=(10, 5))
plt.imshow(sample_img)
plt.title("Sample CurveLanes image")
plt.axis("off")
plt.show()


# %% Cell 4
def load_pair(pair):
    image_path, label_path = pair
    image = Image.open(image_path).convert("RGB")
    original_w, original_h = image.size
    image = image.resize((W, H), Image.Resampling.BILINEAR)
    image = np.asarray(image)

    annotation = json.loads(label_path.read_text(encoding="utf-8"))
    if "Lines" not in annotation:
        raise ValueError(f"'Lines' key missing in annotation: {label_path}")

    mask = np.zeros((H, W), dtype=np.uint8)
    for lane in annotation["Lines"]:
        if not lane:
            continue
        points = []
        for point in lane:
            if isinstance(point, dict) and "x" in point and "y" in point:
                x = float(point["x"]) * W / original_w
                y = float(point["y"]) * H / original_h
                points.append([x, y])
        if len(points) >= 2:
            pts = np.round(points).astype(np.int32)
            cv2.polylines(mask, [pts], False, 1, LINE_W)
    return image, mask

def cache_pairs(items):
    images = np.empty((len(items), H, W, 3), dtype=np.uint8)
    masks = np.empty((len(items), H, W), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (im, ma) in enumerate(pool.map(load_pair, items)):
            images[i] = im
            masks[i] = ma
    return images, masks

start = time.time()
Xtr, Ytr = cache_pairs(train_pairs)
Xva, Yva = cache_pairs(val_pairs)
print("Train arrays:", Xtr.shape, Ytr.shape)
print("Valid arrays:", Xva.shape, Yva.shape)
print("Loading time (minutes):", round((time.time() - start) / 60, 2))
print("Train lane-pixel ratio:", round(float(Ytr.mean()), 5))
assert Ytr.max() == 1 and Yva.max() == 1
assert Ytr.sum() > 0 and Yva.sum() > 0, "Masks are empty. Verify the JSON parser and annotation coordinates."


# %% Cell 5
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(Xtr[i])
    ax.imshow(Ytr[i], cmap="autumn", alpha=0.65)
    ax.set_title(f"Training image {i}: lane mask overlay")
    ax.axis("off")
plt.tight_layout()
plt.show()


# %% Cell 6
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class SCNNBackbone(nn.Module):
    """Small CNN trained from scratch; no VGG/ResNet or pretrained weights."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(3, 32, stride=2),       # 1/2 resolution
            ConvBlock(32, 64, stride=2),      # 1/4 resolution
            ConvBlock(64, 128, stride=2),     # 1/8 resolution
            ConvBlock(128, 256, stride=1)
        )
    def forward(self, x):
        return self.layers(x)

class SCNNPass(nn.Module):
    """Four-direction spatial message passing over feature-map rows and columns."""
    def __init__(self, channels=128, kernel_size=9):
        super().__init__()
        k = kernel_size
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, (1, k), padding=(0, k // 2), bias=False),
            nn.Conv2d(channels, channels, (1, k), padding=(0, k // 2), bias=False),
            nn.Conv2d(channels, channels, (k, 1), padding=(k // 2, 0), bias=False),
            nn.Conv2d(channels, channels, (k, 1), padding=(k // 2, 0), bias=False)
        ])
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

class SCNNOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SCNNBackbone()
        self.neck = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.scnn = SCNNPass(128)
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(128, 1, 1))
    def forward(self, x):
        out = self.head(self.scnn(self.neck(self.backbone(x))))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

ARCHITECTURE = "SCNN_Only"
model = SCNNOnly().to(dev)
print("Architecture:", ARCHITECTURE)
print("Parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
with torch.no_grad():
    dummy = torch.zeros(1, 3, H, W, device=dev)
    print("Dummy output shape:", model(dummy).shape)


# %% Cell 7
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def make_batches(X, Y, batch_size, training=False):
    indices = np.random.permutation(len(X)) if training else np.arange(len(X))
    if training:
        indices = indices[:(len(indices) // batch_size) * batch_size]
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        xb = torch.from_numpy(X[ids]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        xb = (xb - MEAN) / STD
        yb = torch.from_numpy(Y[ids]).to(dev)[:, None].float()
        if training and HORIZONTAL_FLIP and random.random() < 0.5:
            xb, yb = xb.flip(3), yb.flip(3)
        yield xb, yb

def metric_counts(pred, target):
    dilate = lambda z: F.max_pool2d(z, 2 * TOL + 1, stride=1, padding=TOL)
    tp = (pred * target).sum()
    pred_count = pred.sum()
    target_count = target.sum()
    tolerant_tp_pred = (pred * dilate(target)).sum()
    tolerant_tp_target = (target * dilate(pred)).sum()
    return torch.stack([tp, pred_count, target_count, tolerant_tp_pred, tolerant_tp_target]).double()

def metrics_from_counts(c):
    tp, pred_count, target_count, tol_pred, tol_target = [float(v) for v in c]
    precision = tol_pred / max(pred_count, 1e-9)
    recall = tol_target / max(target_count, 1e-9)
    strict_f1 = 2 * tp / max(pred_count + target_count, 1e-9)
    tolerant_f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "strict_f1": strict_f1,
        "tolerant_f1": tolerant_f1,
        "precision": precision,
        "recall": recall,
        "iou": tp / max(pred_count + target_count - tp, 1e-9)
    }

def loss_fn(logits, target):
    positive_weight = torch.tensor(3.0, device=dev)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1 - (2 * intersection + 1) / (denominator + 1)
    return bce + dice.mean()

@torch.no_grad()
def evaluate(model, thresholds=(0.5,)):
    model.eval()
    totals = {t: torch.zeros(5, dtype=torch.float64, device=dev) for t in thresholds}
    for xb, yb in make_batches(Xva, Yva, BATCH, training=False):
        with torch.autocast(device_type=dev.type, enabled=USE_AMP):
            probs = torch.sigmoid(model(xb))
        probs = probs.float()
        for t in thresholds:
            totals[t] += metric_counts((probs >= t).float(), yb)
    return {t: metrics_from_counts(v) for t, v in totals.items()}


# %% Cell 8
if ARCHITECTURE == "SCNN_VGG16":
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": LR / 3})
    param_groups.append({"params": other_params, "lr": LR})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

steps_per_epoch = max(1, len(Xtr) // BATCH)
total_steps = max(1, EPOCHS * steps_per_epoch)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

history = {"train_loss": [], "val_strict_f1": [], "val_tolerant_f1": [], "val_iou": []}
best_val_f1 = -1.0
best_path = Path("/kaggle/working/best_model.pt")
start_training = time.time()
epochs_without_improvement = 0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    seen = 0
    for xb, yb in make_batches(Xtr, Ytr, BATCH, training=True):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, enabled=USE_AMP):
            logits = model(xb)
            loss = loss_fn(logits.float(), yb)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += float(loss.item())
        seen += 1

    val_result = evaluate(model, thresholds=(0.5,))[0.5]
    epoch_loss = running_loss / max(seen, 1)
    history["train_loss"].append(epoch_loss)
    history["val_strict_f1"].append(val_result["strict_f1"])
    history["val_tolerant_f1"].append(val_result["tolerant_f1"])
    history["val_iou"].append(val_result["iou"])

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | loss={epoch_loss:.4f} | "
        f"strict F1={val_result['strict_f1']:.4f} | "
        f"tolerant F1={val_result['tolerant_f1']:.4f} | IoU={val_result['iou']:.4f}"
    )

    if val_result["tolerant_f1"] > best_val_f1:
        best_val_f1 = val_result["tolerant_f1"]
        epochs_without_improvement = 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {"W": W, "H": H, "architecture": ARCHITECTURE},
            "best_val_tolerant_f1": best_val_f1
        }, best_path)
        print("  Saved best checkpoint:", best_path)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping.")
        break
    if MAX_MIN and (time.time() - start_training) / 60 > MAX_MIN:
        print("Time limit reached.")
        break

print("Training minutes:", round((time.time() - start_training) / 60, 2))
print("Best validation tolerant F1:", best_val_f1)


# %% Cell 9
checkpoint = torch.load(best_path, map_location=dev)
model.load_state_dict(checkpoint["model_state_dict"])

thresholds = (0.25, 0.35, 0.45, 0.50, 0.60, 0.70)
threshold_results = evaluate(model, thresholds=thresholds)
for threshold, result in threshold_results.items():
    print(
        f"threshold={threshold:.2f} | strict F1={result['strict_f1']:.4f} | "
        f"tolerant F1={result['tolerant_f1']:.4f} | "
        f"Precision={result['precision']:.4f} | Recall={result['recall']:.4f} | "
        f"IoU={result['iou']:.4f}"
    )

best_threshold = max(threshold_results, key=lambda t: threshold_results[t]["tolerant_f1"])
print("\nBest validation threshold:", best_threshold)
print("Best validation metrics:", threshold_results[best_threshold])


# %% Cell 10
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(history["train_loss"], marker="o")
axes[0].set_title("Training loss")
axes[0].set_xlabel("Epoch")
axes[0].grid(True)
axes[1].plot(history["val_tolerant_f1"], marker="o", label="Tolerant F1")
axes[1].plot(history["val_strict_f1"], marker="o", label="Strict F1")
axes[1].set_title("Validation F1")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.savefig("/kaggle/working/training_curves.png", dpi=140)
plt.show()

# Show predictions, targets, and overlays.
model.eval()
xb, yb = next(make_batches(Xva, Yva, min(4, len(Xva)), training=False))
with torch.no_grad():
    probabilities = torch.sigmoid(model(xb))
pred_masks = (probabilities >= best_threshold).float().cpu().numpy()[:, 0]
targets = yb.cpu().numpy()[:, 0]

mean_np = MEAN.cpu().numpy()[0]
std_np = STD.cpu().numpy()[0]
images = xb.cpu().numpy().transpose(0, 2, 3, 1) * std_np + mean_np
images = np.clip(images, 0, 1)

fig, axes = plt.subplots(len(images), 3, figsize=(14, 4 * len(images)))
if len(images) == 1:
    axes = np.expand_dims(axes, 0)
for i in range(len(images)):
    axes[i, 0].imshow(images[i]); axes[i, 0].set_title("Input image")
    axes[i, 1].imshow(targets[i], cmap="gray"); axes[i, 1].set_title("Ground-truth mask")
    axes[i, 2].imshow(images[i]); axes[i, 2].imshow(pred_masks[i], cmap="autumn", alpha=0.65); axes[i, 2].set_title("Prediction overlay")
    for ax in axes[i]: ax.axis("off")
plt.tight_layout()
plt.savefig("/kaggle/working/prediction_examples.png", dpi=140)
plt.show()


# %% Cell 11
import csv
results_path = Path("/kaggle/working/evaluation_results.csv")
with results_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["threshold", "strict_f1", "tolerant_f1", "precision", "recall", "iou"])
    for threshold, result in threshold_results.items():
        writer.writerow([threshold, result["strict_f1"], result["tolerant_f1"], result["precision"], result["recall"], result["iou"]])

torch.save({
    "model_state_dict": model.state_dict(),
    "best_threshold": best_threshold,
    "history": history,
    "architecture": ARCHITECTURE
}, "/kaggle/working/final_model_and_results.pt")

print("Saved files:")
for p in Path("/kaggle/working").glob("*"):
    print(p.name, f"({p.stat().st_size / 1e6:.1f} MB)")
