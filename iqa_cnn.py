"""
Perceptual Image Quality Assessment (IQA) with a CNN
====================================================
Trains a convolutional neural network to score the perceptual quality of an image
and identify the dominant distortion (clean / JPEG compression / blur / noise).

This mirrors the real problem at an imaging company: automatically judging how good
an image looks, instead of a human eyeballing every frame. It is a compact,
CPU-runnable version of "automated perceptual quality assessment."

Pipeline (the whole ML lifecycle, which is what the JD asks for):
    generate distorted dataset  ->  Dataset/DataLoader  ->  CNN
      ->  train loop  ->  evaluate (accuracy + per-class report + confusion matrix)

How it works
------------
Real IQA datasets (LIVE, TID2013, KADID-10k) take clean reference images and apply
controlled distortions at known severities, then collect human quality scores. We do
a lightweight version: take clean images, apply JPEG compression / Gaussian blur /
Gaussian noise at random severities, and label each by (a) distortion type and
(b) a quality band derived from the severity. The CNN learns to predict both.

Run it
------
    pip install torch torchvision numpy pillow scikit-learn matplotlib
    # Point --data at any folder of images (jpg/png). A few hundred is enough for a demo.
    # No labels needed — distortions and labels are generated automatically.
    python iqa_cnn.py --data ./images --epochs 8

    # No images handy? Generate synthetic gradient/texture patches to prove it runs:
    python iqa_cnn.py --demo --epochs 5

Requirements: torch, torchvision, numpy, pillow, scikit-learn, matplotlib
"""

from __future__ import annotations
import argparse
import io
import os
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DISTORTIONS = ["clean", "jpeg", "blur", "noise"]      # what the model classifies
IMG_SIZE = 128
QUALITY_BANDS = 3                                       # 0 = poor, 1 = fair, 2 = good


@dataclass
class Config:
    img_size: int = IMG_SIZE
    batch_size: int = 32
    epochs: int = 8
    lr: float = 1e-3
    seed: int = 42
    val_split: float = 0.2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Distortion functions — the "perceptual" core. Each returns a distorted PIL
# image plus a quality band (higher severity => lower quality band).
# ---------------------------------------------------------------------------
def apply_jpeg(img: Image.Image) -> tuple[Image.Image, int]:
    quality = random.choice([5, 10, 20, 40, 70])       # JPEG quality factor
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    band = 0 if quality <= 10 else 1 if quality <= 40 else 2
    return out, band


def apply_blur(img: Image.Image) -> tuple[Image.Image, int]:
    radius = random.choice([1, 2, 3, 4, 6])
    out = img.filter(ImageFilter.GaussianBlur(radius=radius))
    band = 0 if radius >= 4 else 1 if radius >= 2 else 2
    return out, band


def apply_noise(img: Image.Image) -> tuple[Image.Image, int]:
    arr = np.asarray(img).astype(np.float32)
    sigma = random.choice([10, 20, 35, 50, 70])
    noisy = arr + np.random.normal(0, sigma, arr.shape)
    out = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    band = 0 if sigma >= 50 else 1 if sigma >= 20 else 2
    return out, band


def distort(img: Image.Image) -> tuple[Image.Image, int, int]:
    """Randomly choose a distortion (or leave clean). Returns (image, dist_label, quality_band)."""
    choice = random.randint(0, len(DISTORTIONS) - 1)
    if choice == 0:                                    # clean
        return img, 0, QUALITY_BANDS - 1               # clean == best quality band
    if DISTORTIONS[choice] == "jpeg":
        out, band = apply_jpeg(img)
    elif DISTORTIONS[choice] == "blur":
        out, band = apply_blur(img)
    else:
        out, band = apply_noise(img)
    return out, choice, band


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class IQADataset(Dataset):
    """Loads clean images, applies a random distortion on the fly, and returns the
    distorted tensor with two labels: distortion type and quality band."""

    def __init__(self, paths: list[str], img_size: int, samples_per_image: int = 4):
        # Repeat each source image a few times so every epoch sees varied distortions.
        self.paths = paths * samples_per_image
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB").resize((self.img_size, self.img_size))
        dimg, dist_label, quality_band = distort(img)
        tensor = torch.from_numpy(np.asarray(dimg).astype(np.float32) / 255.0).permute(2, 0, 1)
        return tensor, dist_label, quality_band


# ---------------------------------------------------------------------------
# Model — a compact CNN with two heads (multi-task: distortion + quality)
# ---------------------------------------------------------------------------
class IQANet(nn.Module):
    def __init__(self, img_size: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),                    # global pooling -> size-agnostic
        )
        self.dropout = nn.Dropout(0.3)
        self.dist_head = nn.Linear(128, len(DISTORTIONS))   # what kind of distortion
        self.quality_head = nn.Linear(128, QUALITY_BANDS)   # how good it looks

    def forward(self, x):
        z = self.features(x).flatten(1)
        z = self.dropout(z)
        return self.dist_head(z), self.quality_head(z)


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------
def evaluate(model, loader, device):
    model.eval()
    dist_true, dist_pred, q_true, q_pred = [], [], [], []
    with torch.no_grad():
        for x, dl, ql in loader:
            x = x.to(device)
            dist_logits, q_logits = model(x)
            dist_pred += dist_logits.argmax(1).cpu().tolist()
            q_pred += q_logits.argmax(1).cpu().tolist()
            dist_true += dl.tolist()
            q_true += ql.tolist()
    dist_acc = float(np.mean(np.array(dist_true) == np.array(dist_pred)))
    q_acc = float(np.mean(np.array(q_true) == np.array(q_pred)))
    return dist_acc, q_acc, (dist_true, dist_pred), (q_true, q_pred)


def train(cfg: Config, paths: list[str]):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | source images: {len(paths)}")

    random.shuffle(paths)
    n_val = max(1, int(len(paths) * cfg.val_split))
    val_paths, train_paths = paths[:n_val], paths[n_val:]

    train_loader = DataLoader(IQADataset(train_paths, cfg.img_size), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(IQADataset(val_paths, cfg.img_size), batch_size=cfg.batch_size)

    model = IQANet(cfg.img_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for x, dl, ql in train_loader:
            x, dl, ql = x.to(device), dl.to(device), ql.to(device)
            optimizer.zero_grad()
            dist_logits, q_logits = model(x)
            # multi-task loss: sum of the two cross-entropies
            loss = F.cross_entropy(dist_logits, dl) + F.cross_entropy(q_logits, ql)
            loss.backward()
            optimizer.step()
            total += loss.item()
        dist_acc, q_acc, _, _ = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:>2} | loss {total/len(train_loader):.3f} | "
              f"val distortion-acc {dist_acc:.3f} | val quality-acc {q_acc:.3f}")

    # Final report
    dist_acc, q_acc, (dt, dp), (qt, qp) = evaluate(model, val_loader, device)
    print("\n=== FINAL (validation) ===")
    print(f"Distortion accuracy: {dist_acc:.3f} | Quality-band accuracy: {q_acc:.3f}\n")
    print("Distortion-type report:")
    print(classification_report(dt, dp, target_names=DISTORTIONS, zero_division=0))
    print("Distortion confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(dt, dp))
    torch.save(model.state_dict(), "iqa_model.pt")
    print("\nSaved model to iqa_model.pt")
    return model


# ---------------------------------------------------------------------------
# Data sourcing
# ---------------------------------------------------------------------------
def list_images(folder: str) -> list[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(exts):
                out.append(os.path.join(root, f))
    return out


def make_demo_images(n: int = 120, size: int = IMG_SIZE) -> list[str]:
    """Generate synthetic textured patches so the pipeline runs with no dataset."""
    os.makedirs("_demo_images", exist_ok=True)
    paths = []
    for i in range(n):
        base = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        # add smooth gradients + shapes so images aren't pure noise
        gx = np.linspace(0, 255, size).astype(np.uint8)
        base[:, :, i % 3] = np.tile(gx, (size, 1))
        p = os.path.join("_demo_images", f"img_{i}.png")
        Image.fromarray(base).save(p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None, help="folder of clean images")
    ap.add_argument("--demo", action="store_true", help="use synthetic images")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs

    if args.data:
        paths = list_images(args.data)
        if not paths:
            print("No images found in --data; falling back to --demo.")
            paths = make_demo_images()
    else:
        if not args.demo:
            print("No --data given; running --demo synthetic images.")
        paths = make_demo_images()

    train(cfg, paths)


if __name__ == "__main__":
    main()
