"""
dataset.py
----------
Dataset helpers:
  - collect image / label pairs
  - stratified split
  - build the folder layouts for YOLO and EfficientNet
"""

import random
import shutil
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# ── Sabitler ─────────────────────────────────────────────────────────────────

CLASS_NAMES = [
    "Aircraft Carrier", "Bulkers", "Car Carrier",
    "Container Ship",   "Cruise", "DDG",
    "Recreational",     "Sailboat", "Submarine", "Tug"
]
NUM_CLASSES = len(CLASS_NAMES)


# ── Veri Toplama ──────────────────────────────────────────────────────────────

def _find_label(img_p: Path) -> Path:
    """
    Finds the .txt label of an image. Supports the two common layouts:
      1. label next to the image  (image.jpg + image.txt)
      2. YOLOv5/Roboflow layout: .../images/x.jpg → .../labels/x.txt
    Returns None if no label is found.
    """
    lbl_p = img_p.with_suffix(".txt")
    if lbl_p.exists():
        return lbl_p
    parts = list(img_p.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        cand = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        if cand.exists():
            return cand
    return None


def collect_image_label_pairs(
    data_root: Path,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
) -> Tuple[List[Path], List[Path]]:
    """
    Returns every image / label pair under the root directory.
    Images without a .txt label are skipped.
    """
    image_paths, label_paths = [], []
    for ext in extensions:
        for img_p in sorted(data_root.rglob(f"*{ext}")):
            lbl_p = _find_label(img_p)
            if lbl_p is not None:
                image_paths.append(img_p)
                label_paths.append(lbl_p)
    if not image_paths:
        raise FileNotFoundError(
            f"'{data_root}' no image/label pairs found under it. "
            "Check the dataset path and folder layout."
        )
    return image_paths, label_paths


def get_class_counts(label_paths: List[Path]) -> Dict[int, int]:
    """Returns the number of images per class."""
    counts = {i: 0 for i in range(NUM_CLASSES)}
    for lbl_p in label_paths:
        with open(lbl_p) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    if cls_id < NUM_CLASSES:
                        counts[cls_id] += 1
    return counts


# ── Splitting ────────────────────────────────────────────────────────────────

def stratified_split(
    image_paths: List[Path],
    label_paths: List[Path],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42
) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Stratified train / validation / test split (class proportions preserved).
    Returns: {'train': [...], 'val': [...], 'test': [...]}
    """
    random.seed(seed)

    # Group by class (the first annotation line gives the image class)
    class_buckets: Dict[int, List[Tuple[Path, Path]]] = {i: [] for i in range(NUM_CLASSES)}
    unclassified: List[Tuple[Path, Path]] = []

    for img_p, lbl_p in zip(image_paths, label_paths):
        with open(lbl_p) as f:
            lines = [l.strip() for l in f if l.strip()]
        if lines:
            cls_id = int(lines[0].split()[0])
            if cls_id < NUM_CLASSES:
                class_buckets[cls_id].append((img_p, lbl_p))
                continue
        unclassified.append((img_p, lbl_p))

    splits: Dict[str, List] = {"train": [], "val": [], "test": []}

    for bucket in class_buckets.values():
        random.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
        splits["train"].extend(bucket[:n_train])
        splits["val"].extend(bucket[n_train:n_train + n_val])
        splits["test"].extend(bucket[n_train + n_val:])

    # Images without a class go to the training set
    splits["train"].extend(unclassified)

    for key in splits:
        random.shuffle(splits[key])

    print(f"Split done → "
          f"Train: {len(splits['train'])} | "
          f"Val: {len(splits['val'])} | "
          f"Test: {len(splits['test'])}")
    return splits


# ── YOLO folder layout ────────────────────────────────────────────────────────

def build_yolo_splits(
    splits: Dict[str, List[Tuple[Path, Path]]],
    out_dir: Path
) -> Path:
    """
    Builds the folder layout for YOLOv11 training:
    out_dir/
      train/images/  train/labels/
      val/images/    val/labels/
      test/images/   test/labels/
      ships.yaml
    """
    for split_name, pairs in splits.items():
        img_dir = out_dir / split_name / "images"
        lbl_dir = out_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in pairs:
            shutil.copy(img_p, img_dir / img_p.name)
            shutil.copy(lbl_p, lbl_dir / lbl_p.name)
        print(f"  [YOLO] {split_name}: {len(pairs)} images copied")

    yaml_content = (
        f"path: {out_dir}\n"
        f"train: train/images\n"
        f"val:   val/images\n"
        f"test:  test/images\n\n"
        f"nc: {NUM_CLASSES}\n"
        f"names: {CLASS_NAMES}\n"
    )
    yaml_path = out_dir / "ships.yaml"
    yaml_path.write_text(yaml_content)
    print(f"  YAML kaydedildi: {yaml_path}")
    return yaml_path


# ── EfficientNet folder layout ────────────────────────────────────────────────

def build_effnet_splits(
    splits: Dict[str, List[Tuple[Path, Path]]],
    out_dir: Path
) -> None:
    """
    ImageFolder-compatible layout for EfficientNet:
    out_dir/
      train/<class_name>/
      val/<class_name>/
      test/<class_name>/
    """
    for split_name, pairs in splits.items():
        for img_p, lbl_p in pairs:
            with open(lbl_p) as f:
                lines = [l.strip() for l in f if l.strip()]
            if not lines:
                continue
            cls_id   = int(lines[0].split()[0])
            cls_name = CLASS_NAMES[cls_id].replace(" ", "_")
            cls_dir  = out_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(img_p, cls_dir / img_p.name)
        print(f"  [EfficientNet] {split_name}: done")


# ── PyTorch Dataset ────────────────────────────────────────────────────

class ShipDataset(Dataset):
    """
    Minimal ship-image dataset.
    Takes (img_path, label) pairs directly instead of an ImageFolder.
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        transform: T.Compose
    ):
        self.pairs     = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_p, lbl_p = self.pairs[idx]
        image = Image.open(img_p).convert("RGB")
        if self.transform:
            image = self.transform(image)

        with open(lbl_p) as f:
            lines = [l.strip() for l in f if l.strip()]
        label = int(lines[0].split()[0]) if lines else 0
        return image, label
