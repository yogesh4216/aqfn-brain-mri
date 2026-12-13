"""Image datasets (ImageFolder layout) for BRISC 2025 and external test sets.

All sets are mapped to one class order: 0 glioma, 1 meningioma, 2 no_tumor, 3 pituitary
(BRISC's alphabetical ImageFolder order, as in Study 1). Folder names of other
datasets are mapped with CLASS_ALIASES.
"""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ("glioma", "meningioma", "no_tumor", "pituitary")
CLASS_ALIASES = {
    "glioma": 0, "glioma_tumor": 0, "glioma tumor": 0,
    "meningioma": 1, "meningioma_tumor": 1, "meningioma tumor": 1,
    "no_tumor": 2, "notumor": 2, "no tumor": 2, "normal": 2, "no_tumour": 2, "healthy": 2,
    "pituitary": 3, "pituitary_tumor": 3, "pituitary tumor": 3,
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def class_of(folder: str) -> int:
    """Map a class folder name to the shared label order.

    Handles names such as "glioma", "Glioma_Tumor", "512Glioma", "No Tumor", "normal".
    """
    key = folder.strip().lower().replace("-", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    k = "".join(ch for ch in key if ch.isalpha())
    if k.startswith("no") and "tumo" in k or k in ("normal", "healthy", "notumor"):
        return 2
    if "glioma" in k:
        return 0
    if "mening" in k:
        return 1
    if "pituitar" in k:
        return 3
    raise KeyError(f"unknown class folder {folder!r}; add it to CLASS_ALIASES")


def scan_folder(root: str | os.PathLike):
    """Return sorted list of (path, label) for root/<class>/**/image."""
    root = Path(root)
    items = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        y = class_of(cdir.name)
        for f in sorted(cdir.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                items.append((str(f), y))
    if not items:
        raise FileNotFoundError(f"no images under {root}")
    return items


def eval_transform(size=224):
    return transforms.Compose([transforms.Resize((size, size)), transforms.Grayscale(3),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform(size=224):
    """Training-only augmentation (same as Study 1)."""
    return transforms.Compose([transforms.Resize((size, size)), transforms.Grayscale(3),
                               transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(15),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ImageList(Dataset):
    def __init__(self, items, transform=None, pre_transform=None):
        self.items = list(items)
        self.transform = transform or eval_transform()
        self.pre_transform = pre_transform  # e.g. a corruption applied to the PIL image

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.pre_transform is not None:
            img = self.pre_transform(img)
        return self.transform(img), y, i

    @property
    def labels(self):
        return [y for _, y in self.items]
