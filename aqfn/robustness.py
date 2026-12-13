"""Test-time image corruptions (applied to PIL images before normalisation)."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SEVERITIES = (1, 2, 3)
PARAMS = {
    "gaussian_noise": (0.04, 0.08, 0.12),   # std on [0,1] scale
    "blur": (1.0, 2.0, 3.0),                 # Gaussian radius in px (at native size)
    "contrast": (0.75, 0.5, 0.3),            # contrast factor
    "intensity_shift": (0.08, 0.16, 0.24),   # additive shift on [0,1] scale
}


class Corruption:
    def __init__(self, kind: str, severity: int, seed: int = 0):
        if kind not in PARAMS:
            raise ValueError(kind)
        self.kind, self.severity = kind, severity
        self.v = PARAMS[kind][severity - 1]
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.kind == "blur":
            return img.filter(ImageFilter.GaussianBlur(self.v))
        if self.kind == "contrast":
            return ImageEnhance.Contrast(img).enhance(self.v)
        a = np.asarray(img, dtype=np.float32) / 255.0
        if self.kind == "gaussian_noise":
            a = a + self.rng.normal(0, self.v, a.shape).astype(np.float32)
        else:
            a = a + self.v
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
