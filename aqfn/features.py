"""Cache frozen EfficientNet-B0 (ImageNet) penultimate features for fast head screening."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from torchvision import models as tvm

from .data.datasets import ImageList, eval_transform


def backbone(device):
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
    m.classifier = torch.nn.Identity()
    return m.eval().to(device)


@torch.no_grad()
def extract(items, device=None, batch_size=128, num_workers=2, pre_transform=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = ImageList(items, eval_transform(), pre_transform=pre_transform)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    net = backbone(device)
    feats, ys = [], []
    for x, y, _ in dl:
        feats.append(net(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(feats), torch.cat(ys)
