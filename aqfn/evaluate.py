"""Stage 6: evaluate trained runs on held-out test, external and corrupted sets.

Only this module touches test data. It loads ``best.pt`` from each run directory
and writes per-image predictions and metrics.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import all_metrics
from .train import RunConfig, build_model, predict


def load_run(run_dir, device):
    with open(os.path.join(run_dir, "config.json")) as fh:
        c = json.load(fh)
    keep = {k: v for k, v in c.items() if k in RunConfig.__dataclass_fields__}
    cfg = RunConfig(**keep)
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    return cfg, model.eval()


def evaluate_run(run_dir, eval_sets: dict, device=None, intervention=None):
    """eval_sets: name -> dataset yielding (x, y, idx). Writes preds_<name>.csv, metrics_<name>.json."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = load_run(run_dir, device)
    head = getattr(model, "head", model)
    if intervention:
        head.intervention = intervention
    tag = f"__{intervention}" if intervention else ""
    out = {}
    for name, ds in eval_sets.items():
        dl = DataLoader(ds, batch_size=256 if cfg.mode == "frozen" else 64, shuffle=False)
        probs, y, idx = predict(model, dl, device)
        with open(os.path.join(run_dir, f"preds_{name}{tag}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["idx", "true", "pred"] + [f"p{i}" for i in range(probs.shape[1])])
            for i, p, t in zip(idx, probs, y):
                w.writerow([int(i), int(t), int(p.argmax())] + [f"{v:.6f}" for v in p])
        m = all_metrics(probs, y)
        with open(os.path.join(run_dir, f"metrics_{name}{tag}.json"), "w") as fh:
            json.dump(m, fh, indent=2)
        out[name] = m
    return out
