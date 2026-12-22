"""Training, evaluation and checkpoint/resume for frozen-feature and end-to-end runs.

One run = (model name, fusion/quantum config, fraction, seed, mode). Each run
writes, under ``out_dir/<run_id>/``:

* ``config.json``     - everything needed to rebuild the run
* ``history.csv``     - per-epoch loss, validation metrics and diagnostics
* ``ckpt_last.pt``    - resume point (model, optimiser, scheduler, epoch, RNG)
* ``best.pt``         - weights at the best validation epoch
* ``val_preds.csv``   - per-image validation probabilities at the best epoch
* ``result.json``     - summary (finished runs are skipped on restart)

Test-set predictions are produced only by ``aqfn.evaluate`` in Stage 6, never here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import diagnostics as D
from .metrics import all_metrics
from .models.factory import BackboneModel, build_head, param_groups
from .models.heads import FusionConfig, count_trainable
from .models.quantum import QuantumConfig


@dataclass
class RunConfig:
    model: str = "aqfn"
    mode: str = "frozen"            # "frozen" | "end2end"
    fraction: float = 1.0
    seed: int = 0
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    quantum_lr: float | None = None  # None = same as lr
    weight_decay: float = 1e-3
    min_lr: float = 1e-6
    class_weights: bool = True
    mlp_hidden: int = 64
    fusion: dict = field(default_factory=lambda: FusionConfig().to_dict())
    plain_quantum: dict | None = None
    log_every_epoch_diagnostics: bool = True
    patience: int | None = None      # early stopping on val macro-F1 (Stage 5b); None = off

    def fusion_cfg(self) -> FusionConfig:
        f = dict(self.fusion)
        q = QuantumConfig(**f.pop("quantum"))
        return FusionConfig(quantum=q, **f)

    def run_id(self) -> str:
        d = asdict(self)
        if d.get("patience") is None:  # keep run ids of earlier stages unchanged
            d.pop("patience", None)
        h = hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]
        return f"{self.model}__{self.mode}__f{int(round(self.fraction * 100)):03d}__s{self.seed}__{h}"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_model(cfg: RunConfig) -> nn.Module:
    pq = QuantumConfig(**cfg.plain_quantum) if cfg.plain_quantum else None
    head = build_head(cfg.model, cfg.fusion_cfg(), mlp_hidden=cfg.mlp_hidden, plain_q=pq)
    return BackboneModel(head) if cfg.mode == "end2end" else head


def _class_weights(labels, k=4):
    counts = np.bincount(labels, minlength=k).astype(float)
    w = counts.sum() / (k * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device, collect_parts=False):
    model.eval()
    probs, ys, idxs, parts_acc = [], [], [], {}
    for batch in loader:
        x, y = batch[0].to(device), batch[1]
        idx = batch[2] if len(batch) > 2 else torch.arange(len(y))
        logits, parts = model(x, return_parts=True)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        ys.append(y.cpu())
        idxs.append(idx.cpu())
        if collect_parts:
            for k, v in parts.items():
                parts_acc.setdefault(k, []).append(v.detach().float().cpu())
    out = (torch.cat(probs).numpy(), torch.cat(ys).numpy(), torch.cat(idxs).numpy())
    if collect_parts:
        return out + ({k: torch.cat(v) for k, v in parts_acc.items()},)
    return out


def _epoch_diagnostics(model, val_parts, val_y):
    d = {}
    head = getattr(model, "head", model)
    z = val_parts.get("z")
    if z is not None and hasattr(head, "cfg") and getattr(head.cfg, "quantum", None) is not None:
        if head.cfg.quantum.angle_map == "pi_sigmoid":
            d["sigmoid_saturation"] = D.sigmoid_saturation(z)
    if "g" in val_parts:
        d.update(D.gate_stats(val_parts["g"], torch.as_tensor(val_y)))
    if "q" in val_parts and "c" in val_parts:
        d["cka_q_c"] = D.linear_cka(val_parts["q"].numpy(), val_parts["c"].numpy())
    return d


def train_run(cfg: RunConfig, train_ds, val_ds, out_dir: str, device=None, num_workers=2,
              train_eval_ds=None):
    """train_ds / val_ds: datasets yielding (x, y, idx). For frozen mode x is a 1280-d feature."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rdir = os.path.join(out_dir, cfg.run_id())
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "result.json")):
        with open(os.path.join(rdir, "result.json")) as fh:
            return json.load(fh)
    seed_everything(cfg.seed)
    model = build_model(cfg).to(device)
    n_params = count_trainable(model)
    with open(os.path.join(rdir, "config.json"), "w") as fh:
        json.dump({**asdict(cfg), "run_id": cfg.run_id(), "trainable_params": n_params,
                   "match_error": getattr(getattr(model, "head", model), "match_error", None)}, fh, indent=2,
                  default=str)

    g = torch.Generator().manual_seed(cfg.seed)
    tl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g,
                    num_workers=num_workers if cfg.mode == "end2end" else 0, drop_last=False)
    vl = DataLoader(val_ds, batch_size=256 if cfg.mode == "frozen" else 64, shuffle=False,
                    num_workers=num_workers if cfg.mode == "end2end" else 0)

    labels = np.array([int(train_ds[i][1]) for i in range(len(train_ds))]) if cfg.mode == "frozen" \
        else np.array(getattr(train_ds, "labels", [train_ds[i][1] for i in range(len(train_ds))]))
    crit = nn.CrossEntropyLoss(weight=_class_weights(labels).to(device) if cfg.class_weights else None)
    opt = torch.optim.AdamW(param_groups(model, cfg.lr, cfg.quantum_lr, cfg.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.min_lr)

    start_epoch, best = 0, {"val_macro_f1": -1.0, "epoch": -1}
    ck = os.path.join(rdir, "ckpt_last.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start_epoch, best = s["epoch"] + 1, s["best"]
        torch.set_rng_state(s["rng_torch"]); np.random.set_state(s["rng_np"]); random.setstate(s["rng_py"])
        g.set_state(s["rng_loader"])

    hist_path = os.path.join(rdir, "history.csv")
    stopped_early = None
    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        tot, n, gstats = 0.0, 0, []
        for x, y, _ in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            gstats.append(D.grad_stats(model))
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        probs, yv, _, parts = predict(model, vl, device, collect_parts=True)
        m = all_metrics(probs, yv)
        row = {"epoch": epoch + 1, "train_loss": tot / n, "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"],
               "val_nll": m["nll"], "val_ece": m["ece"], "val_mean_max_prob": m["mean_max_prob"],
               "lr": opt.param_groups[0]["lr"]}
        for k in gstats[0] if gstats else []:
            row[k] = float(np.mean([s.get(k, np.nan) for s in gstats]))
        if cfg.log_every_epoch_diagnostics:
            row.update(_epoch_diagnostics(model, parts, yv))
        new = not os.path.exists(hist_path)
        with open(hist_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if m["macro_f1"] > best["val_macro_f1"]:
            best = {"val_macro_f1": m["macro_f1"], "val_nll": m["nll"], "val_acc": m["accuracy"], "epoch": epoch + 1}
            torch.save(model.state_dict(), os.path.join(rdir, "best.pt"))
            _write_preds(os.path.join(rdir, "val_preds.csv"), probs, yv)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "rng_torch": torch.get_rng_state(),
                    "rng_np": np.random.get_state(), "rng_py": random.getstate(),
                    "rng_loader": g.get_state()}, ck)
        if cfg.patience is not None and (epoch + 1) - best["epoch"] >= cfg.patience:
            stopped_early = epoch + 1
            break

    result = {"run_id": cfg.run_id(), **asdict(cfg), "trainable_params": n_params,
              "train_seconds_this_session": time.time() - t0, "n_train": len(train_ds), "n_val": len(val_ds),
              "stopped_early_at": stopped_early,
              **{f"best_{k}": v for k, v in best.items()}}
    with open(os.path.join(rdir, "result.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    os.remove(ck)
    return result


def _write_preds(path, probs, y):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "true", "pred"] + [f"p{i}" for i in range(probs.shape[1])])
        for i, (p, t) in enumerate(zip(probs, y)):
            w.writerow([i, int(t), int(p.argmax())] + [f"{v:.6f}" for v in p])


def feature_dataset(feats: torch.Tensor, labels, indices=None) -> TensorDataset:
    """Frozen-feature dataset yielding (feature, label, original index)."""
    labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    idx = torch.arange(len(labels)) if indices is None else torch.as_tensor(np.asarray(indices))
    return TensorDataset(feats[idx], labels[idx], idx)
