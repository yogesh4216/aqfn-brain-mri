"""Build any of the study's models by name, with explicit parameter matching."""
from __future__ import annotations

import copy

import torch.nn as nn
from torchvision import models as tvm

from .heads import (FEAT_DIM, FusionConfig, FusionHead, LinearHead, MLPHead, OriginalVQCHead,
                    count_trainable)
from .quantum import QuantumConfig

MODEL_NAMES = (
    "linear",              # 1
    "mlp",                 # 2
    "vqc_original",        # 3
    "matched_bottleneck",  # 4
    "sinusoidal",          # 5  sinusoidal branch, no residual
    "classical_fusion",    # 6  AQFN with sinusoidal branch in place of the circuit
    "aqfn_noscale",        # 7  AQFN with pi*sigmoid angles and no output scaling
    "aqfn_noresidual",     # 8  AQFN without residual path / gate
    "aqfn",                # 9
    # single-component ablations
    "aqfn_noreupload", "aqfn_noentangle", "aqfn_entangle", "aqfn_fixedgate", "aqfn_nooutscale",
    "vqc_plain",           # H1/H2 interventions: plain VQC head with configurable scaling
    "vqc_plain_bounded",   # plain VQC with the circuit replaced by a bounded Fourier surrogate
)


def _aqfn_cfg(base: FusionConfig, name: str) -> FusionConfig:
    c = copy.deepcopy(base)
    q = c.quantum
    if name == "aqfn":
        pass
    elif name == "aqfn_noscale":
        q.angle_map, q.output_scale = "pi_sigmoid", False
    elif name == "aqfn_noresidual":
        c.residual = False
    elif name == "aqfn_noreupload":
        if q.encoding == "reupload":
            q.encoding = "ry"
    elif name == "aqfn_noentangle":
        q.entanglement = "none"
    elif name == "aqfn_entangle":  # used when the selected circuit has no entanglement
        q.entanglement = "linear"
    elif name == "aqfn_fixedgate":
        c.fixed_gate = 0.5
    elif name == "aqfn_nooutscale":
        q.output_scale = False
    elif name == "classical_fusion":
        c.branch = "sinusoidal"
    elif name == "sinusoidal":
        c.branch, c.residual = "sinusoidal", False
    else:
        raise ValueError(name)
    return c


def matched_bottleneck(base: FusionConfig, num_classes=4, tol=0.02) -> FusionHead:
    """Model 4: f -> z(d) -> Linear(d, h') -> ReLU -> classes, no circuit, with h'
    chosen so trainable params match AQFN as closely as possible (target: within ``tol``).
    The achieved relative error is stored on ``match_error`` and must be reported."""
    target = count_trainable(FusionHead(base, num_classes))
    best, best_err = None, float("inf")
    for h in range(1, 2048):
        c = copy.deepcopy(base)
        c.branch, c.residual, c.hidden = "none", False, h
        m = FusionHead(c, num_classes)
        err = abs(count_trainable(m) - target) / target
        if err < best_err:
            best, best_err = m, err
        if count_trainable(m) > target:
            break
    best.match_error = best_err
    best.match_ok = best_err <= tol
    return best


def build_head(name: str, fusion: FusionConfig | None = None, num_classes=4, mlp_hidden=64,
               plain_q: QuantumConfig | None = None) -> nn.Module:
    fusion = fusion or FusionConfig()
    if name == "linear":
        return LinearHead(num_classes)
    if name == "mlp":
        return MLPHead(num_classes, hidden=mlp_hidden)
    if name == "vqc_original":
        return OriginalVQCHead(num_classes)
    if name == "matched_bottleneck":
        return matched_bottleneck(fusion, num_classes)
    if name in ("vqc_plain", "vqc_plain_bounded"):
        c = copy.deepcopy(fusion)
        c.residual = False
        if name == "vqc_plain_bounded":
            c.branch = "fourier_bounded"
        if plain_q is not None:
            c.quantum = plain_q
            c.d = plain_q.in_dim
        return FusionHead(c, num_classes)
    return FusionHead(_aqfn_cfg(fusion, name), num_classes)


class BackboneModel(nn.Module):
    """EfficientNet-B0 (ImageNet) + head, for end-to-end fine-tuning (Stage 5)."""

    def __init__(self, head: nn.Module, pretrained=True):
        super().__init__()
        import os
        if os.environ.get("AQFN_NO_PRETRAINED"):  # offline tests only
            pretrained = False
        w = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.cnn = tvm.efficientnet_b0(weights=w)
        self.cnn.classifier = nn.Identity()
        self.head = head

    def forward(self, x, return_parts=False):
        return self.head(self.cnn(x), return_parts=return_parts)


def param_groups(model: nn.Module, lr: float, quantum_lr: float | None, weight_decay: float):
    """Separate learning rate for circuit parameters (no weight decay on them)."""
    head = model.head if isinstance(model, BackboneModel) else model
    qparams = head.quantum_parameters() if hasattr(head, "quantum_parameters") else []
    qids = {id(p) for p in qparams}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in qids]
    groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay, "name": "classical"}]
    if qparams:
        groups.append({"params": qparams, "lr": quantum_lr or lr, "weight_decay": 0.0, "name": "quantum"})
    return groups
