"""Mechanistic measurements: gradients, saturation, gates, CKA, circuit metrics."""
from __future__ import annotations

import math

import numpy as np
import torch


# ----------------------------------------------------------------- gradients
def grad_stats(model, groups=("quantum", "classical")):
    """Per-group gradient L2 norm and per-parameter gradient variance after backward()."""
    head = getattr(model, "head", model)
    qids = {id(p) for p in (head.quantum_parameters() if hasattr(head, "quantum_parameters") else [])}
    out = {}
    for name in groups:
        gs = [p.grad.detach().flatten() for p in model.parameters()
              if p.grad is not None and ((id(p) in qids) == (name == "quantum"))]
        if gs:
            g = torch.cat(gs)
            out[f"grad_norm_{name}"] = float(g.norm())
            out[f"grad_var_{name}"] = float(g.var()) if g.numel() > 1 else 0.0
    return out


# ----------------------------------------------------------------- saturation
def sigmoid_saturation(z: torch.Tensor, thresh=3.0):
    """Fraction of pre-sigmoid inputs with |z| > thresh (sigmoid within 0.05 of 0 or 1)."""
    return float((z.detach().abs() > thresh).float().mean())


def angle_stats(angles: torch.Tensor):
    a = angles.detach()
    return {"angle_mean": float(a.mean()), "angle_std": float(a.std()),
            "angle_frac_near_0_or_pi": float(((a < 0.1) | ((math.pi - a).abs() < 0.1)).float().mean())}


def gate_stats(g: torch.Tensor, y: torch.Tensor | None = None):
    g = g.detach()
    out = {"gate_mean": float(g.mean()), "gate_frac_below_0.05": float((g < 0.05).float().mean()),
           "gate_frac_above_0.95": float((g > 0.95).float().mean())}
    if y is not None:
        for c in torch.unique(y).tolist():
            out[f"gate_mean_class{c}"] = float(g[y == c].mean())
    return out


# ----------------------------------------------------------------- CKA
def linear_cka(x, y):
    """Linear CKA (Kornblith et al., 2019) between representations (N, p) and (N, q)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    nx = np.linalg.norm(x.T @ x, "fro")
    ny = np.linalg.norm(y.T @ y, "fro")
    return float(hsic / (nx * ny)) if nx > 0 and ny > 0 else float("nan")


# ----------------------------------------------------------------- circuit metrics
def meyer_wallach(state: np.ndarray, n: int) -> float:
    """Meyer-Wallach entanglement Q of a pure n-qubit state vector (0 = product, 1 = max)."""
    psi = np.asarray(state).reshape([2] * n)
    tot = 0.0
    for k in range(n):
        rho = np.tensordot(psi, psi.conj(), axes=([i for i in range(n) if i != k],) * 2)
        tot += 1 - np.real(np.trace(rho @ rho))
    return float(2 * tot / n)


def expressibility_kl(fidelities: np.ndarray, n: int, bins=75) -> float:
    """Sim et al. (2019) expressibility: KL(P_circuit(F) || P_Haar(F)), lower = more expressive."""
    N = 2 ** n
    edges = np.linspace(0, 1, bins + 1)
    p, _ = np.histogram(fidelities, bins=edges)
    p = p / p.sum()
    haar = (1 - edges[:-1]) ** (N - 1) - (1 - edges[1:]) ** (N - 1)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / np.maximum(haar[m], 1e-300))))
