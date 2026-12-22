"""Classification heads that sit on a 1280-d backbone feature.

Every head maps f (B, 1280) -> logits (B, C). Heads that use a bottleneck z
(B, d) expose it through ``forward(..., return_parts=True)`` so diagnostics can
read z, branch outputs and gate values.

Model numbers follow ANALYSIS_PLAN.md:
 1 linear, 2 mlp, 3 vqc_original, 4 matched_bottleneck, 5 sinusoidal,
 6 classical_fusion, 7 aqfn_noscale, 8 aqfn_noresidual, 9 aqfn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn

from .quantum import QuantumConfig, QuantumLayer, n_circuit_params

FEAT_DIM = 1280


class LinearHead(nn.Module):
    def __init__(self, num_classes=4, in_dim=FEAT_DIM):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, f, return_parts=False):
        out = self.fc(f)
        return (out, {}) if return_parts else out


class MLPHead(nn.Module):
    """Model 2: f -> hidden -> classes (standard classical head)."""

    def __init__(self, num_classes=4, hidden=64, in_dim=FEAT_DIM, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, f, return_parts=False):
        out = self.net(f)
        return (out, {}) if return_parts else out


class SinusoidalBranch(nn.Module):
    """Classical surrogate for a circuit: z (d) -> W2 sin(W1 z + b1) + b2 -> out_dim.

    A re-uploading circuit computes a trigonometric polynomial of its inputs
    (Schuld et al. 2021); this branch is a trained classical function of the
    same family. ``width`` is chosen to match a circuit's parameter count.
    """

    def __init__(self, in_dim, out_dim, width):
        super().__init__()
        self.l1 = nn.Linear(in_dim, width)
        self.l2 = nn.Linear(width, out_dim)

    def forward(self, z):
        return self.l2(torch.sin(self.l1(z)))

    @staticmethod
    def n_params(in_dim, out_dim, width):
        return in_dim * width + width + width * out_dim + out_dim


def sinusoidal_width_for(target_params, in_dim, out_dim):
    """Smallest width whose parameter count is closest to target_params."""
    best, best_err = 1, float("inf")
    for w in range(1, 4096):
        err = abs(SinusoidalBranch.n_params(in_dim, out_dim, w) - target_params)
        if err < best_err:
            best, best_err = w, err
        if SinusoidalBranch.n_params(in_dim, out_dim, w) > target_params:
            break
    return best


@dataclass
class FusionConfig:
    d: int = 4                      # bottleneck dimension
    hidden: int = 16                # fused feature width h
    gate_hidden: int = 16
    branch: str = "quantum"         # "quantum" | "sinusoidal" | "fourier_bounded" | "none"
    residual: bool = True           # classical residual path + gate
    fixed_gate: float | None = None  # e.g. 0.5 to replace the learned gate
    quantum: QuantumConfig = field(default_factory=QuantumConfig)

    def to_dict(self):
        d = asdict(self)
        return d



class BoundedFourierBranch(nn.Module):
    """Classical replacement for a product-state re-uploading circuit with the SAME input
    rescaling and the SAME output range.

    Input:  theta = pi * sigmoid(z)  (identical to the circuit's pi_sigmoid angle map)
    Output: q_i = tanh(c_i + sum_{k=1..L} a_ik cos(k theta_i) + b_ik sin(k theta_i))  in (-1, 1),
            optionally times a per-qubit output scale, as <Z_i> in the circuit.
    Without entanglement, qubit i of a re-uploading circuit with L uploads of the same
    feature computes a Fourier series of degree <= L in theta_i bounded in [-1, 1]; this
    branch has that function class with n*(2L+1) parameters (circuit: 3*n*L).
    Defined only for one feature per qubit (d <= n_qubits) and the pi_sigmoid angle map."""

    def __init__(self, qcfg: QuantumConfig):
        super().__init__()
        from .quantum import upload_plan
        per, k, plan = upload_plan(qcfg)
        if k != 1 or qcfg.angle_map != "pi_sigmoid" or qcfg.encoding == "multiaxis":
            raise ValueError("BoundedFourierBranch needs one feature per qubit and pi_sigmoid angles")
        self.d, self.n = qcfg.in_dim, qcfg.n_qubits
        self.L = sum(c is not None for c in plan)
        self.a = nn.Parameter(0.1 * torch.randn(self.n, self.L))
        self.b = nn.Parameter(0.1 * torch.randn(self.n, self.L))
        self.c = nn.Parameter(torch.zeros(self.n))
        self.out_w = nn.Parameter(torch.ones(self.n)) if qcfg.output_scale else None

    def forward(self, z):
        theta = math.pi * torch.sigmoid(z)
        if self.d < self.n:  # unused qubits get angle 0, as the circuit pads them
            theta = torch.nn.functional.pad(theta, (0, self.n - self.d))
        k = torch.arange(1, self.L + 1, device=z.device, dtype=z.dtype)
        kt = theta.unsqueeze(-1) * k                      # (B, n, L)
        s = (self.a * torch.cos(kt) + self.b * torch.sin(kt)).sum(-1) + self.c
        q = torch.tanh(s)
        return q * self.out_w if self.out_w is not None else q

class FusionHead(nn.Module):
    """AQFN and its controls.

    f -> z = W_p f  (d)
    branch: quantum circuit (n outputs) | sinusoidal surrogate (n outputs)
    q' = W_q branch(z)      (h)
    c  = W_c z              (h)            [if residual]
    g  = sigmoid(MLP(z))    (h)            [if residual; or fixed]
    u  = g * q' + (1-g) * c  | q' (no residual)
    logits = W_o u
    """

    def __init__(self, cfg: FusionConfig, num_classes=4, in_dim=FEAT_DIM):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d, cfg.hidden
        self.proj = nn.Linear(in_dim, d)
        qcfg = cfg.quantum
        if cfg.branch in ("quantum", "sinusoidal", "fourier_bounded"):
            if qcfg.in_dim != d:
                raise ValueError("quantum.in_dim must equal d")
            n_out = qcfg.n_qubits
            if cfg.branch == "quantum":
                self.branch = QuantumLayer(qcfg)
            elif cfg.branch == "fourier_bounded":
                self.branch = BoundedFourierBranch(qcfg)
            else:
                target = n_circuit_params(qcfg) + (qcfg.n_qubits if qcfg.output_scale else 0) \
                    + (2 * d * sum(1 for _ in range(_n_uploads(qcfg))) if qcfg.angle_map == "adaptive" else 0)
                self.branch = SinusoidalBranch(d, n_out, sinusoidal_width_for(target, d, n_out))
            self.w_q = nn.Linear(n_out, h)
        elif cfg.branch == "none":
            self.branch = None
            self.w_q = None
        else:
            raise ValueError(cfg.branch)
        if cfg.residual or cfg.branch == "none":
            self.w_c = nn.Linear(d, h)
        else:
            self.w_c = None
        if cfg.residual and cfg.branch != "none" and cfg.fixed_gate is None:
            self.gate = nn.Sequential(nn.Linear(d, cfg.gate_hidden), nn.ReLU(),
                                      nn.Linear(cfg.gate_hidden, h))
        else:
            self.gate = None
        self.out = nn.Linear(h, num_classes)
        # test-time interventions for attribution (H3)
        self.intervention: str | None = None   # None | "zero" | "shuffle" | "swap"
        self.swap_branch: nn.Module | None = None

    def forward(self, f, return_parts=False):
        z = self.proj(f)
        parts = {"z": z}
        qp = None
        if self.branch is not None:
            b = self.branch(z)
            if self.intervention == "swap":
                b = self.swap_branch(z)
            qp = self.w_q(b)
            if self.intervention == "zero":
                qp = torch.zeros_like(qp)
            elif self.intervention == "shuffle":
                qp = qp[torch.randperm(qp.shape[0], device=qp.device)]
            parts["branch"] = b
            parts["q"] = qp
        if self.w_c is not None:
            c = self.w_c(z)
            parts["c"] = c
        if qp is None:  # matched bottleneck: d -> h (ReLU) -> classes
            u = torch.relu(parts["c"])
        elif self.w_c is None:
            u = qp
        else:
            if self.gate is not None:
                g = torch.sigmoid(self.gate(z))
            else:
                g = torch.full_like(qp, float(self.cfg.fixed_gate))
            parts["g"] = g
            u = g * qp + (1 - g) * parts["c"]
        parts["u"] = u
        logits = self.out(u)
        return (logits, parts) if return_parts else logits

    def quantum_parameters(self):
        if isinstance(self.branch, QuantumLayer):
            return list(self.branch.parameters())
        return []


def _n_uploads(q: QuantumConfig):
    from .quantum import upload_plan
    return sum(p is not None for p in upload_plan(q)[2])


class OriginalVQCHead(nn.Module):
    """Model 3: Study 1 design. f -> Linear(1280,4) -> pi*sigmoid -> RY + StronglyEntangling-like
    (Rot + linear CNOT) 4 layers -> <Z> -> MLP(16) -> classes."""

    def __init__(self, num_classes=4, in_dim=FEAT_DIM, n_layers=4):
        super().__init__()
        self.proj = nn.Linear(in_dim, 4)
        self.vqc = QuantumLayer(QuantumConfig(in_dim=4, n_qubits=4, n_layers=n_layers, encoding="ry",
                                              angle_map="pi_sigmoid", entanglement="circular"))
        self.head = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, num_classes))

    def forward(self, f, return_parts=False):
        z = self.proj(f)
        q = self.vqc(z)
        out = self.head(q)
        return (out, {"z": z, "branch": q}) if return_parts else out

    def quantum_parameters(self):
        return list(self.vqc.parameters())


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
