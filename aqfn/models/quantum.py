"""Configurable variational quantum layer (PennyLane, exact state-vector simulation).

Design (see ANALYSIS_PLAN.md, "Architecture"):

* ``n_qubits`` in {4, 6, 8}, ``n_layers`` in {1, 2, 4, 6}.
* ``encoding``:
    - ``"ry"``        : one RY upload before layer 1 (Study 1 design).
    - ``"multiaxis"`` : one upload, up to three features per qubit via RY, RZ, RX.
    - ``"reupload"``  : RY upload before every layer (data re-uploading).
* ``angle_map``:
    - ``"pi_sigmoid"`` : theta = pi * sigmoid(z)                (Study 1)
    - ``"adaptive"``   : theta = lambda * LayerNorm(z) + beta,  trainable per
                         feature and per upload (input scaling).
* ``entanglement`` in {"none", "linear", "circular", "full"} (CNOT patterns).
* ``output_scale``: trainable per-qubit weights on <Z_i> (output scaling).

Mapping features to qubits
--------------------------
Let d be the input dimension and c the features one upload can carry
(c = n for "ry"/"reupload", c = 3n for "multiaxis"). Then k = ceil(d / c) chunks
are needed. For "reupload", chunk j is uploaded at layers j, j+k, j+2k, ...,
which requires n_layers >= k. For single-upload encodings d must be <= c.
Infeasible combinations raise ``InfeasibleConfig``; they are never silently
truncated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import pennylane as qml
import torch
import torch.nn as nn

ENCODINGS = ("ry", "multiaxis", "reupload")
ANGLE_MAPS = ("pi_sigmoid", "adaptive")
ENTANGLERS = ("none", "linear", "circular", "full")
INITS = ("uniform", "small")


class InfeasibleConfig(ValueError):
    """Raised when a (d, n_qubits, n_layers, encoding) combination cannot be built."""


@dataclass
class QuantumConfig:
    in_dim: int = 4
    n_qubits: int = 4
    n_layers: int = 4
    encoding: str = "ry"
    angle_map: str = "pi_sigmoid"
    entanglement: str = "linear"
    output_scale: bool = False
    init: str = "uniform"

    def to_dict(self):
        return asdict(self)


def upload_plan(cfg: QuantumConfig):
    """Return (features_per_upload, n_chunks, list of chunk index per layer or None).

    The list has one entry per layer: the chunk uploaded before that layer, or
    None when nothing is uploaded there.
    """
    if cfg.encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {cfg.encoding!r}")
    per_upload = 3 * cfg.n_qubits if cfg.encoding == "multiaxis" else cfg.n_qubits
    k = math.ceil(cfg.in_dim / per_upload)
    if cfg.encoding in ("ry", "multiaxis"):
        if k > 1:
            raise InfeasibleConfig(
                f"{cfg.encoding}: d={cfg.in_dim} exceeds {per_upload} features per upload"
            )
        return per_upload, 1, [0] + [None] * (cfg.n_layers - 1)
    # reupload
    if cfg.n_layers < k:
        raise InfeasibleConfig(
            f"reupload: d={cfg.in_dim} on {cfg.n_qubits} qubits needs >= {k} layers, got {cfg.n_layers}"
        )
    return per_upload, k, [layer % k for layer in range(cfg.n_layers)]


def entangling_pairs(n: int, kind: str):
    if kind == "none":
        return []
    if kind == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "circular":
        return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    if kind == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown entanglement {kind!r}")


def n_circuit_params(cfg: QuantumConfig) -> int:
    """Trainable rotation parameters inside the circuit (3 per qubit per layer)."""
    return 3 * cfg.n_qubits * cfg.n_layers


class QuantumLayer(nn.Module):
    """Angle map -> circuit -> (scaled) Pauli-Z readout. Input (B, d), output (B, n)."""

    def __init__(self, cfg: QuantumConfig, device_name: str = "default.qubit"):
        super().__init__()
        if cfg.angle_map not in ANGLE_MAPS:
            raise ValueError(f"unknown angle_map {cfg.angle_map!r}")
        if cfg.init not in INITS:
            raise ValueError(f"unknown init {cfg.init!r}")
        self.cfg = cfg
        self.per_upload, self.n_chunks, self.plan = upload_plan(cfg)
        n, L = cfg.n_qubits, cfg.n_layers
        self.pairs = entangling_pairs(n, cfg.entanglement)
        # Slots beyond the true input dimension are padding and are skipped in the circuit.
        self.padded_dim = self.n_chunks * self.per_upload
        n_uploads = sum(p is not None for p in self.plan)

        if cfg.angle_map == "adaptive":
            self.norm = nn.LayerNorm(cfg.in_dim, elementwise_affine=False)
            # one (lambda, beta) per feature per upload
            self.lam = nn.Parameter(torch.ones(n_uploads, cfg.in_dim))
            self.beta = nn.Parameter(torch.zeros(n_uploads, cfg.in_dim))

        if cfg.init == "uniform":
            w = torch.rand(L, n, 3) * 2 * math.pi
        else:  # "small": near-identity start
            w = torch.randn(L, n, 3) * 0.01
        self.weights = nn.Parameter(w)
        self.out_w = nn.Parameter(torch.ones(n)) if cfg.output_scale else None

        dev = qml.device(device_name, wires=n)
        self._qnode = qml.QNode(self._circuit, dev, interface="torch", diff_method="backprop")

    # ------------------------------------------------------------------ circuit
    def _circuit(self, upload_angles, weights):
        """upload_angles: list of (B, per_upload) tensors, one per upload (None-free)."""
        n = self.cfg.n_qubits
        u = 0
        for layer, chunk in enumerate(self.plan):
            if chunk is not None:
                a = upload_angles[u]
                u += 1
                start = chunk * self.per_upload
                valid = max(0, min(self.per_upload, self.cfg.in_dim - start))
                for s in range(valid):
                    if self.cfg.encoding == "multiaxis":
                        q, axis = divmod(s, 3)
                        (qml.RY, qml.RZ, qml.RX)[axis](a[..., s], wires=q)
                    else:
                        qml.RY(a[..., s], wires=s)
            for q in range(n):
                qml.Rot(weights[layer, q, 0], weights[layer, q, 1], weights[layer, q, 2], wires=q)
            for (c, t) in self.pairs:
                qml.CNOT(wires=[c, t])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    # ------------------------------------------------------------------ angles
    def angles(self, z: torch.Tensor):
        """Return list of per-upload angle tensors, each (B, per_upload)."""
        uploads = [c for c in self.plan if c is not None]
        if self.cfg.angle_map == "pi_sigmoid":
            base = math.pi * torch.sigmoid(z)
            per = [base] * len(uploads)
        else:
            zn = self.norm(z)
            per = [self.lam[i] * zn + self.beta[i] for i in range(len(uploads))]
        out = []
        for chunk, th in zip(uploads, per):
            start = chunk * self.per_upload
            seg = th[:, start:start + self.per_upload]
            if seg.shape[1] < self.per_upload:
                seg = torch.nn.functional.pad(seg, (0, self.per_upload - seg.shape[1]))
            out.append(seg)
        return out

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        dev, dt = z.device, z.dtype
        ang = [a.to("cpu", torch.float64) for a in self.angles(z)]
        res = self._qnode(ang, self.weights.to("cpu", torch.float64))
        q = torch.stack(list(res), dim=-1) if isinstance(res, (list, tuple)) else res
        if q.dim() == 1:  # batch of 1
            q = q.unsqueeze(0)
        q = q.to(dev, dt)
        if self.out_w is not None:
            q = q * self.out_w
        return q

    @property
    def out_dim(self) -> int:
        return self.cfg.n_qubits
