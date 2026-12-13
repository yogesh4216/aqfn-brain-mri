import math

import numpy as np
import pennylane as qml
import pytest
import torch

from aqfn.models.quantum import (InfeasibleConfig, QuantumConfig, QuantumLayer, entangling_pairs,
                                 n_circuit_params, upload_plan)


def test_single_qubit_cos_law():
    """With zero variational weights and no entanglement, <Z_i> = cos(theta_i)."""
    cfg = QuantumConfig(in_dim=4, n_qubits=4, n_layers=1, encoding="ry", entanglement="none")
    m = QuantumLayer(cfg)
    with torch.no_grad():
        m.weights.zero_()
    z = torch.randn(5, 4)
    theta = math.pi * torch.sigmoid(z)
    assert torch.allclose(m(z), torch.cos(theta), atol=1e-6)


def test_matches_reference_pennylane_circuit():
    cfg = QuantumConfig(in_dim=3, n_qubits=3, n_layers=2, encoding="reupload", entanglement="circular")
    m = QuantumLayer(cfg)
    z = torch.randn(2, 3)
    ours = m(z).detach().numpy()
    w = m.weights.detach().double().numpy()
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def ref(theta):
        for l in range(2):
            for q in range(3):
                qml.RY(theta[q], wires=q)
            for q in range(3):
                qml.Rot(*w[l, q], wires=q)
            for c, t in [(0, 1), (1, 2), (2, 0)]:
                qml.CNOT(wires=[c, t])
        return [qml.expval(qml.PauliZ(q)) for q in range(3)]

    theta = (math.pi * torch.sigmoid(z)).double().numpy()
    for b in range(2):
        assert np.allclose(ours[b], np.array(ref(theta[b])), atol=1e-6)


@pytest.mark.parametrize("enc,amap", [("ry", "pi_sigmoid"), ("multiaxis", "pi_sigmoid"),
                                      ("reupload", "pi_sigmoid"), ("reupload", "adaptive")])
def test_shapes_and_gradients(enc, amap):
    cfg = QuantumConfig(in_dim=4, n_qubits=4, n_layers=2, encoding=enc, angle_map=amap, output_scale=True)
    m = QuantumLayer(cfg)
    z = torch.randn(8, 4, requires_grad=True)
    y = m(z)
    assert y.shape == (8, 4)
    y.sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    assert m.weights.grad.abs().sum() > 0
    assert m.out_w.grad is not None


def test_readout_bounded_without_output_scale():
    m = QuantumLayer(QuantumConfig(in_dim=6, n_qubits=6, n_layers=4, encoding="reupload"))
    y = m(torch.randn(16, 6) * 10)
    assert y.abs().max() <= 1 + 1e-6


def test_mapping_rule():
    assert upload_plan(QuantumConfig(in_dim=8, n_qubits=4, n_layers=4, encoding="reupload"))[2] == [0, 1, 0, 1]
    assert upload_plan(QuantumConfig(in_dim=32, n_qubits=8, n_layers=4, encoding="reupload"))[1] == 4
    assert upload_plan(QuantumConfig(in_dim=12, n_qubits=4, n_layers=1, encoding="multiaxis"))[1] == 1
    with pytest.raises(InfeasibleConfig):
        upload_plan(QuantumConfig(in_dim=32, n_qubits=4, n_layers=6, encoding="reupload"))
    with pytest.raises(InfeasibleConfig):
        upload_plan(QuantumConfig(in_dim=8, n_qubits=4, n_layers=4, encoding="ry"))


def test_multiaxis_uses_all_features():
    """Changing the 3rd feature on a multi-axis qubit must change the output."""
    cfg = QuantumConfig(in_dim=12, n_qubits=4, n_layers=1, encoding="multiaxis", entanglement="linear")
    m = QuantumLayer(cfg)
    z = torch.zeros(1, 12)
    z2 = z.clone(); z2[0, 2] = 2.0
    assert not torch.allclose(m(z), m(z2))


def test_entangling_pairs():
    assert entangling_pairs(4, "none") == []
    assert len(entangling_pairs(4, "linear")) == 3
    assert len(entangling_pairs(4, "circular")) == 4
    assert len(entangling_pairs(4, "full")) == 6
    assert n_circuit_params(QuantumConfig(n_qubits=8, n_layers=6)) == 144
