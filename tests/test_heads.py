import pytest
import torch

from aqfn.models.factory import MODEL_NAMES, build_head, param_groups
from aqfn.models.heads import FusionConfig, FusionHead, count_trainable
from aqfn.models.quantum import QuantumConfig


def base():
    return FusionConfig(d=4, hidden=16, quantum=QuantumConfig(in_dim=4, n_qubits=4, n_layers=2,
                                                              encoding="reupload", angle_map="adaptive",
                                                              output_scale=True))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_builds_and_runs(name):
    m = build_head(name, base())
    f = torch.randn(6, 1280)
    logits, parts = m(f, return_parts=True)
    assert logits.shape == (6, 4)
    logits.sum().backward()


def test_matched_bottleneck_within_2pct():
    b = base()
    aqfn = build_head("aqfn", b)
    mb = build_head("matched_bottleneck", b)
    assert mb.match_ok, mb.match_error
    assert abs(count_trainable(mb) - count_trainable(aqfn)) / count_trainable(aqfn) <= 0.02


def test_classical_fusion_matched_to_aqfn():
    b = base()
    a, c = build_head("aqfn", b), build_head("classical_fusion", b)
    ra = count_trainable(a)
    assert abs(count_trainable(c) - ra) / ra <= 0.02


def test_interventions_change_or_keep_outputs():
    m = build_head("aqfn", base()).eval()
    f = torch.randn(32, 1280)
    with torch.no_grad():
        y0 = m(f)
        m.intervention = "zero"; yz = m(f)
        m.intervention = "shuffle"; ys = m(f)
    assert not torch.allclose(y0, yz)
    assert ys.shape == y0.shape


def test_gate_and_residual_parts():
    m = build_head("aqfn", base())
    _, p = m(torch.randn(3, 1280), return_parts=True)
    assert {"z", "q", "c", "g", "u"} <= set(p)
    assert ((p["g"] > 0) & (p["g"] < 1)).all()
    _, p = build_head("aqfn_noresidual", base())(torch.randn(3, 1280), return_parts=True)
    assert "g" not in p and "c" not in p
    _, p = build_head("aqfn_fixedgate", base())(torch.randn(3, 1280), return_parts=True)
    assert torch.allclose(p["g"], torch.full_like(p["g"], 0.5))


def test_separate_quantum_lr_group():
    m = build_head("aqfn", base())
    groups = param_groups(m, 1e-3, 1e-2, 1e-3)
    names = {g["name"]: g for g in groups}
    assert names["quantum"]["lr"] == 1e-2 and names["quantum"]["weight_decay"] == 0.0
    n_all = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for g in groups for p in g["params"]) == n_all
