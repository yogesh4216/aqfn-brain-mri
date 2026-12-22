"""End-to-end smoke test on synthetic 1280-d features: train, resume, evaluate."""
import json
import os

import numpy as np
import torch

from aqfn.evaluate import evaluate_run
from aqfn.models.heads import FusionConfig
from aqfn.models.quantum import QuantumConfig
from aqfn.train import RunConfig, feature_dataset, train_run


def synthetic(n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 4, (n,), generator=g)
    centers = torch.randn(4, 1280, generator=g)
    x = centers[y] + 0.5 * torch.randn(n, 1280, generator=g)
    return x, y.numpy()


def test_train_resume_evaluate(tmp_path):
    x, y = synthetic()
    q = QuantumConfig(in_dim=4, n_qubits=4, n_layers=2, encoding="reupload", angle_map="adaptive",
                      output_scale=True)
    cfg = RunConfig(model="aqfn", epochs=3, batch_size=32, fusion=FusionConfig(d=4, quantum=q).to_dict())
    tr, va = feature_dataset(x, y, np.arange(150)), feature_dataset(x, y, np.arange(150, 200))
    res = train_run(cfg, tr, va, str(tmp_path), device="cpu")
    assert res["best_val_macro_f1"] > 0.5
    rdir = tmp_path / cfg.run_id()
    hist = (rdir / "history.csv").read_text().splitlines()
    assert len(hist) == 4 and "gate_mean" in hist[0] and "grad_norm_quantum" in hist[0]
    # second call is a no-op (resume of a finished run)
    assert train_run(cfg, tr, va, str(tmp_path), device="cpu")["run_id"] == res["run_id"]
    out = evaluate_run(str(rdir), {"synthetic_test": va}, device="cpu")
    assert 0 <= out["synthetic_test"]["accuracy"] <= 1
    out_z = evaluate_run(str(rdir), {"synthetic_test": va}, device="cpu", intervention="zero")
    assert (rdir / "preds_synthetic_test__zero.csv").exists()


def test_deterministic_given_seed(tmp_path):
    x, y = synthetic(seed=1)
    tr, va = feature_dataset(x, y, np.arange(150)), feature_dataset(x, y, np.arange(150, 200))
    cfg = RunConfig(model="mlp", epochs=2, batch_size=32)
    r1 = train_run(cfg, tr, va, str(tmp_path / "a"), device="cpu")
    r2 = train_run(cfg, tr, va, str(tmp_path / "b"), device="cpu")
    assert r1["best_val_macro_f1"] == r2["best_val_macro_f1"]


def test_resume_after_interruption_matches_uninterrupted(tmp_path, monkeypatch):
    import aqfn.train as T
    x, y = synthetic(seed=2)
    tr, va = feature_dataset(x, y, np.arange(150)), feature_dataset(x, y, np.arange(150, 200))
    cfg = RunConfig(model="mlp", epochs=3, batch_size=32)
    ref = train_run(cfg, tr, va, str(tmp_path / "ref"), device="cpu")

    real, calls = T.all_metrics, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # session dies during epoch 2 evaluation
        return real(*a, **k)

    monkeypatch.setattr(T, "all_metrics", flaky)
    try:
        train_run(cfg, tr, va, str(tmp_path / "int"), device="cpu")
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(T, "all_metrics", real)
    res = train_run(cfg, tr, va, str(tmp_path / "int"), device="cpu")
    assert res["best_val_macro_f1"] == ref["best_val_macro_f1"]


def test_early_stopping_and_bounded_model(tmp_path):
    x, y = synthetic()
    q = QuantumConfig(in_dim=8, n_qubits=8, n_layers=2, encoding="reupload", angle_map="pi_sigmoid",
                      entanglement="none")
    cfg = RunConfig(model="vqc_plain_bounded", epochs=30, batch_size=32, patience=2, lr=1e-2,
                    fusion=FusionConfig(d=8, quantum=q).to_dict(), plain_quantum=q.to_dict())
    tr, va = feature_dataset(x, y, np.arange(150)), feature_dataset(x, y, np.arange(150, 200))
    res = train_run(cfg, tr, va, str(tmp_path), device="cpu")
    n_epochs = len((tmp_path / cfg.run_id() / "history.csv").read_text().splitlines()) - 1
    if res["stopped_early_at"] is not None:
        assert n_epochs == res["stopped_early_at"] == res["best_epoch"] + 2
    else:
        assert n_epochs == 30
