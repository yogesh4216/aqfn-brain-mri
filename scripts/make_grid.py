"""Write the run lists for each stage as JSON-lines files in configs/.

Stage 2a: 3 widths x 4 depths x 4 encodings, linear entanglement, d = n,
          fractions {0.1, 1.0}, seeds {0, 1}; model = vqc_plain (no residual) so
          the circuit alone is screened.
Stage 2b and 4 need the Stage 2a/3 selections; pass them with --top / --aqfn.
"""
import argparse
import copy
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.models.heads import FusionConfig  # noqa: E402
from aqfn.models.quantum import InfeasibleConfig, QuantumConfig, upload_plan  # noqa: E402
from aqfn.train import RunConfig  # noqa: E402

ENC = [("ry", "pi_sigmoid", False), ("multiaxis", "pi_sigmoid", False),
       ("reupload", "pi_sigmoid", False), ("reupload", "adaptive", True)]


def rc(model, q: QuantumConfig, fraction, seed, **kw):
    f = FusionConfig(d=q.in_dim, quantum=q)
    return RunConfig(model=model, fraction=fraction, seed=seed, fusion=f.to_dict(),
                     plain_quantum=q.to_dict() if model in ("vqc_plain", "vqc_plain_bounded") else None, **kw)


def feasible(q):
    try:
        upload_plan(q)
        return True
    except InfeasibleConfig:
        return False


def stage2a():
    out = []
    for n, L, (enc, amap, osc) in itertools.product([4, 6, 8], [1, 2, 4, 6], ENC):
        q = QuantumConfig(in_dim=n, n_qubits=n, n_layers=L, encoding=enc, angle_map=amap,
                          entanglement="linear", output_scale=osc)
        for frac, seed in itertools.product([0.1, 1.0], [0, 1]):
            out.append(rc("vqc_plain", q, frac, seed))
    return out


def stage2b(top):
    out = []
    for base in top:
        b = QuantumConfig(**base)
        for ent in ["none", "linear", "circular", "full"]:
            q = copy.deepcopy(b); q.entanglement = ent
            out += [rc("vqc_plain", q, f, s) for f in (0.1, 1.0) for s in (0, 1)]
        for d in [4, 8, 16, 32]:
            q = copy.deepcopy(b); q.in_dim = d
            if feasible(q):
                out += [rc("vqc_plain", q, f, s) for f in (0.1, 1.0) for s in (0, 1)]
        for qlr, init in itertools.product([None, 1e-2], ["uniform", "small"]):
            q = copy.deepcopy(b); q.init = init
            out += [rc("vqc_plain", q, f, s, quantum_lr=qlr) for f in (0.1, 1.0) for s in (0, 1)]
    return out


def stage4(aqfn_q, plain_q):
    a = QuantumConfig(**aqfn_q)
    p = QuantumConfig(**plain_q)
    ent_ablation = "aqfn_entangle" if a.entanglement == "none" else "aqfn_noentangle"
    models = ["linear", "mlp", "vqc_original", "matched_bottleneck", "sinusoidal", "classical_fusion",
              "aqfn_noscale", "aqfn_noresidual", "aqfn", "aqfn_noreupload", ent_ablation,
              "aqfn_fixedgate", "aqfn_nooutscale"]
    out = []
    for m, f, s in itertools.product(models, [0.1, 0.25, 0.5, 1.0], range(5)):
        out.append(rc(m, a, f, s))
    # H1/H2 interventions on the plain VQC: angle map x output scaling
    for amap, osc in itertools.product(["pi_sigmoid", "adaptive"], [False, True]):
        q = copy.deepcopy(p); q.angle_map, q.output_scale = amap, osc
        for f, s in itertools.product([0.1, 0.25, 0.5, 1.0], range(5)):
            out.append(rc("vqc_plain", q, f, s))
    return out


def stage5(aqfn_q, plain_q):
    """End-to-end fine-tuning: 6 models x 4 fractions x 5 seeds (Study 1 schedule)."""
    a, p = QuantumConfig(**aqfn_q), QuantumConfig(**plain_q)
    out = []
    kw = dict(mode="end2end", epochs=20, batch_size=16, lr=1e-3)
    for m, f, s in itertools.product(["mlp", "vqc_original", "matched_bottleneck", "classical_fusion", "aqfn"],
                                     [0.1, 0.25, 0.5, 1.0], range(5)):
        out.append(rc(m, a, f, s, **kw))
    for f, s in itertools.product([0.1, 0.25, 0.5, 1.0], range(5)):
        out.append(rc("vqc_plain", p, f, s, **kw))
    return out


def stage4b(plain_q):
    """Frozen backbone: bounded classical surrogate of the plain VQC (same angle map, same output
    range). The matching plain-VQC runs are identical to Stage 4's and are reused from there."""
    p = QuantumConfig(**plain_q)
    return [rc("vqc_plain_bounded", p, f, s) for f, s in itertools.product([0.1, 0.25, 0.5, 1.0], range(5))]


def stage5b(aqfn_q, plain_q):
    """End-to-end, longer schedule: 40 epochs with early stopping (patience 8) on val macro-F1."""
    a, p = QuantumConfig(**aqfn_q), QuantumConfig(**plain_q)
    kw = dict(mode="end2end", epochs=40, batch_size=16, lr=1e-3, patience=8)
    out = [rc(m, a, f, s, **kw) for m, f, s in itertools.product(
        ["mlp", "vqc_original", "matched_bottleneck", "classical_fusion", "aqfn"], [0.1, 0.25, 0.5, 1.0], range(5))]
    out += [rc(m, p, f, s, **kw) for m, f, s in itertools.product(
        ["vqc_plain", "vqc_plain_bounded"], [0.1, 0.25, 0.5, 1.0], range(5))]
    return out


def write(name, runs):
    """Write unique runs, skipping any already in an earlier stage's run list."""
    os.makedirs("configs", exist_ok=True)
    seen = set()
    # screening stages reuse each other's runs; Stage 4 is self-contained (all 5 seeds re-run)
    for prev in (("stage2a",) if name == "stage2b" else ()):
        p = f"configs/{prev}.jsonl"
        if os.path.exists(p):
            seen |= {RunConfig(**json.loads(l)).run_id() for l in open(p)}
    from dataclasses import asdict
    n = 0
    with open(f"configs/{name}.jsonl", "w") as fh:
        for r in runs:
            if r.run_id() in seen:
                continue
            seen.add(r.run_id())
            fh.write(json.dumps(asdict(r)) + "\n")
            n += 1
    print(name, n, "new runs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["2a", "2b", "4", "5", "4b", "5b"], required=True)
    ap.add_argument("--top", help="JSON list of 3 QuantumConfig dicts (for 2b)")
    ap.add_argument("--aqfn", help="JSON QuantumConfig dict chosen in Stage 3 (for 4)")
    ap.add_argument("--plain", help="JSON QuantumConfig dict for the plain VQC (for 4)")
    a = ap.parse_args()
    if a.stage == "2a":
        write("stage2a", stage2a())
    elif a.stage == "2b":
        write("stage2b", stage2b(json.loads(a.top)))
    elif a.stage == "4":
        write("stage4", stage4(json.loads(a.aqfn), json.loads(a.plain)))
    elif a.stage == "5":
        write("stage5", stage5(json.loads(a.aqfn), json.loads(a.plain)))
    elif a.stage == "4b":
        write("stage4b", stage4b(json.loads(a.plain)))
    else:
        write("stage5b", stage5b(json.loads(a.aqfn), json.loads(a.plain)))
