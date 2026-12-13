"""Stage 1c: time forward+backward per image for every circuit in the Stage 2a screen.

  python scripts/benchmark_circuits.py --batch 64 --reps 3 --out results/stage1_timing.csv
"""
import argparse
import csv
import itertools
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.models.quantum import QuantumConfig, QuantumLayer  # noqa: E402

ENC = [("ry", "pi_sigmoid"), ("multiaxis", "pi_sigmoid"), ("reupload", "pi_sigmoid"), ("reupload", "adaptive")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--qubits", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 4, 6])
    ap.add_argument("--out", default="results/stage1_timing.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rows = []
    for n, L, (enc, amap) in itertools.product(a.qubits, a.layers, ENC):
        cfg = QuantumConfig(in_dim=n, n_qubits=n, n_layers=L, encoding=enc, angle_map=amap,
                            entanglement="linear", output_scale=(amap == "adaptive"))
        layer = QuantumLayer(cfg)
        z = torch.randn(a.batch, n, requires_grad=True)
        layer(z).sum().backward()  # warm-up
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter()
            layer.zero_grad(); z.grad = None
            layer(z).sum().backward()
            ts.append(time.perf_counter() - t)
        ms = 1000 * min(ts) / a.batch
        row = {"n_qubits": n, "n_layers": L, "encoding": enc, "angle_map": amap,
               "circuit_params": 3 * n * L, "ms_per_image_fwd_bwd": round(ms, 3)}
        rows.append(row)
        print(row, flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
