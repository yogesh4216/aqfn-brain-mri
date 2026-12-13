"""Rank circuits from screening summaries with the pre-registered rule (ANALYSIS_PLAN.md s3):
mean validation macro-F1 over the (fraction, seed) cells; ties (< 0.002) broken by lower
validation NLL, then fewer circuit parameters.

  python scripts/rank_screen.py results/stage2a/summary_shard*.csv --out results/stage2a/ranking.csv
"""
import argparse
import ast

import pandas as pd

KEYS = ["in_dim", "n_qubits", "n_layers", "encoding", "angle_map", "entanglement", "output_scale", "init"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.files], ignore_index=True)
    q = d.plain_quantum.apply(ast.literal_eval)
    for k in KEYS:
        d[k] = q.apply(lambda x: x[k])
    d["quantum_lr"] = d.quantum_lr.fillna("same")
    d["circuit_params"] = 3 * d.n_qubits * d.n_layers
    keys = KEYS + ["quantum_lr", "circuit_params"]
    g = d.groupby(keys).agg(score=("best_val_macro_f1", "mean"), nll=("best_val_nll", "mean"),
                            n_cells=("best_val_macro_f1", "size")).reset_index()
    for f in sorted(d.fraction.unique()):
        g[f"f1_frac{f}"] = g.set_index(keys).index.map(
            d[d.fraction == f].groupby(keys).best_val_macro_f1.mean())
    g = g.sort_values("score", ascending=False).reset_index(drop=True)
    # tie-break within 0.002 of the leader of each tie group
    g["tie_group"] = (g.score.iloc[0] - g.score >= 0.002).cumsum() if len(g) else 0
    blocks, start = [], 0
    while start < len(g):
        top = g.score.iloc[start]
        end = start
        while end + 1 < len(g) and top - g.score.iloc[end + 1] < 0.002:
            end += 1
        blocks.append(g.iloc[start:end + 1].sort_values(["nll", "circuit_params"]))
        start = end + 1
    g = pd.concat(blocks).drop(columns="tie_group").reset_index(drop=True)
    g.insert(0, "rank", range(1, len(g) + 1))
    g.to_csv(a.out, index=False)
    print(g.head(10).to_string())


if __name__ == "__main__":
    main()
