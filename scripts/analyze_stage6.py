"""Pre-registered analysis (ANALYSIS_PLAN.md s4) from Stage 6 prediction files.

  python scripts/analyze_stage6.py --stage6 DIR --manifests DIR --out results/stage6_frozen

Writes: per_model_metrics.csv (5-seed mean +- SD on each test subset), families.csv
(McNemar on 5-seed soft-vote, Holm within family, paired bootstrap CI of accuracy and
NLL differences), attribution.csv (Q-zero / Q-shuffle drops), external.csv.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.metrics import all_metrics, nll as nll_fn  # noqa: E402
from aqfn.stats import holm, mcnemar_exact, paired_bootstrap_diff  # noqa: E402

FRACS = [0.1, 0.25, 0.5, 1.0]


def label(row):
    if row["model"] != "vqc_plain":
        return row["model"]
    q = json.loads(row["plain_quantum"]) if isinstance(row["plain_quantum"], str) else row["plain_quantum"]
    return f"vqc_plain[{'adaptive' if q['angle_map'] == 'adaptive' else 'pi_sigmoid'},{'outscale' if q['output_scale'] else 'no_outscale'}]"


def load(pred_dir, run_ids, set_name):
    P = []
    for r in run_ids:
        d = pd.read_csv(os.path.join(pred_dir, f"{r}__{set_name}.csv")).sort_values("idx")
        P.append(d[["p0", "p1", "p2", "p3"]].to_numpy())
        y = d.true.to_numpy().astype(int)
    return np.stack(P), y  # (S, N, 4), (N,)


def boot_nll_diff(pa, pb, y, n_boot=10000, seed=0):
    la = -np.log(np.clip(pa[:, np.arange(len(y)), y], 1e-12, 1)).mean(0)
    lb = -np.log(np.clip(pb[:, np.arange(len(y)), y], 1e-12, 1)).mean(0)
    d = la - lb
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), *map(float, np.quantile(bs, [0.025, 0.975]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage6", required=True)
    ap.add_argument("--clean-idx", required=True, help="csv with column idx (clean subset)")
    ap.add_argument("--sens-idx", required=True, help="csv with column idx (sensitivity subset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--end2end", action="store_true",
                    help="Stage 5 results: only the primary F3 family (vqc_plain has a single variant here)")
    ap.add_argument("--post-hoc-bounded", action="store_true",
                    help="Stage 5b: add plain VQC vs bounded classical control (post hoc family)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    met = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.stage6, "metrics_shard*.csv"))])
    met["label"] = met.apply(label, axis=1)
    runs = met[(met.set == "brisc_test") & (met.intervention == "none")][["run_id", "label", "fraction", "seed"]]
    pred_dir = os.path.join(a.stage6, "preds")
    subsets = {"clean": pd.read_csv(a.clean_idx).idx.to_numpy(), "sensitivity": pd.read_csv(a.sens_idx).idx.to_numpy()}
    subsets["official"] = np.arange(1000)

    def get(lab, frac, set_name="brisc_test"):
        r = runs[(runs.label == lab) & (runs.fraction == frac)].sort_values("seed").run_id.tolist()
        assert len(r) == 5, (lab, frac, len(r))
        return load(pred_dir, r, set_name)

    # per-model metrics (mean +- SD over seeds) on each subset
    rows = []
    for lab in sorted(runs.label.unique()):
        for f in FRACS:
            P, y = get(lab, f)
            for sname, idx in subsets.items():
                ms = [all_metrics(P[s][idx], y[idx]) for s in range(5)]
                sv = all_metrics(P.mean(0)[idx], y[idx])
                row = {"model": lab, "fraction": f, "subset": sname}
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "mcc", "auroc_ovr_macro", "ece", "brier", "nll",
                          "mean_max_prob"):
                    v = np.array([m[k] for m in ms])
                    row[f"{k}_mean"], row[f"{k}_sd"] = v.mean(), v.std(ddof=1)
                    row[f"{k}_softvote"] = sv[k]
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "per_model_metrics.csv"), index=False)

    families = {
        "F1_H1_output_scale": [("vqc_plain[pi_sigmoid,outscale]", "vqc_plain[pi_sigmoid,no_outscale]")],
        "F2_H2_angle_map": [("vqc_plain[adaptive,no_outscale]", "vqc_plain[pi_sigmoid,no_outscale]")],
        "F3_H3_attribution_frozen_supporting": [("aqfn", "classical_fusion"), ("aqfn", "matched_bottleneck"),
                                                ("aqfn", "mlp")],
    }
    if a.end2end:
        families = {"F3_H3_attribution_end2end_primary": families["F3_H3_attribution_frozen_supporting"],
                    "supporting_vqc_plain_vs_mlp": [("vqc_plain[pi_sigmoid,no_outscale]", "mlp")]}
        if a.post_hoc_bounded:
            families["post_hoc_bounded_control"] = [("vqc_plain[pi_sigmoid,no_outscale]", "vqc_plain_bounded")]
    frows = []
    for fam, pairs in families.items():
        for sname in ("clean", "sensitivity", "official"):
            idx = subsets[sname]
            block = []
            for A, B in pairs:
                for f in FRACS:
                    PA, y = get(A, f)
                    PB, _ = get(B, f)
                    PA, PB, yy = PA[:, idx], PB[:, idx], y[idx]
                    ca, cb = PA.mean(0).argmax(1) == yy, PB.mean(0).argmax(1) == yy
                    mc = mcnemar_exact(ca, cb)
                    bd = paired_bootstrap_diff(PA.argmax(2) == yy, PB.argmax(2) == yy)
                    nd = boot_nll_diff(PA, PB, yy)
                    block.append({"family": fam, "subset": sname, "A": A, "B": B, "fraction": f,
                                  "acc_A_softvote": ca.mean(), "acc_B_softvote": cb.mean(),
                                  "acc_diff_seedmean": bd["diff"], "acc_diff_ci_lo": bd["ci_lo"], "acc_diff_ci_hi": bd["ci_hi"],
                                  "nll_diff": nd[0], "nll_ci_lo": nd[1], "nll_ci_hi": nd[2],
                                  "mcnemar_b": mc["b_a_only"], "mcnemar_c": mc["c_b_only"], "p": mc["p"]})
            adj = holm([b["p"] for b in block])
            for b, p in zip(block, adj):
                b["p_holm"] = p
            frows += block
    pd.DataFrame(frows).to_csv(os.path.join(a.out, "families.csv"), index=False)

    # attribution: Q-zero / Q-shuffle on AQFN-family models (clean subset)
    arows = []
    for lab in sorted(runs.label.unique()):
        for f in FRACS:
            r = runs[(runs.label == lab) & (runs.fraction == f)].sort_values("seed").run_id.tolist()
            if not os.path.exists(os.path.join(pred_dir, f"{r[0]}__brisc_test__shuffle.csv")):
                continue
            P0, y = load(pred_dir, r, "brisc_test")
            idx = subsets["clean"]
            for iv in ("zero", "shuffle"):
                P1, _ = load(pred_dir, r, f"brisc_test__{iv}")
                bd = paired_bootstrap_diff(P0[:, idx].argmax(2) == y[idx], P1[:, idx].argmax(2) == y[idx])
                arows.append({"model": lab, "fraction": f, "intervention": iv, "acc_drop_pp": 100 * bd["diff"],
                              "ci_lo_pp": 100 * bd["ci_lo"], "ci_hi_pp": 100 * bd["ci_hi"]})
    pd.DataFrame(arows).to_csv(os.path.join(a.out, "attribution.csv"), index=False)

    # external (exploratory)
    ext = met[(met.intervention == "none") & met.set.isin(["brisc_test", "bdneuro_eval", "pmram_eval"])]
    ext.groupby(["label", "fraction", "set"])[["accuracy", "macro_f1", "nll"]].agg(["mean", "std"]).to_csv(
        os.path.join(a.out, "external.csv"))
    rob = met[(met.intervention == "none") & met.set.str.contains("__")]
    rob.groupby(["label", "fraction", "set"]).accuracy.mean().unstack("set").to_csv(os.path.join(a.out, "robustness.csv"))
    print("done")


if __name__ == "__main__":
    main()
