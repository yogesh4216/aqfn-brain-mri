"""Stage 6 (frozen-feature models): evaluate every Stage 4 run on the held-out sets.

For each run directory containing best.pt + config.json it writes, into --out:
  preds/<run_id>__<set>.csv        per-image probabilities (idx = row in the set's manifest)
  metrics.csv                      one row per (run, set, intervention)
  diagnostics.csv                  gate statistics and linear CKA on the BRISC test set

Sets: brisc_test (all 1,000; the clean/sensitivity subsets are taken later from the
manifest idx lists), bdneuro_eval, pmram_eval, and brisc_test corrupted with 4
corruptions x 3 severities (features computed here with --images, GPU recommended).
Interventions for models with a quantum or sinusoidal branch: none, zero, shuffle.

  python scripts/evaluate_frozen.py --runs-glob '/kaggle/input/**/results/stage4/*/best.pt' \
      --features S1D/features --manifests S1D/data_manifest --out /kaggle/working/stage6_frozen
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn import diagnostics as D  # noqa: E402
from aqfn.features import extract  # noqa: E402
from aqfn.metrics import all_metrics  # noqa: E402
from aqfn.robustness import PARAMS, SEVERITIES, Corruption  # noqa: E402
from aqfn.train import RunConfig, build_model, feature_dataset, predict  # noqa: E402


def load_sets(features, manifests, corrupt_dir, images):
    sets = {}
    ft = torch.load(os.path.join(features, "brisc_test.pt"))
    sets["brisc_test"] = (ft["feats"], ft["labels"].numpy())
    for ext in ("bdneuro", "pmram"):
        fp, mp = os.path.join(features, f"{ext}.pt"), os.path.join(manifests, f"{ext}_eval.csv")
        if os.path.exists(fp) and os.path.exists(mp):
            f = torch.load(fp)
            keep = set(pd.read_csv(mp).path)
            rows = [i for i, p in enumerate(f["paths"]) if p in keep]
            sets[f"{ext}_eval"] = (f["feats"][rows], f["labels"].numpy()[rows])
            pd.DataFrame({"path": [f["paths"][i] for i in rows]}).to_csv(
                os.path.join(corrupt_dir, f"{ext}_eval_order.csv"), index=False)
    if images:
        man = pd.read_csv(os.path.join(manifests, "brisc_test.csv"))
        items = list(zip(man.path, man.label))
        for kind in PARAMS:
            for s in SEVERITIES:
                p = os.path.join(corrupt_dir, f"brisc_test__{kind}_s{s}.pt")
                if not os.path.exists(p):
                    feats, ys = extract(items, pre_transform=Corruption(kind, s, seed=s))
                    torch.save({"feats": feats, "labels": ys}, p)
                f = torch.load(p)
                sets[f"brisc_test__{kind}_s{s}"] = (f["feats"], f["labels"].numpy())
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-glob", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", action="store_true", help="compute corrupted BRISC test features")
    ap.add_argument("--only-shuffle", action="store_true", help="re-run only the Q-shuffle intervention")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = load_sets(a.features, a.manifests, a.out, a.images and not a.only_shuffle)
    print("sets:", {k: len(v[1]) for k, v in sets.items()})

    run_dirs = sorted({os.path.dirname(p) for p in glob.glob(a.runs_glob, recursive=True)})
    run_dirs = run_dirs[a.shard::a.nshards]
    print(len(run_dirs), "runs")
    mrows, drows = [], []
    for k, rd in enumerate(run_dirs):
        c = json.load(open(os.path.join(rd, "config.json")))
        cfg = RunConfig(**{x: v for x, v in c.items() if x in RunConfig.__dataclass_fields__})
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(os.path.join(rd, "best.pt"), map_location=device))
        model.eval()
        has_branch = getattr(model, "branch", None) is not None
        for name, (X, y) in sets.items():
            ivs = [None, "zero", "shuffle"] if (has_branch and name == "brisc_test") else [None]
            if a.only_shuffle:
                if not (has_branch and name == "brisc_test"):
                    continue
                ivs = ["shuffle"]
            for iv in ivs:
                model.intervention = iv
                torch.manual_seed(0)
                # shuffle: batches must be random across the set; test files are sorted by class,
                # so within-batch permutation of a sequential loader would swap q' between
                # same-class images and leak label structure (bug found 2026-12-14)
                g = torch.Generator().manual_seed(0)
                dl = DataLoader(feature_dataset(X, y), batch_size=256, shuffle=(iv == "shuffle"), generator=g)
                probs, yy, idx, parts = predict(model, dl, device, collect_parts=True)
                tag = f"{c['run_id']}__{name}" + (f"__{iv}" if iv else "")
                pd.DataFrame(np.c_[idx, yy, probs.argmax(1), probs],
                             columns=["idx", "true", "pred", "p0", "p1", "p2", "p3"]).to_csv(
                    os.path.join(a.out, "preds", tag + ".csv"), index=False, float_format="%.6f")
                m = all_metrics(probs, yy)
                mrows.append({"run_id": c["run_id"], "model": c["model"], "fraction": c["fraction"],
                              "seed": c["seed"], "plain_quantum": json.dumps(c.get("plain_quantum")),
                              "set": name, "intervention": iv or "none", **m})
                if iv is None and name == "brisc_test":
                    d = {"run_id": c["run_id"], "model": c["model"], "fraction": c["fraction"], "seed": c["seed"]}
                    if "g" in parts:
                        d.update(D.gate_stats(parts["g"], torch.as_tensor(yy)))
                    if "q" in parts and "c" in parts:
                        d["cka_q_c"] = D.linear_cka(parts["q"].numpy(), parts["c"].numpy())
                        d["cka_q_u"] = D.linear_cka(parts["q"].numpy(), parts["u"].numpy())
                        d["cka_c_u"] = D.linear_cka(parts["c"].numpy(), parts["u"].numpy())
                        d["norm_q"] = float(parts["q"].norm(dim=1).mean())
                        d["norm_c"] = float(parts["c"].norm(dim=1).mean())
                    drows.append(d)
        model.intervention = None
        print(f"[{k + 1}/{len(run_dirs)}] {c['run_id']}", flush=True)
    tag = "_shuffle_fix" if a.only_shuffle else ""
    pd.DataFrame(mrows).to_csv(os.path.join(a.out, f"metrics{tag}_shard{a.shard}.csv"), index=False)
    if a.only_shuffle:
        return
    pd.DataFrame(drows).to_csv(os.path.join(a.out, f"diagnostics_shard{a.shard}.csv"), index=False)


if __name__ == "__main__":
    main()
