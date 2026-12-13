"""Run a JSON-lines run list on cached frozen features, with sharding and resume.

  python scripts/run_grid.py --runs configs/stage2a.jsonl --features features \
      --manifests data_manifest --out results/stage2a --shard 0 --nshards 4

Each Kaggle CPU session can take one shard; finished runs are skipped on restart.
Validation data only: the BRISC test set is never loaded here.
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.data.splits import nested_fraction  # noqa: E402
from aqfn.train import RunConfig, feature_dataset, train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--features", default="features")
    ap.add_argument("--manifests", default="data_manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    feat = torch.load(os.path.join(a.features, "brisc_train.pt"))
    man = pd.read_csv(os.path.join(a.manifests, "brisc_train.csv"))
    labels, groups = man.label.to_numpy(), man.cluster.to_numpy()
    runs = [json.loads(l) for l in open(a.runs)]
    runs = runs[a.shard::a.nshards]
    print(f"shard {a.shard}/{a.nshards}: {len(runs)} runs")
    rows = []
    for i, r in enumerate(runs):
        cfg = RunConfig(**r)
        tr = pd.read_csv(os.path.join(a.manifests, f"split_s{cfg.seed}_train.csv")).idx.to_numpy()
        va = pd.read_csv(os.path.join(a.manifests, f"split_s{cfg.seed}_val.csv")).idx.to_numpy()
        tr = nested_fraction(tr, labels, groups, cfg.fraction, cfg.seed)
        res = train_run(cfg, feature_dataset(feat["feats"], labels, tr),
                        feature_dataset(feat["feats"], labels, va), a.out, device=a.device)
        rows.append(res)
        print(f"[{i + 1}/{len(runs)}] {res['run_id']} val_f1={res['best_val_macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"summary_shard{a.shard}.csv"), index=False)


if __name__ == "__main__":
    main()
