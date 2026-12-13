"""Stage 1b: cache EfficientNet-B0 features for every manifest (GPU, ~minutes).

  python scripts/cache_features.py --manifests data_manifest --out features
Writes features/<name>.pt  with {"feats": (N,1280), "labels": (N,), "paths": [...]}.
"""
import argparse
import glob
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.features import extract  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data_manifest")
    ap.add_argument("--out", default="features")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.manifests, "*.csv"))):
        name = os.path.basename(f)[:-4]
        if name.startswith("split_") or name in ("nickparvar",) or name.endswith(("_eval", "_clean")):
            continue
        df = pd.read_csv(f)
        if "keep" in df:
            df = df[df.keep]
        target = os.path.join(a.out, f"{name}.pt")
        if os.path.exists(target):
            print("skip", name); continue
        feats, ys = extract(list(zip(df.path, df.label)))
        torch.save({"feats": feats, "labels": ys, "paths": df.path.tolist()}, target)
        print(name, tuple(feats.shape))


if __name__ == "__main__":
    main()
