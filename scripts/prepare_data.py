"""Stage 1a: scan datasets, perceptual-hash every image, find near-duplicates
within BRISC and across datasets, and write manifests + per-seed splits.

Usage (Kaggle):
  python scripts/prepare_data.py \
     --brisc-train /kaggle/input/brisc2025/brisc2025/classification_task/train \
     --brisc-test  /kaggle/input/brisc2025/brisc2025/classification_task/test \
     --external bdneuro=/kaggle/input/bdneuro-mri/train,/kaggle/input/bdneuro-mri/val,/kaggle/input/bdneuro-mri/test \
     --external pmram=/kaggle/input/pmram/Raw \
     --out data_manifest --seeds 0 1 2 3 4
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.data.datasets import scan_folder  # noqa: E402
from aqfn.data.dedup import clusters, near_duplicate_pairs, phash_file  # noqa: E402
from aqfn.data.splits import train_val_split  # noqa: E402


def hash_all(paths, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(phash_file, paths, chunksize=64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brisc-train", required=True)
    ap.add_argument("--brisc-test", required=True)
    ap.add_argument("--external", action="append", default=[],
                    help="name=path[,path...] ; each path is an ImageFolder root (class sub-folders)")
    ap.add_argument("--reference", action="append", default=[],
                    help="name=path[,path...] public pool used ONLY to filter external sets (e.g. nickparvar)")
    ap.add_argument("--out", default="data_manifest")
    ap.add_argument("--threshold", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sets = {"brisc_train": a.brisc_train, "brisc_test": a.brisc_test}
    for e in a.external:
        k, v = e.split("=", 1)
        sets[k] = v
    refs = dict(r.split("=", 1) for r in a.reference)
    sets.update(refs)
    frames = {}
    for name, root in sets.items():
        items = [it for r in root.split(",") for it in scan_folder(r)]
        df = pd.DataFrame(items, columns=["path", "label"])
        df["phash"] = hash_all(df.path.tolist(), a.workers)
        frames[name] = df
        print(f"{name}: {len(df)} images, class counts {np.bincount(df.label, minlength=4).tolist()}")

    report = {"threshold": a.threshold}
    # within-BRISC-train clusters (used for grouped splits)
    tr = frames["brisc_train"]
    h = tr.phash.to_numpy(np.uint64)
    pairs = list(near_duplicate_pairs(h, threshold=a.threshold))
    tr["cluster"] = clusters(len(tr), pairs)
    report["brisc_train_near_dup_pairs"] = len(pairs)
    report["brisc_train_clusters"] = int(tr.cluster.nunique())

    # BRISC train vs test leakage check (reported, not altered: official split kept)
    te = frames["brisc_test"]
    cross = list(near_duplicate_pairs(te.phash.to_numpy(np.uint64), h, threshold=a.threshold))
    report["brisc_test_vs_train_pairs"] = len(cross)
    report["brisc_test_images_with_train_match"] = len({i for i, _, _ in cross})

    # external sets: drop images matching any BRISC image; collapse internal near-dups
    brisc_all = np.concatenate([h, te.phash.to_numpy(np.uint64)] + [frames[r].phash.to_numpy(np.uint64) for r in refs])
    report["external_filter_pool"] = ["brisc_train", "brisc_test"] + list(refs)
    for name in [k for k in frames if k not in ("brisc_train", "brisc_test") and k not in refs]:
        df = frames[name]
        eh = df.phash.to_numpy(np.uint64)
        m = {i for i, _, _ in near_duplicate_pairs(eh, brisc_all, threshold=a.threshold)}
        df["matches_brisc"] = [i in m for i in range(len(df))]
        df["cluster"] = clusters(len(df), list(near_duplicate_pairs(eh, threshold=a.threshold)))
        keep = (~df.matches_brisc) & (~df.cluster.duplicated())
        df["keep"] = keep
        report[f"{name}_n"] = len(df)
        report[f"{name}_matching_brisc"] = int(df.matches_brisc.sum())
        report[f"{name}_internal_clusters"] = int(df.cluster.nunique())
        report[f"{name}_kept"] = int(keep.sum())

    for name, df in frames.items():
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)

    for s in a.seeds:
        tri, vai = train_val_split(tr.label.to_numpy(), tr.cluster.to_numpy(), seed=s)
        assert not set(tr.cluster.iloc[tri]) & set(tr.cluster.iloc[vai]), "cluster leak"
        pd.DataFrame({"idx": tri}).to_csv(os.path.join(a.out, f"split_s{s}_train.csv"), index=False)
        pd.DataFrame({"idx": vai}).to_csv(os.path.join(a.out, f"split_s{s}_val.csv"), index=False)
    with open(os.path.join(a.out, "dedup_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
