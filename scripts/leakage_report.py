"""Stage 1d: leakage audit with two independent signals, pHash and EfficientNet-B0
feature cosine similarity, plus contact sheets for visual inspection.

Outputs (in --manifests):
  brisc_test_clean.csv     idx of official test images with NO exact train duplicate
                           (exact = pHash distance 0 or feature cosine >= 0.99)
  <external>_eval.csv      external images kept for evaluation (no exact/near match to
                           BRISC or to any --reference set, one per internal cluster)
  leakage_report.json      counts
  inspect_<bin>.png        random pairs per similarity bin, for the visual check
                           (only when --sheets is given and image files are reachable)

  python scripts/leakage_report.py --manifests data_manifest --features features --sheets
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn.data.dedup import hamming_matrix  # noqa: E402

EXACT_COS = 0.99
BINS = {"phash_0": (0, 0), "phash_1_2": (1, 2), "phash_3_4": (3, 4), "phash_5_6": (5, 6), "phash_7_10": (7, 10)}


def unit(x):
    return torch.nn.functional.normalize(x.float(), dim=1)


def nearest(h_a, h_b, f_a=None, f_b=None):
    D = hamming_matrix(h_a, h_b).astype(int)
    j = D.argmin(1)
    out = {"phash_d": D[np.arange(len(D)), j], "phash_j": j}
    if f_a is not None:
        S = unit(f_a) @ unit(f_b).T
        mx, am = S.max(1)
        out["cos"], out["cos_j"] = mx.numpy(), am.numpy()
    return out


def sheet(pairs, path, title, n=24):
    from PIL import Image, ImageDraw
    pairs = pairs[:n]
    if not pairs:
        return
    W = 128
    canvas = Image.new("L", (W * 2 * 4 + 30, (W + 18) * ((len(pairs) + 3) // 4) + 20), 255)
    d = ImageDraw.Draw(canvas)
    d.text((5, 3), title, fill=0)
    for k, (pa, pb, lab) in enumerate(pairs):
        r, c = divmod(k, 4)
        x, y = c * (2 * W + 8), 20 + r * (W + 18)
        for o, p in enumerate((pa, pb)):
            try:
                canvas.paste(Image.open(p).convert("L").resize((W, W)), (x + o * W, y))
            except Exception:
                pass
        d.text((x, y + W + 2), lab, fill=0)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data_manifest")
    ap.add_argument("--features", default="features")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    man = lambda k: pd.read_csv(os.path.join(a.manifests, f"{k}.csv"))  # noqa: E731
    feat = lambda k: torch.load(os.path.join(a.features, f"{k}.pt"))["feats"]  # noqa: E731
    tr, te = man("brisc_train"), man("brisc_test")
    rep = {"exact_rule": f"phash distance 0 or EfficientNet-B0 cosine >= {EXACT_COS}"}

    # internal test vs train
    nn = nearest(te.phash.to_numpy(np.uint64), tr.phash.to_numpy(np.uint64), feat("brisc_test"), feat("brisc_train"))
    exact = (nn["phash_d"] == 0) | (nn["cos"] >= EXACT_COS)
    rep["brisc_test_exact_dup_of_train"] = int(exact.sum())
    rep["brisc_test_exact_dup_by_class"] = np.bincount(te.label[exact], minlength=4).tolist()
    rep["brisc_test_clean_n"] = int((~exact).sum())
    for name, (lo, hi) in BINS.items():
        m = (nn["phash_d"] >= lo) & (nn["phash_d"] <= hi)
        rep[f"brisc_test_{name}"] = int(m.sum())
        if a.sheets:
            idx = rng.permutation(np.nonzero(m)[0])[:24]
            pairs = [(te.path[i], tr.path[nn["phash_j"][i]],
                      f"d={nn['phash_d'][i]} cos={nn['cos'][i]:.3f}") for i in idx]
            sheet(pairs, os.path.join(a.manifests, f"inspect_test_vs_train_{name}.png"),
                  f"BRISC test (left) vs nearest train (right), pHash {lo}-{hi}")
    pd.DataFrame({"idx": np.nonzero(~exact)[0]}).to_csv(os.path.join(a.manifests, "brisc_test_clean.csv"), index=False)
    # sensitivity subset: also drop same-scan neighbours (pHash <= 4), see ANALYSIS_PLAN.md section 7
    same_scan = exact | (nn["phash_d"] <= 4)
    rep["brisc_test_sensitivity_n"] = int((~same_scan).sum())
    pd.DataFrame({"idx": np.nonzero(~same_scan)[0]}).to_csv(
        os.path.join(a.manifests, "brisc_test_sensitivity.csv"), index=False)

    # externals: drop anything matching BRISC or a reference pool
    refs = [k for k in ("nickparvar",) if os.path.exists(os.path.join(a.manifests, f"{k}.csv"))]
    pool_h = [tr.phash.to_numpy(np.uint64), te.phash.to_numpy(np.uint64)] + [man(r).phash.to_numpy(np.uint64) for r in refs]
    pool_h = np.concatenate(pool_h)
    pool_f = torch.cat([feat("brisc_train"), feat("brisc_test")])
    rep["reference_pools"] = ["brisc_train", "brisc_test"] + refs
    for ext in [k for k in ("bdneuro", "pmram") if os.path.exists(os.path.join(a.manifests, f"{k}.csv"))]:
        df = man(ext)
        n_ph = nearest(df.phash.to_numpy(np.uint64), pool_h)
        df["pool_phash_d"] = n_ph["phash_d"]
        kept = df[df.keep].copy() if "keep" in df else df.copy()
        f_ext = feat(ext)
        if len(f_ext) == len(kept):
            kept["pool_cos"] = (unit(f_ext) @ unit(pool_f).T).max(1).values.numpy()
        else:
            kept["pool_cos"] = np.nan
        ok = (kept.pool_phash_d > 6) & ~(kept.pool_cos >= EXACT_COS)
        ev = kept[ok]
        ev.to_csv(os.path.join(a.manifests, f"{ext}_eval.csv"), index=False)
        rep[f"{ext}_total"] = len(df)
        rep[f"{ext}_exact_phash_match_to_pool"] = int((df.pool_phash_d == 0).sum())
        rep[f"{ext}_near_match_to_pool_le6"] = int((df.pool_phash_d <= 6).sum())
        rep[f"{ext}_eval_n"] = int(len(ev))
        rep[f"{ext}_eval_by_class"] = np.bincount(ev.label, minlength=4).tolist()
        if a.sheets:
            m = np.nonzero(df.pool_phash_d.values == 0)[0]
            idx = rng.permutation(m)[:24]
            allp = pd.concat([tr.path, te.path] + [man(r).path for r in refs], ignore_index=True)
            pairs = [(df.path[i], allp[n_ph["phash_j"][i]], "d=0") for i in idx]
            sheet(pairs, os.path.join(a.manifests, f"inspect_{ext}_vs_pool_exact.png"),
                  f"{ext} (left) vs matching public image (right), pHash 0")
    with open(os.path.join(a.manifests, "leakage_report.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
