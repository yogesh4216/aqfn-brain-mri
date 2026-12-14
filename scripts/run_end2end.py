"""Stage 5 + 6 (end-to-end models): fine-tune EfficientNet-B0 + head on images, then
evaluate on every held-out set in the same session.

  python scripts/run_end2end.py --runs configs/stage5.jsonl --manifests S1D/data_manifest \
      --out /kaggle/working/stage5 --shard 0 --nshards 3

Training uses only BRISC train/validation (grouped split per seed, nested fractions).
After training, the best-validation checkpoint is evaluated on brisc_test (all 1,000;
clean/sensitivity subsets are taken later from manifest idx lists), bdneuro_eval,
pmram_eval and 12 corrupted copies of brisc_test; fusion models also get the
zero/shuffle interventions on brisc_test. Finished runs (eval_done.json) are skipped.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aqfn import diagnostics as D  # noqa: E402
from aqfn.data.datasets import ImageList, eval_transform, train_transform  # noqa: E402
from aqfn.data.splits import nested_fraction  # noqa: E402
from aqfn.metrics import all_metrics  # noqa: E402
from aqfn.robustness import PARAMS, SEVERITIES, Corruption  # noqa: E402
from aqfn.train import RunConfig, build_model, predict, train_run  # noqa: E402


class Subset(torch.utils.data.Dataset):
    def __init__(self, base, idx):
        self.base, self.idx = base, list(idx)
        self.labels = [base.items[i][1] for i in self.idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x, y, _ = self.base[self.idx[i]]
        return x, y, self.idx[i]


def eval_sets(manifests):
    te = pd.read_csv(os.path.join(manifests, "brisc_test.csv"))
    items = list(zip(te.path, te.label))
    sets = {"brisc_test": ImageList(items, eval_transform())}
    for ext in ("bdneuro", "pmram"):
        p = os.path.join(manifests, f"{ext}_eval.csv")
        if os.path.exists(p):
            e = pd.read_csv(p)
            sets[f"{ext}_eval"] = ImageList(list(zip(e.path, e.label)), eval_transform())
    for kind in PARAMS:
        for s in SEVERITIES:
            sets[f"brisc_test__{kind}_s{s}"] = ImageList(items, eval_transform(),
                                                         pre_transform=Corruption(kind, s, seed=s))
    return sets


def evaluate(cfg, rdir, sets, device, out):
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(rdir, "best.pt"), map_location=device))
    model.eval()
    head = model.head
    has_branch = getattr(head, "branch", None) is not None
    mrows, diag = [], {}
    for name, ds in sets.items():
        for iv in ([None, "zero", "shuffle"] if (has_branch and name == "brisc_test") else [None]):
            head.intervention = iv
            torch.manual_seed(0)
            g = torch.Generator().manual_seed(0)  # random batches for shuffle: test files are class-sorted
            dl = DataLoader(ds, batch_size=64, shuffle=(iv == "shuffle"), generator=g, num_workers=2)
            want = name == "brisc_test" and iv is None
            res = predict(model, dl, device, collect_parts=want)
            probs, y, idx = res[:3]
            parts = res[3] if want else {}
            tag = f"{cfg.run_id()}__{name}" + (f"__{iv}" if iv else "")
            pd.DataFrame(np.c_[idx, y, probs.argmax(1), probs],
                         columns=["idx", "true", "pred", "p0", "p1", "p2", "p3"]).to_csv(
                os.path.join(out, "preds", tag + ".csv"), index=False, float_format="%.6f")
            mrows.append({"run_id": cfg.run_id(), "model": cfg.model, "fraction": cfg.fraction, "seed": cfg.seed,
                          "set": name, "intervention": iv or "none", **all_metrics(probs, y)})
            if parts:
                if "g" in parts:
                    diag.update(D.gate_stats(parts["g"], torch.as_tensor(y)))
                if "q" in parts and "c" in parts:
                    diag["cka_q_c"] = D.linear_cka(parts["q"].numpy(), parts["c"].numpy())
                    diag["cka_q_u"] = D.linear_cka(parts["q"].numpy(), parts["u"].numpy())
                    diag["norm_q"] = float(parts["q"].norm(dim=1).mean())
                    diag["norm_c"] = float(parts["c"].norm(dim=1).mean())
    head.intervention = None
    return mrows, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(os.path.join(a.manifests, "brisc_train.csv"))
    labels, groups = man.label.to_numpy(), man.cluster.to_numpy()
    items = list(zip(man.path, man.label))
    tr_base, ev_base = ImageList(items, train_transform()), ImageList(items, eval_transform())
    sets = eval_sets(a.manifests)
    runs = [json.loads(l) for l in open(a.runs)][a.shard::a.nshards]
    print(f"shard {a.shard}/{a.nshards}: {len(runs)} runs on {device}")
    for k, r in enumerate(runs):
        cfg = RunConfig(**r)
        rdir = os.path.join(a.out, "runs", cfg.run_id())
        done = os.path.join(rdir, "eval_done.json")
        if os.path.exists(done):
            continue
        tr = pd.read_csv(os.path.join(a.manifests, f"split_s{cfg.seed}_train.csv")).idx.to_numpy()
        va = pd.read_csv(os.path.join(a.manifests, f"split_s{cfg.seed}_val.csv")).idx.to_numpy()
        tr = nested_fraction(tr, labels, groups, cfg.fraction, cfg.seed)
        res = train_run(cfg, Subset(tr_base, tr), Subset(ev_base, va), os.path.join(a.out, "runs"),
                        device=device, num_workers=a.workers)
        mrows, diag = evaluate(cfg, rdir, sets, device, a.out)
        pd.DataFrame(mrows).to_csv(os.path.join(rdir, "test_metrics.csv"), index=False)
        json.dump({**res, **diag}, open(done, "w"), indent=2, default=str)
        print(f"[{k + 1}/{len(runs)}] {cfg.run_id()} val_f1={res['best_val_macro_f1']:.4f} "
              f"test_acc={mrows[0]['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
