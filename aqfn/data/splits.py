"""Stratified, cluster-grouped train/validation splits and nested data fractions.

Near-duplicate clusters (from dedup.clusters) never span train and validation.
Fractions are nested: the 10% subset is contained in the 25% subset, and so on,
for a given seed (as in Study 1).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def train_val_split(labels, groups, seed, val_fraction=0.2):
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    n_splits = int(round(1 / val_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(np.zeros(len(labels)), labels, groups))
    return np.sort(tr), np.sort(va)


def nested_fraction(train_idx, labels, groups, fraction, seed):
    """Stratified subset of train_idx of size ~fraction, nested across fractions.

    Clusters are kept whole: the class-wise random order is over clusters.
    """
    if fraction >= 1.0:
        return np.sort(np.asarray(train_idx))
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    rng = np.random.RandomState(seed + 7919)
    chosen = []
    for c in np.unique(labels[train_idx]):
        idx_c = [i for i in train_idx if labels[i] == c]
        gs = list(dict.fromkeys(groups[idx_c]))
        rng.shuffle(gs)  # fixed order per seed => nested
        target = int(round(fraction * len(idx_c)))
        members = {}
        for i in idx_c:
            members.setdefault(groups[i], []).append(i)
        got = []
        for g in gs:
            if len(got) >= target:
                break
            got.extend(members[g])
        chosen.extend(got)
    return np.sort(np.array(chosen))
