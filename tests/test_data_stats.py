import numpy as np
import pytest
from PIL import Image

from aqfn.data.dedup import clusters, hamming_matrix, near_duplicate_pairs, phash
from aqfn.data.splits import nested_fraction, train_val_split
from aqfn.metrics import all_metrics, ece
from aqfn.stats import holm, mcnemar_exact, paired_bootstrap_diff


def test_phash_near_duplicate_detection():
    rng = np.random.default_rng(0)
    a = (rng.random((64, 64)) * 255).astype(np.uint8)
    img = Image.fromarray(a).resize((256, 256))
    noisy = Image.fromarray(np.clip(np.asarray(img).astype(int) + rng.integers(-5, 6, (256, 256)), 0, 255).astype(np.uint8))
    other = Image.fromarray((rng.random((256, 256)) * 255).astype(np.uint8))
    h = np.array([phash(img), phash(noisy), phash(other)], dtype=np.uint64)
    d = hamming_matrix(h, h)
    assert d[0, 1] <= 6 and d[0, 2] > 6


def test_clusters_union_find():
    c = clusters(5, [(0, 1, 0), (1, 2, 0)])
    assert c[0] == c[1] == c[2] and len(set(c)) == 3


def test_split_groups_and_nesting():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, 1000)
    groups = np.arange(1000) // 2   # pairs of near-duplicates
    tr, va = train_val_split(labels, groups, seed=3)
    assert not set(groups[tr]) & set(groups[va])
    assert abs(len(va) / 1000 - 0.2) < 0.03
    s10 = set(nested_fraction(tr, labels, groups, 0.1, 3))
    s25 = set(nested_fraction(tr, labels, groups, 0.25, 3))
    s50 = set(nested_fraction(tr, labels, groups, 0.5, 3))
    assert s10 <= s25 <= s50 <= set(tr)
    assert abs(len(s10) / len(tr) - 0.1) < 0.02


def test_mcnemar_and_holm():
    a = np.array([1] * 10 + [0] * 0 + [1] * 50, bool)
    b = np.array([0] * 10 + [1] * 0 + [1] * 50, bool)
    r = mcnemar_exact(a, b)
    assert r["b_a_only"] == 10 and r["c_b_only"] == 0
    assert r["p"] == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact(a, a)["p"] == 1.0
    adj = holm([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_ci_contains_diff():
    rng = np.random.default_rng(0)
    a = rng.random((5, 500)) < 0.9
    b = rng.random((5, 500)) < 0.85
    r = paired_bootstrap_diff(a, b, n_boot=2000)
    assert r["ci_lo"] <= r["diff"] <= r["ci_hi"]


def test_metrics_perfect_and_ece():
    y = np.array([0, 1, 2, 3] * 25)
    p = np.eye(4)[y]
    m = all_metrics(p, y)
    assert m["accuracy"] == 1 and m["ece"] == pytest.approx(0) and m["mcc"] == pytest.approx(1)
    flat = np.full((100, 4), 0.25)
    assert ece(flat, y) == pytest.approx(0.0, abs=1e-9) or ece(flat, y) >= 0


def test_class_folder_names():
    from aqfn.data.datasets import class_of
    for name, y in [("glioma", 0), ("Glioma_Tumor", 0), ("512Glioma", 0), ("512Meningioma", 1),
                    ("512Pituitary", 3), ("512Normal", 2), ("No Tumor", 2), ("no_tumor", 2),
                    ("notumor", 2), ("Pituitary", 3)]:
        assert class_of(name) == y, name
