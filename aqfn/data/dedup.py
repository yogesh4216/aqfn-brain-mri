"""Perceptual hashing (DCT pHash, 64-bit) and near-duplicate clustering.

Implemented with PIL + numpy + scipy so no extra dependency is needed.
Two images are near-duplicates when the Hamming distance of their hashes is
<= ``threshold`` (default 6 of 64 bits).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dctn


def phash(img: Image.Image, hash_size=8, highfreq_factor=4) -> np.uint64:
    size = hash_size * highfreq_factor
    a = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm="ortho")[:hash_size, :hash_size]
    med = np.median(d.ravel()[1:])
    bits = (d > med).ravel()
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | np.uint64(int(b))
    return v


def phash_file(path) -> int:
    with Image.open(path) as im:
        return int(phash(im))


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 hash arrays (len(a), len(b))."""
    x = np.bitwise_xor(a[:, None].astype(np.uint64), b[None, :].astype(np.uint64))
    # popcount via byte view lookup
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def near_duplicate_pairs(a, b=None, threshold=6, block=2048):
    """Yield (i, j, dist) with dist <= threshold. If b is None, pairs within a (i < j)."""
    a = np.asarray(a, dtype=np.uint64)
    same = b is None
    b = a if same else np.asarray(b, dtype=np.uint64)
    for s in range(0, len(a), block):
        d = hamming_matrix(a[s:s + block], b)
        ii, jj = np.nonzero(d <= threshold)
        for i, j in zip(ii, jj):
            gi = s + i
            if same and j <= gi:
                continue
            yield int(gi), int(j), int(d[i, j])


def clusters(n, pairs):
    """Union-find over index pairs -> cluster id per item."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, *_ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])
