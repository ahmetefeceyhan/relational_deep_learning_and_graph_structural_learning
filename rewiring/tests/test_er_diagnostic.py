"""`eval/er_diagnostic.py`: aday kümesi mevcut hatla aynı mı, istatistik yardımcıları doğru mu."""

import numpy as np
import pytest
import scipy.sparse as sp

from rewiring.eval.er_diagnostic import (
    bootstrap_delta, khop_targets, m2_verdict, m3_viable, quantile_bins, relevance, sample_pairs, spearman,
)
from rewiring.rewiring.shortcut_injection import find_k_hop_candidates


def _graph(n=60, p=0.06, seed=0):
    rng = np.random.default_rng(seed)
    M = np.triu(rng.random((n, n)) < p, 1)
    M = M | M.T
    A = sp.csr_matrix(M.astype(float))
    typed = {}
    for i, j in zip(*A.nonzero()):
        typed.setdefault(int(i), []).append((int(j), "r"))
    return A, typed


@pytest.mark.parametrize("k", [2, 3])
def test_khop_targets_matches_find_k_hop_candidates(k):
    A, typed = _graph()
    anchors = list(range(0, 60, 3))
    ref = find_k_hop_candidates(typed, anchors, k)
    for u in anchors:
        expected = sorted(v for (a, v) in ref if a == u)
        assert khop_targets(A, u, k).tolist() == expected


def test_sample_pairs_uniform_subset_and_all():
    A, typed = _graph()
    anchors = list(range(0, 60, 2))
    ref = {(u, v) for (u, v) in find_k_hop_candidates(typed, anchors, 3)}
    u, v, total = sample_pairs(A, anchors, 3, n_pairs=10**9, seed=0)
    assert total == len(ref) and set(zip(u.tolist(), v.tolist())) == ref
    u2, v2, _ = sample_pairs(A, anchors, 3, n_pairs=50, seed=1)
    assert len(u2) == 50 and set(zip(u2.tolist(), v2.tolist())) <= ref


def test_quantile_bins_equal_sizes():
    b = quantile_bins(np.random.default_rng(0).random(1000), 5)
    assert np.bincount(b).tolist() == [200] * 5
    assert quantile_bins(np.array([3.0, 1.0, 2.0]), 3).tolist() == [2, 0, 1]


def test_spearman_basic():
    x = np.arange(10.0)
    assert spearman(x, x ** 3) == pytest.approx(1.0)
    assert np.isnan(spearman(x, np.ones(10)))


def test_relevance_and_bootstrap_detect_planted_effect():
    """Yüksek-skor diliminde özellik etiketle ilişkisiz, düşük-skor diliminde ilişkili → Δ < 0, GA < 0."""
    rng = np.random.default_rng(0)
    n = 4000
    anchor = rng.integers(0, 200, size=n)
    y_anchor = rng.random(200)
    y = y_anchor[anchor]
    score = rng.random(n)
    bins = quantile_bins(score, 5)
    x = np.where(bins == 0, y + 0.1 * rng.standard_normal(n), rng.standard_normal(n))
    feats = {"t": np.column_stack([x, rng.standard_normal(n)])}
    table = np.array(["t"] * n, dtype=object)
    s_low, cov, _ = relevance(np.where(bins == 0)[0], table, feats, y, min_pairs=30)
    s_high, _, _ = relevance(np.where(bins == 4)[0], table, feats, y, min_pairs=30)
    assert s_low > 0.8 and s_high < 0.2 and cov == 1.0
    point, lo, hi = bootstrap_delta(bins, anchor, table, feats, y, 30, n_boot=200, seed=0, top=4)
    assert point < 0 and hi < 0
    assert m2_verdict(lo, hi) == "yüksek ER daha alakasız"


def test_relevance_skips_tables_without_features():
    table = np.array(["a"] * 50 + ["b"] * 50, dtype=object)
    y = np.random.default_rng(0).random(100)
    feats = {"a": np.column_stack([y]), "b": None}
    s, cov, per = relevance(np.arange(100), table, feats, y, min_pairs=30)
    assert s == pytest.approx(1.0) and cov == pytest.approx(0.5) and np.isnan(per["b"][0])


def test_verdicts():
    assert m2_verdict(0.01, 0.2) == "yüksek ER daha alakalı"
    assert m2_verdict(-0.1, 0.1) == "ayırt edilemez"
    ok, share = m3_viable(np.array([True, True, False, True]), np.array([0.05, 0.2, np.nan, 0.0]), 0.10, 0.9)
    assert share == pytest.approx(0.5) and ok is False
