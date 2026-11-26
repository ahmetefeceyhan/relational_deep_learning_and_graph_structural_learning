"""D0 tanısı: causal walk doğruluğu (yoğun referans) ve leakage (gelecek satırlar çıktıyı değiştirmez)."""

import numpy as np
import pytest
import scipy.sparse as sp

from rewiring.eval.d0_diagnostic import (STATIC, CausalWalker, agreement, assert_proxy_window, candidates,
                                         combined, criteria, select)


def _graph(seed=0, n=60, p=0.08):
    rng = np.random.default_rng(seed)
    M = np.triu(rng.random((n, n)) < p, 1)
    M = (M | M.T).astype(float)
    for i in range(n - 1):  # bağlı
        M[i, i + 1] = M[i + 1, i] = 1.0
    times = rng.integers(0, 100, size=n).astype(np.int64)
    times[:10] = STATIC
    return sp.csr_matrix(M), times


def _dense_masked(A, times, t):
    vis = times < t
    D = A.toarray() * vis[:, None] * vis[None, :]
    return D, vis


@pytest.mark.parametrize("t", [30, 60, 101])
def test_walk_counts_and_ppr_match_dense(t):
    A, times = _graph()
    u, alpha = 0, 0.15
    w = CausalWalker(A, times).walk(u, t, 3, alpha)
    D, vis = _dense_masked(A, times, t)
    e = np.zeros(A.shape[0]); e[u] = 1.0
    deg = D.sum(1)
    P = np.divide(D, deg[:, None], out=np.zeros_like(D), where=deg[:, None] > 0)
    x, p, ppr = e.copy(), e.copy(), {}
    pl = [e.copy()]
    for l in range(1, 4):
        x = x @ D
        p = p @ P
        pl.append(p.copy())
        idx, val = w["counts"][l]
        ref = np.zeros_like(x); ref[idx] = val
        np.testing.assert_allclose(ref, x)
    for k in (1, 2, 3):
        dense = sum(alpha * (1 - alpha) ** l * pl[l] for l in range(k + 1))
        idx, val = w["ppr"][k]
        ref = np.zeros_like(dense); ref[idx] = val
        np.testing.assert_allclose(ref, dense, atol=1e-12)


def test_no_leakage_future_rows_do_not_change_outputs():
    """t'den sonraki satırları (kenar ekle/sil, zaman değiştir) bozmak, t'deki aday/ölçüt/seçimi değiştirmemeli."""
    A, times = _graph(seed=1)
    t, u = 50, 0
    rng = np.random.default_rng(0)

    def run(A_, times_):
        wk = CausalWalker(A_, times_)
        w = wk.walk(u, t, 3, 0.15)
        out = {}
        for k in (2, 3):
            c = candidates(w, u, k, cap=10_000, rng=np.random.default_rng(0))
            cr = criteria(w, wk, c, k, t)
            out[k] = (c, cr, {r: select(r, c, cr, 5, np.random.default_rng(0))
                              for r in ["random", "ppr_high", "walks_high", "recent", "deg_high", "deg_low"]})
        return out

    base = run(A, times)
    future = np.where(times >= t)[0]
    assert len(future) > 5
    M = A.toarray()
    for f in future:  # gelecekteki düğümlere rastgele kenarlar ekle ve zamanlarını değiştir
        for g in rng.choice(A.shape[0], size=5, replace=False):
            M[f, g] = M[g, f] = 1.0
    times2 = times.copy()
    times2[future] = rng.integers(t, 1000, size=len(future))
    pert = run(sp.csr_matrix(M), times2)
    for k in (2, 3):
        np.testing.assert_array_equal(base[k][0], pert[k][0])
        for name in base[k][1]:
            np.testing.assert_array_equal(base[k][1][name], pert[k][1][name])
        for r in base[k][2]:
            np.testing.assert_array_equal(base[k][2][r], pert[k][2][r])


def test_candidates_are_visible_and_exclude_neighbors():
    A, times = _graph(seed=2)
    t, u = 40, 3
    wk = CausalWalker(A, times)
    w = wk.walk(u, t, 3, 0.15)
    for k in (2, 3):
        c = candidates(w, u, k, 10_000, np.random.default_rng(0))
        assert np.all(times[c] < t)
        assert u not in c and not np.isin(c, w["n1"]).any()


def test_invisible_anchor_returns_none():
    A, times = _graph()
    times[5] = 90
    assert CausalWalker(A, times).walk(5, 50, 2, 0.15) is None


def test_proxy_window_assert():
    assert_proxy_window(np.array([10, 20]), 5, 25)
    with pytest.raises(AssertionError):
        assert_proxy_window(np.array([10, 21]), 5, 25)


def test_agreement_rules():
    ci = lambda lo, hi: (lo, hi)
    assert agreement({"a": ci(0.1, 0.2), "b": ci(-0.1, 0.1)}, {"a": ci(0.05, 0.1), "b": ci(-1, -0.5)}) == "uyumlu"
    assert agreement({"a": ci(0.1, 0.2)}, {"a": ci(-0.2, -0.1)}) == "çelişkili"
    assert agreement({"a": ci(-0.1, 0.2)}, {"a": ci(0.1, 0.2)}) == "belirsiz"
    assert combined({"x": ["uyumlu"], "y": ["uyumlu", "belirsiz"]}).startswith("1")
    assert combined({"x": ["çelişkili", "çelişkili"], "y": ["uyumlu"]}).startswith("2")
