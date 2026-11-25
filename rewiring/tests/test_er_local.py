"""`solvers/er_local.py`: bileşen-farkında kesin ER ve Rayleigh sınırları — yoğun pseudoinverse ile karşılaştırma."""

import numpy as np
import pytest
import scipy.sparse as sp

from rewiring.solvers.er_local import ComponentER, ball, rayleigh_bounds


def _random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    M = np.triu(rng.random((n, n)) < p, 1)
    M = M | M.T
    return M.astype(float)


def _two_component_graph():
    """Bağlı rastgele graf (40 düğüm) + yıldız adacık (kullanıcı + 3 rozet) + izole düğüm."""
    big = _random_graph(40, 0.15, 0)
    # bağlılığı garanti et: zincir ekle
    for i in range(39):
        big[i, i + 1] = big[i + 1, i] = 1.0
    n = 45
    M = np.zeros((n, n))
    M[:40, :40] = big
    for leaf in (41, 42, 43):
        M[40, leaf] = M[leaf, 40] = 1.0
    return sp.csr_matrix(M)


def _dense_pair(A, u, v):
    """Tüm grafın L⁺'ı (bloklu-köşegen) üzerinden R ve B² — referans."""
    from scipy.sparse.csgraph import connected_components

    _, lab = connected_components(A, directed=False)
    nodes = np.where(lab == lab[u])[0]
    Ad = A.toarray()[np.ix_(nodes, nodes)]
    L = np.diag(Ad.sum(1)) - Ad
    Lp = np.linalg.pinv(L)
    iu, iv = int(np.where(nodes == u)[0][0]), int(np.where(nodes == v)[0][0])
    b = np.zeros(len(nodes))
    b[iu], b[iv] = 1.0, -1.0
    return float(b @ Lp @ b), float(np.sum((Lp @ b) ** 2))


@pytest.mark.parametrize("method", ["splu", "cg", "amg"])
def test_component_er_matches_dense(method):
    A = _two_component_graph()
    cer = ComponentER(A, method=method)
    for u, v in [(0, 5), (3, 39), (40, 41), (41, 43), (12, 12)]:
        r, b2, n_c = cer.pair(u, v)
        if u == v:
            assert r == 0.0 and b2 == 0.0
            continue
        r_ref, b2_ref = _dense_pair(A, u, v)
        assert r == pytest.approx(r_ref, rel=1e-6)
        assert b2 == pytest.approx(b2_ref, rel=1e-6)
        assert n_c == (40 if u < 40 else 4)


def test_star_island_closed_form():
    """Yıldızda merkez–yaprak R=1, yaprak–yaprak R=2."""
    cer = ComponentER(_two_component_graph())
    assert cer.pair(40, 42)[0] == pytest.approx(1.0)
    assert cer.pair(41, 43)[0] == pytest.approx(2.0)


def test_cross_component_is_infinite():
    r, b2, n_c = ComponentER(_two_component_graph()).pair(0, 41)
    assert r == float("inf") and np.isnan(b2) and n_c == -1


def test_rayleigh_bounds_sandwich_exact():
    A = sp.csr_matrix(_random_graph(300, 0.02, 1))
    cer = ComponentER(A)
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(200):
        u = int(rng.integers(300))
        nb2 = ball(A, np.array([u]), 2, cap=10_000)
        nb2 = nb2[nb2 != u]
        if len(nb2) == 0:
            continue
        v = int(rng.choice(nb2))
        exact = cer.pair(u, v)[0]
        prev_gap = np.inf
        for d in (1, 2, 3):
            res = rayleigh_bounds(A, u, v, d, cap=10_000)
            assert res["lower"] <= exact + 1e-9 <= res["upper"] + 2e-9
            gap = res["upper"] - res["lower"]
            assert gap <= prev_gap + 1e-9  # d büyüdükçe aralık daralır
            prev_gap = gap
        checked += 1
    assert checked > 50


def test_rayleigh_whole_component_is_exact():
    A = _two_component_graph()
    res = rayleigh_bounds(A, 41, 43, d=2, cap=100)
    assert res["lower"] == pytest.approx(2.0) and res["upper"] == pytest.approx(2.0)


def test_ball_cap():
    A = _two_component_graph()
    assert rayleigh_bounds(A, 0, 5, d=3, cap=5)["exceeded"] is True
