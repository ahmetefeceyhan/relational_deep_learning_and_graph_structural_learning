"""Task 2.1 birim testi: sparse çözücü vs naif O(n³) effective resistance.

Bu bir DOĞRULUK testidir, yaklaşıklık testi değil (Karar D3) — 500 düğümlük
bağlı bir alt-grafta sparse (grounded Laplacian + splu) ve naif (dense
pseudoinverse) yöntemlerin `rtol < 1e-6` ile TAM eşleşmesi beklenir.

Ağ erişimi gerektirir (rel-f1 indirilir/cache'ten okunur).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from effective_resistance import (  # noqa: E402
    DATASET_SPEC,
    EffectiveResistanceSolver,
    bfs_connected_subset,
    build_homogeneous_graph,
    build_laplacian,
    induced_subgraph,
    naive_dense_resistance,
    naive_dense_resistance_and_biharmonic,
)
from relbench import load_dataset  # noqa: E402


@pytest.fixture(scope="module")
def small_connected_graph():
    ds = load_dataset(DATASET_SPEC)
    db = ds.get_db()
    full_graph = build_homogeneous_graph(db)
    node_ids = bfs_connected_subset(full_graph, start=0, size=500)
    return induced_subgraph(full_graph, node_ids)


def test_subgraph_is_connected(small_connected_graph):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = small_connected_graph
    src, dst = graph.edge_index
    adj = coo_matrix((np.ones(len(src)), (src, dst)), shape=(graph.n, graph.n))
    n_components, _ = connected_components(adj, directed=False)
    assert n_components == 1, "BFS alt-grafı bağlı olmalı (naif pinv tanımsız kalmasın)"


def test_sparse_matches_naive_exact(small_connected_graph):
    """rtol<1e-6: yaklaşıklık testi değil, doğruluk testi (plan.md Task 2.1)."""
    graph = small_connected_graph
    L = build_laplacian(graph)
    solver = EffectiveResistanceSolver(L, ground=0)

    rng = np.random.default_rng(42)
    pairs = [(int(rng.integers(0, graph.n)), int(rng.integers(0, graph.n))) for _ in range(50)]
    pairs = [(u, v) for u, v in pairs if u != v][:30]

    sparse_r = np.array([solver.resistance(u, v) for u, v in pairs])
    naive_r = naive_dense_resistance(graph, pairs)

    np.testing.assert_allclose(sparse_r, naive_r, rtol=1e-6, atol=1e-9)


def test_biharmonic_matches_naive_exact(small_connected_graph):
    """Task 2.2: B_uv² ve ΔR_tot = n·B_uv²/(1+R_uv) (Black et al. 2023, Theorem 4.1)."""
    graph = small_connected_graph
    L = build_laplacian(graph)
    solver = EffectiveResistanceSolver(L, ground=0)

    rng = np.random.default_rng(99)
    pairs = [(int(rng.integers(0, graph.n)), int(rng.integers(0, graph.n))) for _ in range(50)]
    pairs = [(u, v) for u, v in pairs if u != v][:30]

    sparse_r = np.array([solver.resistance_and_biharmonic_sq(u, v)[0] for u, v in pairs])
    sparse_b = np.array([solver.resistance_and_biharmonic_sq(u, v)[1] for u, v in pairs])
    naive_r, naive_b = naive_dense_resistance_and_biharmonic(graph, pairs)

    np.testing.assert_allclose(sparse_r, naive_r, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(sparse_b, naive_b, rtol=1e-6, atol=1e-9)

    scores = np.array([solver.shortcut_score(u, v) for u, v in pairs])
    expected_scores = graph.n * naive_b / (1.0 + naive_r)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-6, atol=1e-9)
    assert np.all(scores >= -1e-9), "ΔR_tot negatif olamaz (B_uv² >= 0, 1+R_uv > 0)"


def test_resistance_is_nonnegative_and_symmetric(small_connected_graph):
    graph = small_connected_graph
    L = build_laplacian(graph)
    solver = EffectiveResistanceSolver(L, ground=0)

    rng = np.random.default_rng(7)
    for _ in range(20):
        u, v = int(rng.integers(0, graph.n)), int(rng.integers(0, graph.n))
        r_uv = solver.resistance(u, v)
        r_vu = solver.resistance(v, u)
        assert r_uv >= -1e-9
        assert abs(r_uv - r_vu) < 1e-9


def test_direct_edge_has_smaller_resistance_than_two_hop_path(small_connected_graph):
    """Sağlık kontrolü: doğrudan bağlı komşuların R_uv'si, 2-hop uzaklıktakinden küçük olmalı."""
    graph = small_connected_graph
    L = build_laplacian(graph)
    solver = EffectiveResistanceSolver(L, ground=0)

    src, dst = graph.edge_index
    adjacency: dict[int, set[int]] = {}
    for s, d in zip(src.tolist(), dst.tolist()):
        adjacency.setdefault(s, set()).add(d)

    direct_pair = None
    two_hop_pair = None
    for u, neighbors in adjacency.items():
        for w in neighbors:
            for v in adjacency.get(w, ()):
                if v != u and v not in neighbors:
                    direct_pair = (u, w)
                    two_hop_pair = (u, v)
                    break
            if two_hop_pair:
                break
        if two_hop_pair:
            break

    assert direct_pair is not None and two_hop_pair is not None, "test grafında uygun bir üçlü bulunamadı"
    assert solver.resistance(*direct_pair) < solver.resistance(*two_hop_pair)
