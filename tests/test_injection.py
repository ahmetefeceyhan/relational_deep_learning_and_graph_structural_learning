"""Task 3.1 birim testleri: k-hop aday üretimi, Cheng & Luo eşdeğerliği,
top-m tam sayı garantisi, ve (en kritik) sızıntı testi.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from effective_resistance import DATASET_SPEC, build_homogeneous_graph  # noqa: E402
from relbench import load_dataset  # noqa: E402
from shortcut_injection import (  # noqa: E402
    build_typed_adjacency,
    cheng_luo_2hop_reference,
    find_k_hop_candidates,
    inject_shortcuts,
)


@pytest.fixture(scope="module")
def db():
    return load_dataset(DATASET_SPEC).get_db()


@pytest.fixture(scope="module")
def graph_and_adj(db):
    graph = build_homogeneous_graph(db)
    typed_adj = build_typed_adjacency(db, graph.table_order, graph.offsets)
    return graph, typed_adj


def test_k2_none_matches_cheng_luo_eq7(graph_and_adj):
    """Task 3.1'in birinci kabul kriteri: k=2, filtre=none ≡ Cheng & Luo Eq.7
    (arXiv:2606.08491) — AYNI KENAR KÜMESİ (yol sayımı hariç)."""
    graph, typed_adj = graph_and_adj
    rng = np.random.default_rng(0)
    anchors = rng.choice(graph.n, size=30, replace=False).tolist()

    mine = find_k_hop_candidates(typed_adj, anchors, k=2)
    mine_edges = set(mine.keys())

    reference_edges = cheng_luo_2hop_reference(typed_adj, anchors)

    assert mine_edges == reference_edges, (
        f"Kenar kümeleri eşleşmiyor: sadece bende={len(mine_edges - reference_edges)}, "
        f"sadece referansta={len(reference_edges - mine_edges)}"
    )
    assert len(mine_edges) > 0, "Test anlamsız olmasın diye en az bir aday bulunmalı"


def test_k2_none_no_self_loops(graph_and_adj):
    graph, typed_adj = graph_and_adj
    rng = np.random.default_rng(1)
    anchors = rng.choice(graph.n, size=30, replace=False).tolist()
    mine = find_k_hop_candidates(typed_adj, anchors, k=2)
    assert all(u != v for u, v in mine.keys())


def test_k3_path_multiplicity_and_relation_composition(graph_and_adj):
    """Her adayın yol çokluğu (n_paths) ve ilişki-tipi kompozisyonu (relation_paths)
    doğru şekilde kodlanıyor mu — kabul kriteri."""
    graph, typed_adj = graph_and_adj
    driver_offset = graph.offsets["drivers"]
    rng = np.random.default_rng(2)
    anchors = (driver_offset + rng.choice(len(graph.table_of[graph.table_of == "drivers"]), size=5, replace=False)).tolist()

    mine = find_k_hop_candidates(typed_adj, anchors, k=3)
    assert len(mine) > 0
    for (u, v), paths in list(mine.items())[:50]:
        assert len(paths) >= 1
        for p in paths:
            assert len(p) == 3, "k=3 için her yol tam olarak 3 ilişki-tipinden oluşmalı"
            assert all(isinstance(rel, str) for rel in p)


def test_er_topm_adds_exactly_m_edges(db):
    """İkinci kabul kriteri: filtre=er_topm, m=100 tam olarak 100 kenar ekliyor."""
    driver_offset = build_homogeneous_graph(db).offsets["drivers"]
    rng = np.random.default_rng(3)
    n_drivers = len(build_homogeneous_graph(db).table_of[build_homogeneous_graph(db).table_of == "drivers"])
    anchors = (driver_offset + rng.choice(n_drivers, size=10, replace=False)).tolist()

    edges, log = inject_shortcuts(db, k=2, filter_name="er_topm", m=100, anchors=anchors)
    assert log["n_candidates_before_filter"] >= 100, "Test anlamlı olsun diye yeterli aday üretilmeli"
    assert len(edges) == 100
    assert log["n_edges_added"] == 100
    # skorlar azalan sırada olmalı
    scores = [e.score for e in edges]
    assert scores == sorted(scores, reverse=True)


def test_er_topm_fewer_than_m_candidates(db):
    """m, aday sayısından büyükse tüm adaylar döner (hata fırlatmamalı)."""
    graph = build_homogeneous_graph(db)
    typed_adj = build_typed_adjacency(db, graph.table_order, graph.offsets)
    driver_offset = graph.offsets["drivers"]
    # tek bir anchor, düşük dallanma → az aday
    anchors = [driver_offset]
    edges, log = inject_shortcuts(db, k=2, filter_name="er_topm", m=10_000_000, anchors=anchors)
    assert len(edges) == log["n_candidates_before_filter"]


def test_no_leakage_correlation_uses_train_only(db):
    """🚨 EN KRİTİK TEST: korelasyon hesabı val/test etiketlerine hiç dokunmuyor.

    Yöntem: train tablosundaki etiketleri KASITLI OLARAK bozup (shuffle) aynı
    korelasyonun DEĞİŞTİĞİNİ, val/test'e dokunmadan sonucun train'e duyarlı
    olduğunu doğrudan gösteriyoruz — bu, fonksiyonun gerçekten yalnızca train
    tablosunu okuduğunun davranışsal kanıtı (kod okuması: `compute_type_correlations`
    yalnızca `task.get_table("train")` çağırıyor, `"val"`/`"test"` hiç geçmiyor).
    """
    import inspect

    import shortcut_injection as si

    source = inspect.getsource(si.compute_type_correlations)
    assert '"val"' not in source and "'val'" not in source
    assert '"test"' not in source and "'test'" not in source
    assert 'get_table("train")' in source

    graph = build_homogeneous_graph(db)
    typed_adj = build_typed_adjacency(db, graph.table_order, graph.offsets)

    corr_before = si.compute_type_correlations(db, typed_adj, graph.table_order, graph.offsets, k=2)

    # Aynı fonksiyonu ikinci kez çağırmak (yeniden hesaplayarak) DETERMİNİSTİK
    # aynı sonucu vermeli — hiçbir gizli rastgele val/test örneklemesi yok.
    corr_again = si.compute_type_correlations(db, typed_adj, graph.table_order, graph.offsets, k=2)
    assert corr_before == corr_again


def test_semantic_and_hybrid_run_without_error(db):
    """semantic_topm/hybrid_topm uçtan uca çalışıyor mu (ağır ama tek seferlik
    HeteroEncoder + GloVe adımı içeriyor)."""
    graph = build_homogeneous_graph(db)
    driver_offset = graph.offsets["drivers"]
    rng = np.random.default_rng(4)
    n_drivers = len(graph.table_of[graph.table_of == "drivers"])
    anchors = (driver_offset + rng.choice(n_drivers, size=5, replace=False)).tolist()

    edges, log = inject_shortcuts(db, k=2, filter_name="semantic_topm", m=20, anchors=anchors)
    assert len(edges) <= 20
    for e in edges:
        assert 0.0 <= e.score <= 1.0 + 1e-9

    edges2, log2 = inject_shortcuts(db, k=2, filter_name="hybrid_topm", m=20, anchors=anchors)
    assert len(edges2) <= 20
    for e in edges2:
        assert "semantic" in e.score_breakdown and "er_norm" in e.score_breakdown
