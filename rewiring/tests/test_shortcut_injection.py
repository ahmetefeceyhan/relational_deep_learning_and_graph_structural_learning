"""Skorlama hattı (`rewiring/shortcut_injection.py`), gerçek rel-f1 verisiyle.

- Legacy `tests/test_injection.py`'nin taşınmış testleri (Cheng & Luo Eq.7 eşleşmesi, k=3 yol metadata'sı,
  top-m sözleşmesi, sızıntı koruması).
- Eşdeğerlik: taşınan modül, legacy `experiments/shortcut_injection.py` ile aynı (u, v, skor) dizisini
  üretiyor. Hafta 2 profili legacy hattını ölçüyor; bu test ölçtüğümüz şeyin o hat olduğunu sabitler.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from relbench import load_dataset
from torch_frame.config.text_embedder import TextEmbedderConfig

from rewiring.data.missing import STRATEGY_MEDIAN_MODE_MASK, make_graph, stable_stype_proposal
from rewiring.data.text_embedder import GloveTextEmbedding
from rewiring.rewiring import shortcut_injection as si
from rewiring.solvers.effective_resistance import build_homogeneous_graph

REPO = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO / ".cache" / "relbench_examples" / "rel-f1"
LEGACY_EXP = REPO / "legacy" / "experiments"

pytestmark = pytest.mark.skipif(not CACHE_ROOT.exists(), reason="rel-f1 cache'i yok")


@pytest.fixture(scope="module")
def env():
    dataset = load_dataset("rel-f1")
    task = dataset.load_task("driver-top3")
    db = dataset.get_db()
    graph = build_homogeneous_graph(db)
    typed_adj = si.build_typed_adjacency(db, graph.table_order, graph.offsets)
    return types.SimpleNamespace(dataset=dataset, task=task, db=db, graph=graph, typed_adj=typed_adj)


@pytest.fixture(scope="module")
def materialized(env):
    data, col_stats_dict, _ = make_graph(
        env.db,
        col_to_stype_dict=stable_stype_proposal(env.db),
        text_embedder_cfg=TextEmbedderConfig(text_embedder=GloveTextEmbedding(device="cpu"), batch_size=256),
        cache_root=CACHE_ROOT,
        remove_columns=env.task.hidden_columns(),
        train_cutoff=env.dataset.val_timestamp,
        strategy=STRATEGY_MEDIAN_MODE_MASK,
    )
    return data, col_stats_dict


def _driver_anchors(env, n, seed):
    rng = np.random.default_rng(seed)
    n_drivers = int((env.graph.table_of == "drivers").sum())
    return (env.graph.offsets["drivers"] + rng.choice(n_drivers, size=n, replace=False)).tolist()


def _train_driver_anchors(env, n):
    """Train'de etiketi olan ilk n sürücü (rel-f1 train'inde yalnızca 92 sürücü var; rastgele anchor'ların
    çoğu dışarıda kalır ve korelasyon bileşeni boş çıkar)."""
    labels = env.task.get_table("train").df.groupby(env.task.entity_col)[env.task.target_col].mean()
    return [env.graph.offsets["drivers"] + int(d) for d in labels.index[:n]]


# --- legacy testleri (taşındı) ---------------------------------------------------------------

def test_k2_none_matches_cheng_luo_eq7(env):
    anchors = np.random.default_rng(0).choice(env.graph.n, size=30, replace=False).tolist()
    mine = set(si.find_k_hop_candidates(env.typed_adj, anchors, k=2))
    assert mine == si.cheng_luo_2hop_reference(env.typed_adj, anchors)
    assert len(mine) > 0


def test_k2_none_no_self_loops(env):
    anchors = np.random.default_rng(1).choice(env.graph.n, size=30, replace=False).tolist()
    assert all(u != v for u, v in si.find_k_hop_candidates(env.typed_adj, anchors, k=2))


def test_k3_path_multiplicity_and_relation_composition(env):
    mine = si.find_k_hop_candidates(env.typed_adj, _driver_anchors(env, 5, 2), k=3)
    assert len(mine) > 0
    for _, paths in list(mine.items())[:50]:
        assert len(paths) >= 1
        assert all(len(p) == 3 and all(isinstance(r, str) for r in p) for p in paths)


def test_er_topm_adds_exactly_m_edges(env):
    edges, log = si.inject_shortcuts(env.db, env.task, k=2, filter_name="er_topm", m=100,
                                     anchors=_driver_anchors(env, 10, 3))
    assert log["n_candidates_before_filter"] >= 100
    assert len(edges) == log["n_edges_added"] == 100
    scores = [e.score for e in edges]
    assert scores == sorted(scores, reverse=True)


def test_er_topm_fewer_than_m_candidates(env):
    edges, log = si.inject_shortcuts(env.db, env.task, k=2, filter_name="er_topm", m=10_000_000,
                                     anchors=[env.graph.offsets["drivers"]])
    assert len(edges) == log["n_candidates_before_filter"]


def test_no_leakage_correlation_uses_train_only(env, monkeypatch):
    """🚨 Korelasyon yalnızca train etiketlerini okur: train dışı bir split istenirse test patlar."""
    real_get_table = env.task.get_table

    def train_only(split, *a, **kw):
        assert split == "train", f"compute_type_correlations '{split}' split'ini okudu"
        return real_get_table(split, *a, **kw)

    anchors = _train_driver_anchors(env, 20)
    monkeypatch.setattr(env.task, "get_table", train_only)
    args = (env.db, env.task, env.typed_adj, env.graph.table_order, env.graph.offsets)
    first = si.compute_type_correlations(*args, k=2, anchors=anchors)
    assert first == si.compute_type_correlations(*args, k=2, anchors=anchors)  # deterministik
    assert any(col is not None for col, _ in first.values())  # boş geçmesin


# --- legacy ile eşdeğerlik ------------------------------------------------------------------

@pytest.fixture
def legacy_si(materialized):
    """Legacy modülü, `run_baseline` yerine aynı materyalize grafı veren bir stub ile yükler."""
    data, col_stats_dict = materialized
    names = ("run_baseline", "effective_resistance", "shortcut_injection")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.modules["run_baseline"] = types.SimpleNamespace(data=data, col_stats_dict=col_stats_dict)
    sys.path.insert(0, str(LEGACY_EXP))
    try:
        import shortcut_injection as legacy  # noqa: PLC0415

        legacy.DATASET_SPEC = "rel-f1"  # legacy HF yolu yerine yerel kayıt adı (aynı veri seti)
        yield legacy
    finally:
        sys.path.remove(str(LEGACY_EXP))
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def test_hybrid_scores_identical_to_legacy(env, materialized, legacy_si):
    data, col_stats_dict = materialized
    anchors = _train_driver_anchors(env, 3)
    ours, log = si.inject_shortcuts(env.db, env.task, k=3, filter_name="hybrid_topm", m=None, anchors=anchors,
                                    data=data, col_stats_dict=col_stats_dict,
                                    embed_batch_rows=1000)  # parçalı yol; legacy tek çağrı
    theirs, log_l = legacy_si.inject_shortcuts(env.db, k=3, filter_name="hybrid_topm", m=None, anchors=anchors)

    assert log == log_l and log["n_candidates_before_filter"] > 1000
    assert [(e.u, e.v) for e in ours] == [(e.u, e.v) for e in theirs]
    np.testing.assert_array_equal([e.score for e in ours], [e.score for e in theirs])
    for key in ("er_raw", "cos_norm", "corr_norm"):
        np.testing.assert_array_equal([e.score_breakdown[key] for e in ours],
                                      [e.score_breakdown[key] for e in theirs])
    assert any(e.score_breakdown["corr_norm"] > 0 for e in ours)  # korelasyon bileşeni boş değil


def test_chunked_embeddings_match_single_call(env, materialized):
    """Parça boyutu çıktıyı değiştirmez: 1000'lik parçalar = tek parça (en büyük tablodan büyük)."""
    data, col_stats_dict = materialized
    args = (data, col_stats_dict, env.graph.table_order, env.graph.offsets, env.graph.n)
    max_rows = max(data[t].tf.num_rows for t in env.graph.table_order)
    assert max_rows > 1000  # parçalama gerçekten devrede
    seen = []
    chunked = si.compute_initial_embeddings(*args, batch_rows=1000, progress=lambda d, t, w: seen.append((d, t)))
    single = si.compute_initial_embeddings(*args, batch_rows=max_rows)
    assert chunked.dtype == np.float32 and chunked.shape == (env.graph.n, 32)
    np.testing.assert_array_equal(chunked, single)
    assert seen[-1] == (env.graph.n, env.graph.n)


def test_embeddings_require_batch_rows(env, materialized):
    data, col_stats_dict = materialized
    with pytest.raises(ValueError, match="embed_batch_rows"):
        si.prepare_context(env.db, "semantic_topm", data=data, col_stats_dict=col_stats_dict, full_graph=env.graph)
    with pytest.raises(ValueError, match="pozitif"):
        si.compute_initial_embeddings(data, col_stats_dict, env.graph.table_order, env.graph.offsets, env.graph.n,
                                      batch_rows=0)


# --- vektörleştirme eşdeğerliği (Hafta 2 sonrası) ----------------------------------------------
# Aşağıdaki iki referans, vektörleştirmeden önceki (legacy'den birebir taşınmış) döngülerin kopyasıdır.

def _type_corr_reference(db, task, typed_adj, table_order, offsets, k, anchors):
    train_df = task.get_table("train").df
    driver_label = train_df.groupby(task.entity_col)[task.target_col].mean()
    driver_offset = offsets[task.entity_table]
    ids = {a - driver_offset for a in anchors}
    driver_label = driver_label[driver_label.index.isin(ids)]
    out = {}
    for t in [t for t in table_order if t != task.entity_table]:
        df = db.table_dict[t].df
        numeric_cols = [c for c in df.columns if df[c].dtype.kind in "fi" and c != db.table_dict[t].pkey_col]
        if not numeric_cols:
            out[t] = (None, 0.0)
            continue
        candidates = si.find_k_hop_candidates(typed_adj, anchors=[driver_offset + int(d) for d in driver_label.index], k=k)
        t_offset, t_end = offsets[t], offsets[t] + len(df)
        pairs_by_col = {c: [] for c in numeric_cols}
        for (u, v), _ in candidates.items():
            if not (t_offset <= v < t_end):
                continue
            driver_id = u - driver_offset
            if driver_id not in driver_label.index:
                continue
            y = float(driver_label.loc[driver_id])
            row = df.iloc[v - t_offset]
            for c in numeric_cols:
                val = row[c]
                if val is not None and val == val:
                    pairs_by_col[c].append((float(val), y))
        best_col, best_r = None, 0.0
        for c, pairs in pairs_by_col.items():
            if len(pairs) < 5:
                continue
            xs, ys = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            if xs.std() == 0 or ys.std() == 0:
                continue
            r = float(np.corrcoef(xs, ys)[0, 1])
            if abs(r) > abs(best_r):
                best_col, best_r = c, r
        out[t] = (best_col, best_r)
    return out


def _corr_raw_reference(db, graph, edges, type_corr):
    corr_raw = np.zeros(len(edges))
    for i, e in enumerate(edges):
        v_table = graph.table_of[e.v]
        col, r = type_corr.get(v_table, (None, 0.0))
        if col is None:
            continue
        val = db.table_dict[v_table].df.iloc[e.v - graph.offsets[v_table]][col]
        col_series = db.table_dict[v_table].df[col].astype(float)
        mu, sigma = col_series.mean(), col_series.std()
        if sigma == 0 or val != val:
            continue
        corr_raw[i] = r * ((float(val) - mu) / sigma)
    return corr_raw


def test_vectorized_type_correlations_match_reference(env):
    anchors = _train_driver_anchors(env, 30)
    args = (env.db, env.task, env.typed_adj, env.graph.table_order, env.graph.offsets)
    ours = si.compute_type_correlations(*args, k=3, anchors=anchors)
    ref = _type_corr_reference(*args, k=3, anchors=anchors)
    assert ours == ref and sum(col is not None for col, _ in ours.values()) >= 2


def test_vectorized_corr_score_matches_reference(env, materialized):
    data, col_stats_dict = materialized
    anchors = _train_driver_anchors(env, 30)
    ctx = si.prepare_context(env.db, "semantic_topm", data=data, col_stats_dict=col_stats_dict,
                             full_graph=env.graph, embed_batch_rows=4096)
    edges, _ = si.score_candidates(ctx, env.db, env.task, 3, "semantic_topm", None, anchors)
    type_corr = si.compute_type_correlations(env.db, env.task, env.typed_adj, env.graph.table_order,
                                             env.graph.offsets, k=3, anchors=anchors)
    ref = si._minmax_norm(np.abs(_corr_raw_reference(env.db, env.graph, edges, type_corr)))
    ours = np.array([e.score_breakdown["corr_norm"] for e in edges])
    assert len(edges) > 10_000 and (ours > 0).any()
    np.testing.assert_array_equal(ours, ref)
