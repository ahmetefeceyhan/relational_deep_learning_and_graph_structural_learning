"""S1: varlık grafı, causal öznitelikler (leakage perturbation), bölmeler ve scorer'ın dilim assert'i."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rewiring.eval.s1_scorer import (Context, EntityGraph, base_vector, block, eval_cut, fit_scaler,
                                     pair_features, split_indices, train_scorer)

DAY = 86400


def _tbl(df, pkey, fks, time_col):
    return SimpleNamespace(df=df, pkey_col=pkey, fkey_col_to_pkey_table=fks, time_col=time_col)


def _db(seed=0, n_drivers=8, n_races=12, n_results=60, extra_future=None):
    rng = np.random.default_rng(seed)
    circuits = pd.DataFrame({"circuitId": np.arange(3), "alt": rng.normal(size=3)})
    drivers = pd.DataFrame({"driverId": np.arange(n_drivers), "h": rng.normal(size=n_drivers)})
    rdates = pd.to_datetime("2000-01-01") + pd.to_timedelta(np.arange(n_races) * 10, unit="D")
    races = pd.DataFrame({"raceId": np.arange(n_races), "circuitId": rng.integers(0, 3, n_races),
                          "round": np.arange(n_races, dtype=float), "date": rdates})
    rid = rng.integers(0, n_races, n_results)
    results = pd.DataFrame({"resultId": np.arange(n_results), "raceId": rid,
                            "driverId": rng.integers(0, n_drivers, n_results),
                            "pts": rng.normal(size=n_results), "date": rdates[rid]})
    if extra_future is not None:
        results = pd.concat([results, extra_future], ignore_index=True)
        results["resultId"] = np.arange(len(results))
    td = {
        "circuits": _tbl(circuits, "circuitId", {}, None),
        "drivers": _tbl(drivers, "driverId", {}, None),
        "races": _tbl(races, "raceId", {"circuitId": "circuits"}, "date"),
        "results": _tbl(results, "resultId", {"raceId": "races", "driverId": "drivers"}, "date"),
    }
    return SimpleNamespace(table_dict=td)


def _sec(s):
    return int(pd.Timestamp(s).value // 10**9)


def test_real_and_link_tables_and_edges():
    db = _db()
    G = EntityGraph(db)
    assert G.real == ["circuits", "drivers", "races"] and G.link == ["results"]
    res = db.table_dict["results"].df
    pairs = {(G.offsets["drivers"] + d, G.offsets["races"] + r) for d, r in zip(res.driverId, res.raceId)}
    got = {(min(a, b), max(a, b)) for a, b in zip(G.ea, G.eb)}
    for p in pairs:
        assert (min(p), max(p)) in got
    assert np.all(np.diff(G.et) >= 0)


def _features(db, t, u_local=0, candidates="two_hop"):
    G = EntityGraph(db)
    rs = 365 * DAY
    scaler = fit_scaler(G.summaries(t, rs)[0])
    ctx = Context(G, t, rs, scaler, 0.15, 3)
    text = np.eye(G.n)[:, :5]
    u = G.offsets["drivers"] + u_local
    cand, phi, raw = pair_features(ctx, u, text, 1000, np.random.default_rng(0), candidates)
    return cand, phi, raw, base_vector(ctx, u), block(ctx, cand)


@pytest.mark.parametrize("candidates", ["two_hop", "direct_and_two_hop"])
def test_no_leakage_future_rows_do_not_change_outputs(candidates):
    t = _sec("2000-03-01")
    ref = _features(_db(), t, candidates=candidates)
    # gelecekte (≥ t) yeni sonuç satırları ekle: aday/öznitelik/özet değişmemeli
    fut = pd.DataFrame({"resultId": 0, "raceId": [8, 9, 10, 11, 11], "driverId": [0, 0, 1, 2, 3],
                        "pts": [99.0] * 5,
                        "date": pd.to_datetime("2000-01-01") + pd.to_timedelta([80, 90, 100, 110, 110], unit="D")})
    assert (fut["date"] >= pd.Timestamp("2000-03-01")).all()
    got = _features(_db(extra_future=fut), t, candidates=candidates)
    np.testing.assert_array_equal(ref[0], got[0])
    for a, b in zip(ref[1:], got[1:]):
        if isinstance(a, dict):
            for k in a:
                np.testing.assert_allclose(a[k], b[k])
        else:
            np.testing.assert_allclose(a, b, equal_nan=True)


def test_candidates_are_two_hop_non_neighbors():
    t = _sec("2000-04-15")
    db = _db(seed=3)
    G = EntityGraph(db)
    cand, phi, raw, *_ = _features(db, t)
    A, *_ = G.adjacency(t)
    u = G.offsets["drivers"]
    nbr = set(np.where(A[u] > 0)[0])
    two = set(np.where((A[u] @ A) > 0)[0])
    assert set(cand) == (two - nbr - {u})
    assert phi.shape[0] == len(cand)


def test_direct_and_two_hop_candidates_and_features():
    t = _sec("2000-04-15")
    db = _db(seed=3)
    G = EntityGraph(db)
    cand, phi, *_ = _features(db, t, candidates="direct_and_two_hop")
    cand2, phi2, *_ = _features(db, t)
    A, W, L, vis = G.adjacency(t)
    u = G.offsets["drivers"]
    nbr = set(np.where(A[u] > 0)[0])
    two = set(np.where((A[u] @ A) > 0)[0])
    assert nbr and set(cand) == ((two | nbr) - {u})
    assert phi.shape[1] == phi2.shape[1] + 3
    is_direct = np.isin(cand, list(nbr))
    np.testing.assert_array_equal(phi[:, -3], is_direct.astype(np.float32))
    np.testing.assert_allclose(phi[:, -2], np.log1p(W[u, cand]), rtol=1e-6)
    # 2-adım adaylarında ilk sütunlar S1 ile aynı
    keep = np.isin(cand, cand2)
    np.testing.assert_allclose(phi[keep, :-3], phi2, rtol=1e-6)


def test_split_and_eval_cut():
    t = np.sort(np.random.default_rng(0).integers(0, 1000, 500)) * DAY
    gap = 30 * DAY
    s, r, q = split_indices(t, 0.3, gap)
    assert np.all(t[s] < q) and np.all(t[r] >= q + gap)
    assert len(np.intersect1d(s, r)) == 0
    assert eval_cut(t[r], 0.7, q + gap + 10**9) == q + gap + 10**9


def test_train_scorer_rejects_out_of_slice_samples():
    smp = dict(t=100, y=1.0, phi=np.zeros((2, 3), np.float32), ctype=np.array([0, 0]),
               Sz_u=np.zeros(2, np.float32), Sz_c=[np.zeros((2, 2), np.float32)])
    with pytest.raises(AssertionError):
        train_scorer({"x": dict(samples=[smp], binary=True, slice_end=50)}, 1,
                     dict(hidden=4, head_hidden=4, lr=1e-3, weight_decay=0, max_epochs=1, patience=1,
                          batch_size=8, holdout_frac=0.2), 0)
