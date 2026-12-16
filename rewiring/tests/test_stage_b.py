"""Aşama B (docs/stage_b_protocol.md §7): eklenen kenarların yönü ve zaman filtresi, seçimde leakage yokluğu,
seçim başına en fazla m kenar, istatistik/karar kuralları."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from rewiring.data.temporal_sampler import TemporalHeteroLoader, add_injected_edge_types, injected_edge_types
from rewiring.eval.s1_scorer import EntityGraph, NumpyScorer, feature_names, fit_scaler
from rewiring.eval.stage_b_stats import analyse, combined, paired, verdict
from rewiring.rewiring.s1_edges import pack, random_pick, select_split, unpack
from test_s1_scorer import _db, _sec

FK = [("results", "f2p_driver", "drivers"), ("drivers", "rev_f2p_driver", "results"),
      ("results", "f2p_race", "races"), ("races", "rev_f2p_race", "results"),
      ("races", "f2p_circuit", "circuits"), ("circuits", "rev_f2p_circuit", "races")]


def _graph(result_links=(), result_times=()):
    """drivers(2), races(2), circuits(1), results(k). races[r] -> circuit 0. result_links: (driver, race)."""
    d = HeteroData()
    k = len(result_links)
    for nt, n in (("drivers", 2), ("races", 2), ("circuits", 1), ("results", k)):
        d[nt].tf = torch.zeros(n, 1)
        d[nt].num_nodes = n
    d["races"].time = torch.tensor([10, 50])
    d["results"].time = torch.tensor(list(result_times), dtype=torch.long)
    dr = torch.tensor([a for a, _ in result_links], dtype=torch.long)
    ra = torch.tensor([b for _, b in result_links], dtype=torch.long)
    c = torch.arange(k)
    d["results", "f2p_driver", "drivers"].edge_index = torch.stack([c, dr])
    d["drivers", "rev_f2p_driver", "results"].edge_index = torch.stack([dr, c])
    d["results", "f2p_race", "races"].edge_index = torch.stack([c, ra])
    d["races", "rev_f2p_race", "results"].edge_index = torch.stack([ra, c])
    d["races", "f2p_circuit", "circuits"].edge_index = torch.tensor([[0, 1], [0, 0]])
    d["circuits", "rev_f2p_circuit", "races"].edge_index = torch.tensor([[0, 0], [0, 1]])
    add_injected_edge_types(d, ["races", "drivers", "circuits"], "drivers")
    return d


def _inject(rows):
    """rows: tohum başına [(tip, gid)]."""
    lens = [len(r) for r in rows]
    ptr = torch.tensor([0, *np.cumsum(lens)], dtype=torch.long)
    flat = [x for r in rows for x in r]
    return ptr, [t for t, _ in flat], torch.tensor([g for _, g in flat], dtype=torch.long)


def _batch(d, seeds, times, inject, hops=2):
    return next(iter(TemporalHeteroLoader(d, [-1] * hops, "time", ("drivers", torch.tensor(seeds)),
                                          torch.tensor(times), None, len(seeds), inject=inject)))


def test_injected_edges_point_toward_seed_and_are_expanded():
    d = _graph()   # sürücünün hiç sonucu yok: yarışa yalnızca eklenen kenarla ulaşılır
    b = _batch(d, [0], [100], _inject([[("races", 1)]]))
    fwd, rev = injected_edge_types("races", "drivers")
    assert b["races"].n_id.tolist() == [1]
    assert b[fwd].edge_index.tolist() == [[0], [0]]      # yarış -> tohum
    assert b[rev].edge_index.tolist() == [[0], [0]]      # tohum -> yarış
    # 2. adım: yarış normal FK ile genişletildi, pist yarışa mesaj gönderir
    assert b["circuits"].n_id.tolist() == [0]
    assert b["circuits", "rev_f2p_circuit", "races"].edge_index.tolist() == [[0], [0]]
    nb = _batch(d, [0], [100], None)
    assert nb["races"].n_id.numel() == 0 and nb["circuits"].n_id.numel() == 0


def test_injected_node_feature_reaches_seed():
    d = _graph()
    b = _batch(d, [0], [100], _inject([[("races", 1)]]))
    torch.manual_seed(0)
    ets = list(b.edge_types)
    convs = [HeteroConv({et: SAGEConv(4, 4, aggr="sum") for et in ets}, aggr="sum") for _ in range(2)]

    def run(circ):
        x = {"drivers": torch.ones(1, 4), "races": torch.ones(1, 4), "circuits": torch.ones(1, 4) * circ,
             "results": torch.zeros(0, 4)}
        for c in convs:
            out = c(x, {et: b[et].edge_index for et in ets})
            x = {k: out.get(k, x[k]).relu() for k in x}
        return x["drivers"]

    assert (run(3.0) - run(-50.0)).abs().max() > 1e-3


def test_already_sampled_node_is_not_duplicated():
    # sonuç 0 1. adımda normal kenarla örneklenir; yarış 1 hem eklenir hem 2. adımda sonuç üzerinden bulunur
    d = _graph(result_links=[(0, 1)], result_times=[60])
    add_injected_edge_types(d, ["results"], "drivers")
    b = _batch(d, [0], [100], _inject([[("races", 1), ("results", 0)]]))
    assert b["races"].n_id.tolist() == [1] and b["results"].n_id.tolist() == [0]
    for nt in ("races", "results"):
        fwd, rev = injected_edge_types(nt, "drivers")
        assert b[fwd].edge_index.tolist() == [[0], [0]] and b[rev].edge_index.tolist() == [[0], [0]]


def test_injected_driver_is_disjoint_per_seed_and_time_filtered():
    # iki tohum, ikisine de sürücü 1 eklenir: ayrık alt-graflar (batch indeksi farklı)
    d = _graph(result_links=[(1, 0), (1, 1)], result_times=[20, 200])
    b = _batch(d, [0, 0], [100, 100], _inject([[("drivers", 1)], [("drivers", 1)]]))
    assert b["drivers"].n_id.tolist() == [0, 0, 1, 1]
    assert b["drivers"].batch.tolist() == [0, 1, 0, 1]
    # sürücü 1'in 2. adım sonuçları tohum zamanıyla filtrelenir: t=200'deki sonuç görünmez
    assert sorted(set(b["results"].n_id.tolist())) == [0]


def test_future_injected_node_is_rejected():
    d = _graph()
    with pytest.raises(AssertionError, match="gelecekte"):
        _batch(d, [0], [30], _inject([[("races", 1)]]))   # yarış 1 t=50 > 30


def _select(db, t_list, u_local, m=3, candidates="two_hop", seed=0):
    G = EntityGraph(db)
    rs = 365 * 86400
    scaler = fit_scaler(G.summaries(min(t_list), rs)[0])
    nf = len(feature_names(G, candidates))
    rng = np.random.default_rng(seed)
    sc = NumpyScorer(np.zeros(nf), np.ones(nf), rng.normal(size=(nf, 4)), rng.normal(size=4),
                     rng.normal(size=(4, 1)), rng.normal(size=1))
    cfg = dict(recent_days=365, ppr_alpha=0.15, ppr_steps=3, cand_cap=1000, candidates=candidates)
    u = G.offsets["drivers"] + np.array(u_local)
    return G, select_split(G, np.eye(G.n)[:, :5], cfg, u, np.array(t_list), scaler, {"own": sc}, m, 0, "val", 1)


@pytest.mark.parametrize("candidates", ["two_hop", "direct_and_two_hop"])
def test_future_rows_do_not_change_selection(candidates):
    ts = [_sec("2000-03-01"), _sec("2000-03-01"), _sec("2000-02-10")]
    _, ref = _select(_db(), ts, [0, 1, 2], candidates=candidates)
    fut = pd.DataFrame({"resultId": 0, "raceId": [8, 9, 10, 11, 11], "driverId": [0, 0, 1, 2, 3],
                        "pts": [99.0] * 5,
                        "date": pd.to_datetime("2000-01-01") + pd.to_timedelta([80, 90, 100, 110, 110], unit="D")})
    _, got = _select(_db(extra_future=fut), ts, [0, 1, 2], candidates=candidates)
    assert any(len(x) for x in ref["own"])
    for k in ("own", "random"):
        for a, b in zip(ref[k], got[k]):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ref["ncand"], got["ncand"])


def test_selection_at_most_m_and_pack_roundtrip():
    ts = [_sec("2000-04-15")] * 4
    G, out = _select(_db(seed=3), ts, [0, 1, 2, 3], m=3, candidates="direct_and_two_hop")
    for k in ("own", "random"):
        assert all(len(s) <= 3 for s in out[k])
        assert all(len(s) == min(3, n) for s, n in zip(out[k], out["ncand"]))
        P = pack(G, out[k])
        z = {f"x__{kk}": v for kk, v in P.items()}
        ptr, types, local = unpack(z, "x", G.real)
        assert ptr.tolist() == P["ptr"].tolist()
        back = [G.offsets[t] + int(l) for t, l in zip(types, local)]
        assert back == [int(g) for s in out[k] for g in s]


def test_random_pick_is_per_example_and_order_free():
    cand = np.arange(100)
    a = random_pick(cand, 10, 0, "val", 7)
    assert np.array_equal(a, random_pick(cand, 10, 0, "val", 7))
    assert not np.array_equal(a, random_pick(cand, 10, 0, "val", 8))
    assert np.array_equal(random_pick(cand[:5], 10, 0, "val", 7), cand[:5])


def test_paired_stats_and_rules():
    a = np.array([0.80, 0.81, 0.82, 0.83, 0.84])
    p = paired(a + 0.05, a, alpha=0.01, k=12, ci=0.95, final=False)
    assert p["sig"] and p["sign"] == 1 and p["mean"] == pytest.approx(0.05)
    noisy = paired(a + np.array([0.02, -0.03, 0.01, -0.01, 0.0]), a, 0.01, 12, 0.95, False)
    assert not noisy["sig"] and noisy["sign"] == 0
    # n=5'te Wilcoxon en küçük p = 0.0625: son raporlama ölçütünde anlamlı olamaz
    assert not paired(a + 0.05 + np.arange(5) * 1e-3, a, 0.01, 12, 0.95, True)["sig"]
    b20 = np.linspace(0.7, 0.8, 20)
    f = paired(b20 + 0.03 + np.linspace(0, 0.01, 20), b20, 0.01, 12, 0.95, True)
    assert f["sig"] and f["p_w"] < 0.01 / 12
    pos, neg, zero = {"sign": 1}, {"sign": -1}, {"sign": 0}
    assert verdict(pos, pos) == "yararlı"
    assert verdict(zero, pos) == "fark yok"
    assert verdict(pos, neg) == "zararlı"
    assert combined(["yararlı", "yararlı", "fark yok"]).startswith("1")
    assert combined(["yararlı", "yararlı", "zararlı"]).startswith("3")
    assert combined(["fark yok", "zararlı", "fark yok"]).startswith("2")


def test_analyse_uses_random_b_for_b_scorers():
    base = np.linspace(0.70, 0.74, 5)
    arms = {"full": base + 0.01, "rest": base, "rest+random": base, "rest+random_b": base + 0.10,
            "rest+own": base + 0.05, "rest+own_b": base + 0.05}
    r = analyse({"t": arms}, ["own", "own_b"], 0.01, 12, 0.95, False)
    assert r["tasks"]["t"]["own"]["verdict"] == "yararlı"
    assert r["tasks"]["t"]["own_b"]["sel"]["mean"] == pytest.approx(-0.05)
    assert r["tasks"]["t"]["own_b"]["verdict"] == "fark yok"
    assert r["tasks"]["t"]["own"]["separation"] == "ayırmaya değer"


# --- akıl sağlığı denetimi (rewiring.eval.run_sanity) -------------------------------------------------------

from rewiring.eval.run_sanity import check_run, longest_identical_run  # noqa: E402


def _good_curve():
    return [1.04, 0.96, 0.88, 0.80, 0.74, 0.68, 0.63]


def test_sanity_accepts_normal_run():
    pred = np.float32([1.0, 3.7, 20.0, 11.5])          # float32 sınır yuvarlaması kabul edilir
    assert check_run(pred, _good_curve(), {"nmae": 0.55}, (1.0, 20.0), 2) == []
    assert check_run(np.float32([3.7, 5.0]), _good_curve(), {"nmae": 0.55}, (3.7, 18.3), 2) == []
    assert check_run(np.float32([0.0, 0.3, 1.0]), [0.7, 0.71, 0.71], {"roc_auc": 0.74}, None, 2) == []


def test_sanity_rejects_2026_12_16_gpu_corruption():
    # driver-position rest+joint seed 1: epoch 10'dan sonra val bit bit aynı, test nmae 9.35e27
    curve = _good_curve()[:3] + [0.5544136919925513] * 15
    errs = check_run(np.array([1.0, 6.6e28]), curve, {"nmae": 9.346202968415335e27}, (1.0, 20.0), 2)
    assert any("aralığı" in e for e in errs) and any("bit bit aynı" in e for e in errs)


@pytest.mark.parametrize("pred,curve,metrics,clamp", [
    ([np.nan, 0.5], [0.7, 0.72], {"roc_auc": 0.7}, None),
    ([0.2, 1.3], [0.7, 0.72], {"roc_auc": 0.7}, None),
    ([2.0, 3.0], [0.6, float("nan")], {"nmae": 0.6}, (1.0, 20.0)),
    ([2.0, 3.0], [0.6, 0.55], {"nmae": float("inf")}, (1.0, 20.0)),
    ([2.0, 3.0], [0.6, 0.55, 0.55, 0.55], {"nmae": 0.55}, (1.0, 20.0)),
])
def test_sanity_rejects_each_failure(pred, curve, metrics, clamp):
    assert check_run(np.array(pred), curve, metrics, clamp, 2)


def test_longest_identical_run():
    assert longest_identical_run([]) == 0
    assert longest_identical_run([1.0]) == 1
    assert longest_identical_run([1.0, 2.0, 2.0, 2.0, 3.0, 3.0]) == 3
