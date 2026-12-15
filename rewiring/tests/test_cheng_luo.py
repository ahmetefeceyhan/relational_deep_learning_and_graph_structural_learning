"""Cheng & Luo baseline'ı (docs/cheng_luo_baseline.md): kapılar, şablon kenarları, FK alanları, sızıntı denetimi,
kapılar/şablonlar kapalıyken V0 ile hesaplama eşitliği, uçtan uca ileri/geri geçiş."""

import itertools

import numpy as np
import pytest
import torch
import torch_frame
from relbench.modeling.graph import make_pkey_fkey_graph
from torch_geometric.data import HeteroData

from rewiring.backbones.model import Model
from rewiring.backbones.structural_optimizer import StructuralOptimizer
from rewiring.data.temporal_sampler import TemporalHeteroLoader
from rewiring.filtering.gates import HardConcrete, TypeVIB, anneal_tau
from rewiring.rewiring.templates import (TemplateFields, build_templates, compose_edges, fk_fields,
                                          similarity_edges, template_catalog, template_fields_names,
                                          temporal_edges)
from test_s1_scorer import _db

CL = dict(strategies="all", lambda_w=0.001, lambda_g=0.01, lambda_h=0.01, beta_vib=0.001, hc_init_logit=2.0,
          hc_tau_start=2.0, hc_tau_end=0.3, warmup_frac=0.1, knn_k=3, recent_k=2, sim_threshold=0.5,
          gate_thresholds=[0.5, 0.9], weight_decay=0.0)
OFF = dict(CL, strategies="none", lambda_w=0.0, lambda_g=0.0, lambda_h=0.0, beta_vib=0.0)


# ---------------------------------------------------------------------------------------------------------------
# Kapılar
# ---------------------------------------------------------------------------------------------------------------

def test_hard_concrete_train_range_and_eval_rule():
    torch.manual_seed(0)
    g = HardConcrete(1000, init_logit=0.0, tau=0.5)
    s = g()
    assert s.min() >= 0 and s.max() <= 1
    assert (s == 0).any() and (s == 1).any()          # stretch + kırpma: tam 0 / tam 1 mümkün
    g.eval()
    with torch.no_grad():
        g.logit[:500] = 1.0
        g.logit[500:] = -1.0
    m = g(0.5)
    assert m[:500].eq(1).all() and m[500:].eq(0).all()
    assert g(0.9).eq(0).all()                           # sigmoid(1)=0.73 < 0.9


def test_hard_concrete_l0_monotone_and_differentiable():
    a, b = HardConcrete(4, init_logit=-2.0), HardConcrete(4, init_logit=2.0)
    assert a.l0() < b.l0() <= 4
    b.l0().backward()
    assert b.logit.grad is not None and (b.logit.grad > 0).all()


def test_vib_eval_is_mean_and_kl_nonnegative():
    v = TypeVIB(8)
    x = torch.randn(5, 8)
    v.eval()
    z, kl = v(x)
    assert torch.allclose(z, v.mu(x)) and kl >= 0
    z0, kl0 = v(torch.zeros(0, 8))
    assert z0.numel() == 0 and float(kl0) == 0


def test_anneal_tau_endpoints():
    assert anneal_tau(1, 100, 10, 2.0, 0.3) == 2.0
    assert anneal_tau(10, 100, 10, 2.0, 0.3) == 2.0
    assert anneal_tau(100, 100, 10, 2.0, 0.3) == pytest.approx(0.3)
    assert 0.3 < anneal_tau(55, 100, 10, 2.0, 0.3) < 2.0


# ---------------------------------------------------------------------------------------------------------------
# Şablon kenarları
# ---------------------------------------------------------------------------------------------------------------

def test_compose_edges_matches_brute_force():
    rng = np.random.default_rng(0)
    first = torch.tensor(rng.integers(0, 6, (2, 15)))
    second = torch.tensor(np.stack([rng.integers(0, 6, 12), rng.integers(0, 5, 12)]))
    got = compose_edges(first, second, (6, 6, 5))
    want = sorted({(a, c) for a, b in first.T.tolist() for b2, c in second.T.tolist() if b == b2})
    assert sorted(map(tuple, got.T.tolist())) == want
    assert compose_edges(first[:, :0], second, (6, 6, 5)).shape == (2, 0)


def test_temporal_edges_strictly_earlier_same_entity_same_group_at_most_m():
    groups = torch.tensor([0, 0, 0, 0, 0, 1, 1])
    ents = torch.tensor([7, 7, 7, 7, 8, 7, 7])
    times = torch.tensor([1, 2, 2, 3, 1, 1, 5])
    e = temporal_edges(groups, ents, times, m=2)
    pairs = set(map(tuple, e.T.tolist()))
    for s, t in pairs:
        assert groups[s] == groups[t] and ents[s] == ents[t] and times[s] < times[t]
    assert (1, 2) not in pairs and (2, 1) not in pairs       # eşit zaman bağlanmaz
    assert pairs >= {(0, 1), (0, 2), (5, 6)}
    assert sum(1 for _, t in pairs if t == 3) <= 2          # en fazla m kaynak
    assert all(s != 4 and t != 4 for s, t in pairs)         # tek satırlık varlık


def test_temporal_edges_ignore_null_fk():
    e = temporal_edges(torch.zeros(3, dtype=torch.long), torch.tensor([-1, -1, -1]), torch.tensor([1, 2, 3]), 5)
    assert e.shape == (2, 0)


def test_similarity_knn_within_group_no_self_k_per_node():
    torch.manual_seed(0)
    x = torch.randn(9, 4)
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 3])
    e = similarity_edges(x, groups, k=2)
    src, dst = e
    assert (groups[src] == groups[dst]).all() and (src != dst).all()
    cnt = torch.bincount(dst, minlength=9)
    assert cnt[:7].eq(2).all() and cnt[7:].eq(0).all()      # tek düğümlü gruplar kenar almaz
    # en benzer 2 doğru mu (grup 0, düğüm 0)
    xn = torch.nn.functional.normalize(x, dim=-1)
    sims = {j: float(xn[0] @ xn[j]) for j in (1, 2, 3)}
    assert set(src[dst == 0].tolist()) == set(sorted(sims, key=sims.get, reverse=True)[:2])


def test_similarity_threshold():
    x = torch.tensor([[1.0, 0], [1.0, 0.01], [0, 1.0]])
    e = similarity_edges(x, torch.zeros(3, dtype=torch.long), threshold=0.9)
    assert set(map(tuple, e.T.tolist())) == {(0, 1), (1, 0)}


def test_catalog_counts_and_none():
    nts = ["a", "b"]
    ets = [("a", "f2p_x", "b"), ("b", "rev_f2p_x", "a")]
    cat = template_catalog(nts, ets, {"a": ["temporal_entity_0"]}, "all")
    kinds = [t.kind for t in cat]
    assert kinds.count("knn") == 2 and kinds.count("two_hop") == 2 and kinds.count("behavioral") == 2
    assert kinds.count("temporal") == 1
    assert template_catalog(nts, ets, {}, "none") == []
    with pytest.raises(ValueError):
        template_catalog(nts, ets, {}, ["bogus"])


# ---------------------------------------------------------------------------------------------------------------
# Gerçek (küçük) graf: FK alanları, sızıntı denetimi, model
# ---------------------------------------------------------------------------------------------------------------

def _graph():
    from relbench.base import Database, Table
    raw = _db(seed=1, n_drivers=6, n_races=10, n_results=50).table_dict
    db = Database(table_dict={k: Table(df=t.df, fkey_col_to_pkey_table=t.fkey_col_to_pkey_table, pkey_col=t.pkey_col,
                                       time_col=t.time_col) for k, t in raw.items()})
    stypes = {"circuits": {"alt": torch_frame.numerical}, "drivers": {"h": torch_frame.numerical},
              "races": {"round": torch_frame.numerical}, "results": {"pts": torch_frame.numerical}}
    data, stats = make_pkey_fkey_graph(db, col_to_stype_dict=stypes, text_embedder_cfg=None, cache_dir=None)
    return db, data, stats


def _mid(data):
    """Grafın kendi zaman biriminde (fixture tarihleri farklı birimde çıkabiliyor) results zamanlarının ortası."""
    t = data["results"].time
    return int(t.min() + (t.max() - t.min()) // 2)


def _loader(data, fields, seeds, times, bs=4):
    return TemporalHeteroLoader(data, [8, 4], "time", ("drivers", torch.tensor(seeds)), torch.tensor(times),
                                TemplateFields(None, "drivers", fields), bs)


def test_fk_fields_match_table():
    db, data, _ = _graph()
    f = fk_fields(data)
    res = db.table_dict["results"].df
    # FK kolonları ada göre sıralı: driverId (0), raceId (1)
    assert torch.equal(f["results"]["temporal_entity_0"], torch.tensor(res.driverId.to_numpy()))
    assert torch.equal(f["results"]["temporal_entity_1"], torch.tensor(res.raceId.to_numpy()))
    assert "drivers" not in f and template_fields_names(f)["races"] == ["temporal_entity_0"]


def test_template_fields_attach_and_no_future_nodes():
    _, data, _ = _graph()
    f = fk_fields(data)
    t = _mid(data)
    b = next(iter(_loader(data, f, [0, 1, 2], [t, t, t])))
    assert b["results"].n_id.numel() and (b["results"].time > t).sum() == 0
    assert (data["results"].time > t).any()
    st = b["results"]
    assert st.available.all() and (st.time <= t).all()
    assert torch.equal(st["temporal_entity_0"], f["results"]["temporal_entity_0"][st.n_id])


def test_template_fields_raises_on_future_node():
    _, data, _ = _graph()
    f = fk_fields(data)
    b = next(iter(TemporalHeteroLoader(data, [8, 4], "time", ("drivers", torch.tensor([0])),
                                       torch.tensor([int(data["results"].time.max())]), None, 1)))
    assert b["results"].n_id.numel()
    b["drivers"].seed_time = torch.tensor([int(data["results"].time.min()) - 1])   # sampler'dan sonra zamanı geri al
    with pytest.raises(RuntimeError, match="sızıntı"):
        TemplateFields(None, "drivers", f)(b)


def test_templates_stay_inside_seed_subgraph():
    _, data, stats = _graph()
    f = fk_fields(data)
    t = _mid(data)
    b = next(iter(_loader(data, f, [0, 1, 2, 3], [t] * 4)))
    cat = template_catalog(data.node_types, data.edge_types, template_fields_names(f), "all")
    feats = {nt: torch.randn(b[nt].n_id.numel(), 4) for nt in b.node_types}
    edges = build_templates(b, feats, cat, knn_k=3, sim_threshold=-1.0, recent_k=2)
    assert edges
    kinds = {cat[i].kind for i in edges}
    assert {"knn", "two_hop", "behavioral", "temporal"} <= kinds
    for i, e in edges.items():
        tpl = cat[i]
        assert (b[tpl.src].batch[e[0]] == b[tpl.dst].batch[e[1]]).all(), tpl


def _model(data, stats, cl, fields):
    return StructuralOptimizer(data, stats, channels=8, num_layers=2, aggr="mean", norm="batch_norm",
                               out_channels=1, temporal_fields=template_fields_names(fields), cl=cl)


def test_off_configuration_equals_v0_model():
    """Kapılar, VIB ve şablonlar kapalıyken aynı ağırlıklarla V0 modeliyle aynı çıktı (tek değişken ilkesi)."""
    _, data, stats = _graph()
    f = fk_fields(data)
    torch.manual_seed(0)
    v0 = Model(data=data, col_stats_dict=stats, num_layers=2, channels=8, out_channels=1, aggr="mean",
               norm="batch_norm", gnn="sage")
    so = _model(data, stats, OFF, f)
    missing, unexpected = so.load_state_dict(v0.state_dict(), strict=False)
    assert not unexpected
    assert all(k.split(".")[0] in ("column_gates", "table_gates", "structure_gate") for k in missing)
    v0.eval(); so.eval()
    t = _mid(data)
    b = next(iter(_loader(data, f, [0, 1, 2, 3], [t] * 4)))
    with torch.no_grad():
        a = v0(b, "drivers")
        c, reg = so(b, "drivers")
    assert torch.allclose(a, c, atol=1e-6)
    assert float(so.regularization(reg)) == 0.0


def test_full_model_forward_backward_and_eval_thresholds():
    _, data, stats = _graph()
    f = fk_fields(data)
    torch.manual_seed(0)
    so = _model(data, stats, CL, f)
    t = _mid(data)
    b = next(iter(_loader(data, f, [0, 1, 2, 3], [t] * 4)))
    so.train()
    p, reg = so(b, "drivers")
    loss = p.square().mean() + so.regularization(reg)
    loss.backward()
    assert so.structure_gate.logit.grad is not None and so.structure_gate.logit.grad.abs().sum() > 0
    assert so.column_gates["drivers"].logit.grad is not None
    assert so.last_edge_counts                                  # train: bütün şablonlar kurulur
    so.eval()
    with torch.no_grad():
        so.structure_gate.logit.fill_(-5.0)                     # bütün şablon kapıları kapalı
        so.gate_threshold = 0.5
        so(b, "drivers")
    assert so.last_edge_counts == {}                            # eval: kapalı şablon kurulmaz
    r = so.gate_report(0.5)
    assert r["templates_open"] == [] and r["n_templates"] == len(so.templates)
    assert so.gate_signature(0.5) != b"" and isinstance(so.gate_signature(0.9), bytes)


def test_threshold_selection_tie_keeps_first():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "run_cheng_luo", Path(__file__).resolve().parent.parent / "scripts" / "run_cheng_luo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.threshold_selection({0.5: 0.7, 0.7: 0.7, 0.9: 0.6}, True) == (0.5, 0.7)
    assert mod.threshold_selection({0.5: 3.0, 0.7: 2.0}, False) == (0.7, 2.0)
