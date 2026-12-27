"""Yapı deneyi (docs/structure_protocol.md): atomic route kataloğu ve mesajı, kırpılmış/checkpoint'li ileri geçişin
referansla eşdeğerliği, v0 kolunun V0 modeliyle eşitliği, karar kuralları, config ve zincir denetimleri."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch_geometric.data import HeteroData

from rewiring.backbones.model import Model
from rewiring.backbones.structural_optimizer import StructuralOptimizer
from rewiring.data.temporal_sampler import TemporalHeteroLoader
from rewiring.eval.structure_stats import PRIMARY, SECONDARY, combined, compare
from rewiring.rewiring.atomic_routes import Route, RouteConv, route_catalog
from rewiring.rewiring.templates import TemplateFields, fk_fields, template_fields_names
from test_cheng_luo import CL, OFF, _graph, _mid

ROOT = Path(__file__).resolve().parent.parent
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CONFIGS = ["rel-f1", "rel-trial_outcome", "rel-trial_adverse", "rel-trial_outcome_long"]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------------
# Rotalar
# ---------------------------------------------------------------------------------------------------------------

def test_route_catalog_matches_relgnn_definition():
    f2p = [("res", "f2p_a", "A"), ("res", "f2p_b", "B"), ("res", "f2p_c", "C"),    # hub: 3·2 = 6 rota
           ("br", "f2p_a", "A"), ("br", "f2p_b", "B"),                              # köprü: 2 rota
           ("A", "f2p_d", "D"),                                                     # tek FK: rota yok
           ("self", "f2p_parent", "self"), ("self", "f2p_a", "A")]                  # kendine FK rotaya girmez
    ets = [e for f in f2p for e in (f, (f[2], "rev_" + f[1], f[0]))]
    routes = route_catalog(ets)
    assert len(routes) == 8 and len({r.name() for r in routes}) == 8
    assert {r.mid for r in routes} == {"res", "br"}
    for r in routes:
        assert r.inflow in ets and r.outflow in ets and r.inflow[2] == r.outflow[0]
        assert r.inflow[1] != "rev_" + r.outflow[1]          # aynı FK'den geri dönmez
    assert Route(("B", "rev_f2p_b", "br"), ("br", "f2p_a", "A")) in routes


def test_route_conv_matches_manual_computation():
    torch.manual_seed(0)
    c = RouteConv(4, "sum")
    src, mid, dst = torch.randn(2, 4), torch.randn(3, 4), torch.randn(2, 4)
    inflow = torch.tensor([[0, 1], [0, 1]])          # mid 2'nin src'si yok
    outflow = torch.tensor([[0, 1, 2], [1, 1, 0]])
    nb = torch.stack([src[0], src[1], torch.zeros(4)])
    fused = c.fuse.lin_l(nb) + c.fuse.lin_r(mid)
    want = torch.stack([c.send.lin_l(fused[2]), c.send.lin_l(fused[0] + fused[1])])
    assert torch.allclose(c(src, mid, dst, inflow, outflow), want, atol=1e-6)
    # src değişince dst tek katmanda değişir (2 adımlık bilgi tek adımda)
    assert not torch.allclose(c(src + 1, mid, dst, inflow, outflow)[1], want[1])


# ---------------------------------------------------------------------------------------------------------------
# Model: eşdeğerlik
# ---------------------------------------------------------------------------------------------------------------

def _hub_graph():
    """`_graph` + `results`'a ikinci hub FK'si eklemek gerekmez: results zaten driver ve race FK'li (köprü)."""
    db, data, stats = _graph()
    f = fk_fields(data)
    t = _mid(data)
    b = next(iter(TemporalHeteroLoader(data, [8, 4], "time", ("drivers", torch.tensor([0, 1, 2, 3])),
                                       torch.full((4,), t), TemplateFields(None, "drivers", f), 4)))
    return data, stats, f, b


def _build(data, stats, f, cl, layers=2, **kw):
    torch.manual_seed(0)
    return StructuralOptimizer(data, stats, channels=16, num_layers=layers, aggr="mean", norm="batch_norm",
                               out_channels=1, temporal_fields=template_fields_names(f), cl=cl, **kw)


def _step(m, b, trim, ckpt):
    m.trim_layers, m.checkpoint_encoder = trim, ckpt
    torch.manual_seed(7)
    m.zero_grad()
    out, reg = m(b, "drivers")
    (out.float().pow(2).sum() + m.regularization(reg)).backward()
    return out.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, torch.rand(3)


FULL = dict(CL, atomic="gated")
ARMS = {"v0": OFF, "filter": dict(CL, strategies="none"), "atomic": dict(OFF, atomic="plain"), "cl": CL, "full": FULL}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("arm", list(ARMS))
def test_trimmed_step_matches_reference(device, layers, arm):
    data, stats, f, b = _hub_graph()
    b = b.to(device)
    m = _build(data, stats, f, ARMS[arm], layers).to(device).train()
    ref, new = _step(m, b, False, False), _step(m, b, True, True)
    # GPU'da scatter deterministik değil: gürültüye izin verilir; yanlış dropout maskesi ya da eksik terim çok daha büyük
    rtol, atol = (1e-5, 1e-6) if device == "cpu" else (1e-2, 1e-4)
    close = lambda x, y: float((x - y).norm()) <= rtol * float(x.norm()) + atol
    assert close(ref[0], new[0])
    for k, g in ref[1].items():                       # kırpılan dalların gradyanı ya yok ya sıfır
        assert close(g, new[1].get(k, torch.zeros_like(g))), k
    assert new[1].keys() <= ref[1].keys()
    assert torch.equal(ref[2], new[2])                # RNG akışı aynı


@pytest.mark.parametrize("arm", list(ARMS))
def test_trimmed_eval_matches_reference_for_every_threshold(arm):
    data, stats, f, b = _hub_graph()
    m = _build(data, stats, f, ARMS[arm]).eval()
    with torch.no_grad():
        for hc in m.hard_concretes():                 # kapıların bir kısmı kapalı
            hc.logit.copy_(torch.randn_like(hc.logit) * 2)
        for t in (0.5, 0.9):
            m.gate_threshold = t
            m.trim_layers = False
            a, _ = m(b, "drivers")
            m.trim_layers = True
            c, _ = m(b, "drivers")
            assert torch.allclose(a, c, atol=1e-5)


def test_v0_arm_equals_v0_model_through_efficient_path():
    data, stats, f, b = _hub_graph()
    torch.manual_seed(0)
    v0 = Model(data=data, col_stats_dict=stats, num_layers=2, channels=16, out_channels=1, aggr="mean",
               norm="batch_norm", gnn="sage").eval()
    so = _build(data, stats, f, dict(OFF, atomic="off"), trim_layers=True, checkpoint_encoder=True).eval()
    so.load_state_dict(v0.state_dict(), strict=False)
    with torch.no_grad():
        assert torch.allclose(v0(b, "drivers"), so(b, "drivers")[0], atol=1e-6)
    assert not so.routes and not so.templates


def test_atomic_adds_only_route_messages_and_gates_learn():
    data, stats, f, b = _hub_graph()
    m = _build(data, stats, f, dict(OFF, atomic="plain")).eval()
    assert len(m.routes) == 2 and m.route_gate is None and not m.templates
    with torch.no_grad():
        a, _ = m(b, "drivers")
        for p in m.route_convs.parameters():
            p.zero_()
        z, _ = m(b, "drivers")
        m.routes, routes = [], m.routes
        v, _ = m(b, "drivers")
    assert not torch.allclose(a, z) and torch.allclose(z, v)       # rota mesajı sıfırsa V0
    g = _build(data, stats, f, FULL).train()
    _, grads, _ = _step(g, b, True, True)
    assert grads["route_gate.logit"].abs().sum() > 0
    assert g.gate_report(0.5)["n_routes"] == 2
    with pytest.raises(ValueError):
        _build(data, stats, f, dict(OFF, atomic="bogus"))


# ---------------------------------------------------------------------------------------------------------------
# İstatistik ve karar kuralları
# ---------------------------------------------------------------------------------------------------------------

def _scores(shift_full, n=10, seed=0):
    rng = np.random.default_rng(seed)
    base = 0.7 + rng.normal(0, 0.01, n)
    out = {a: base + rng.normal(0, 0.002, n) for a in ("v0", "filter", "atomic", "cl")}
    out["full"] = base + shift_full + rng.normal(0, 0.002, n)
    return out


def test_decision_rules():
    r = compare(_scores(+0.05), alpha=0.01, k_primary=5, k_secondary=25, ci=0.95)
    assert r["verdict"] == "yararlı" and set(r["secondary"]) == {f"{a}-{b}" for a, b in SECONDARY}
    assert PRIMARY == ("full", "v0")
    assert compare(_scores(-0.05), alpha=0.01, k_primary=5, k_secondary=25, ci=0.95)["verdict"] == "zararlı"
    assert compare(_scores(0.0), alpha=0.01, k_primary=5, k_secondary=25, ci=0.95)["verdict"] == "fark yok"
    good, bad, none = "yararlı", "zararlı", "fark yok"
    assert combined([good, good, none, none, none], 5).startswith("1")
    assert combined([none] * 5, 5).startswith("2")
    assert combined([good, good, bad, none, none], 5).startswith("3")
    assert combined([good, none, none, none, none], 5).startswith("3")
    assert combined([none] * 3, 5).startswith("eksik")


# ---------------------------------------------------------------------------------------------------------------
# Config'ler ve zincir
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", CONFIGS)
def test_configs_locked_and_single_variable(name):
    mod = _script("run_structure")
    S = mod.Setup(ROOT / f"configs/structure/{name}.yaml")
    assert S.guard() == []
    assert list(S.cfg["arms"]) == ["v0", "filter", "atomic", "cl", "full"]
    arm = {a: S.cl_cfg(a) for a in S.cfg["arms"]}
    lam = ("lambda_w", "lambda_g", "lambda_h", "beta_vib")
    for a in ("v0", "atomic"):
        assert all(arm[a][k] == 0 for k in lam) and arm[a]["strategies"] == "none"
    assert [arm[a]["atomic"] for a in arm] == ["off", "off", "plain", "off", "gated"]
    assert {k: v for k, v in arm["cl"].items() if k != "atomic"} == {k: v for k, v in arm["full"].items() if k != "atomic"}
    ref = yaml.safe_load((ROOT / "configs/structure/rel-f1.yaml").read_text(encoding="utf-8"))
    assert S.cfg["cl"] == ref["cl"] and S.cfg["arms"] == ref["arms"]      # yöntem veri setine göre değişmez


def test_sanity_curve_allows_closed_gates_but_not_frozen_runs():
    from rewiring.eval.run_sanity import longest_identical_run
    f = _script("run_structure").sanity_curve
    assert longest_identical_run(f([0.5, 0.5, 0.5, 0.5], True)) == 1       # bütün kapılar kapalı: meşru
    assert longest_identical_run(f([0.7, 0.7, 0.7, 0.7], True)) == 4       # donmuş hesap
    assert longest_identical_run(f([0.5, 0.5, 0.5], False)) == 3           # regresyonda istisna yok


def test_run_child_kills_on_timeout():
    import sys
    f = _script("run_structure").run_child
    assert f([sys.executable, "-c", "import time; time.sleep(30)"], 0.5 / 3600) == 124
    assert f([sys.executable, "-c", "raise SystemExit(3)"], 1) == 3


def test_long_budget_changes_only_epochs():
    """Uzun bütçe (protokol §9): ana koşudan tek hesap farkı epoch sayısıdır ve çıktısı ana sonuçların üstüne yazmaz."""
    mod = _script("run_structure")
    a, b = (mod.Setup(ROOT / f"configs/structure/{n}.yaml") for n in ("rel-trial_outcome", "rel-trial_outcome_long"))
    ga, gb = a.gnn_cfg("study-outcome"), b.gnn_cfg("study-outcome")
    assert gb["train"].pop("epochs") == 240 and ga["train"].pop("epochs") == 10
    assert ga == gb and a.seeds == b.seeds and a.root != b.root
    assert {k for k in b.cfg if a.cfg.get(k) != b.cfg[k]} == {"exploratory", "gnn_overrides", "stats", "output", "sanity"}


@pytest.mark.parametrize("chain", ["final", "long_budget"])
def test_chain_steps_exist(chain):
    ch = _script("run_chain")
    cfg = yaml.safe_load((ROOT / f"configs/chain/{chain}.yaml").read_text(encoding="utf-8"))
    steps = cfg["steps"] + cfg.get("extra_steps", [])
    names = [s["name"] for s in steps]
    assert len(names) == len(set(names))
    for s in steps:
        cmd = ch.command(s)
        assert (ROOT / cmd[1]).exists()
        for i, a in enumerate(cmd):
            if a in ("--config", "--configs"):
                assert (ROOT / cmd[i + 1]).exists()


def test_chain_retries_failed_steps_once_and_continues(tmp_path):
    ch = _script("run_chain")
    calls = []

    def fake(step):
        calls.append(step["name"])
        return 1 if step["name"] == "a" and calls.count("a") == 1 else (1 if step["name"] == "c" else 0)

    status = ch.run_steps([{"name": n} for n in "abc"], fake, passes=2)
    assert calls == ["a", "b", "c", "a", "c"]
    assert status == {"a": 0, "b": 0, "c": 1}
