"""Bellek açısından verimli ileri geçiş (`rewiring.backbones.memory_efficient`) `Model.forward` ile aynı hesabı yapar:
çıktı, kayıp gradyanları ve geçiş sonrası RNG durumu. CPU'da birebir; GPU varsa (Windows ön kontrolü) toleranslı."""

import pytest
import torch

from rewiring.backbones import memory_efficient as me
from rewiring.backbones.model import Model
from rewiring.data.temporal_sampler import TemporalHeteroLoader, add_injected_edge_types
from test_cheng_luo import _graph, _mid

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _batch(inject: bool, device: str):
    _, data, stats = _graph()
    t = _mid(data)
    seeds = torch.tensor([0, 1, 2, 3])
    inj = None
    if inject:
        add_injected_edge_types(data, ["races", "results"], "drivers")
        # tohum başına 0–3 eklenen düğüm (zaman denetimi: yalnızca t'den önce görünen düğümler)
        races = [int(i) for i in torch.nonzero(data["races"].time <= t).view(-1)[:3]]
        results = [int(i) for i in torch.nonzero(data["results"].time <= t).view(-1)[:2]]
        per = [[("races", races[0]), ("results", results[0])], [], [("races", r) for r in races],
               [("results", results[1])]]
        ptr = torch.tensor([0] + [len(p) for p in per]).cumsum(0)
        inj = (ptr, [nt for p in per for nt, _ in p], torch.tensor([g for p in per for _, g in p]))
    loader = TemporalHeteroLoader(data, [8, 4], "time", ("drivers", seeds), torch.full((4,), t), None, 4, inject=inj)
    b = next(iter(loader))
    if inject:
        assert b["races", "s1_to_drivers", "drivers"].edge_index.size(1) > 0
    return data, stats, b.to(device)


def _model(data, stats, layers, device):
    torch.manual_seed(0)
    return Model(data=data, col_stats_dict=stats, num_layers=layers, channels=16, out_channels=1, aggr="mean",
                 norm="batch_norm", gnn="sage").to(device)


def _run(model, b, fn, seed=7):
    torch.manual_seed(seed)
    model.zero_grad()
    out = fn(model, b)
    out.float().pow(2).sum().backward()
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    return out.detach(), grads, torch.rand(3)   # son: geçiş sonrası RNG akışı


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("trim,ckpt", [(True, True), (True, False), (False, True)])
def test_train_step_matches_model_forward(device, inject, layers, trim, ckpt):
    data, stats, b = _batch(inject, device)
    m = _model(data, stats, layers, device).train()   # dropout açık (ResNet encoder p=0.2)
    ref = _run(m, b, lambda mm, bb: mm(bb, "drivers"))
    new = _run(m, b, lambda mm, bb: me.forward(mm, bb, "drivers", trim_layers=trim, checkpoint_encoder=ckpt))
    # CPU: checkpoint birebir; kırpma satırlar üzerindeki toplamların (ağırlık gradyanları) uzunluğunu değiştirdiği
    # için yalnızca float32 yuvarlaması kadar fark (tensör normuna göre; ölçülen en çok 9e-8 bağıl). GPU: scatter zaten deterministik değil.
    if device == "cpu":
        close = torch.equal if not trim else (lambda x, y: float((x - y).norm()) <= 1e-6 * float(x.norm()) + 1e-12)
        assert torch.equal(ref[0], new[0])   # ileri geçiş çıktısı her durumda birebir
    else:
        close = lambda x, y: float((x - y).norm()) <= 1e-2 * float(x.norm()) + 1e-4
        assert close(ref[0], new[0])
    assert ref[1].keys() == new[1].keys()
    for k in ref[1]:
        assert close(ref[1][k], new[1][k]), k
    assert torch.equal(ref[2], new[2])


@pytest.mark.parametrize("device", DEVICES)
def test_eval_matches_and_head_batch_norm_sees_seeds_only(device):
    data, stats, b = _batch(True, device)
    m = _model(data, stats, 2, device).eval()
    with torch.no_grad():
        a = m(b, "drivers")
        c = me.forward(m, b, "drivers")
    assert a.shape == c.shape == (4, 1)
    assert torch.equal(a, c) if device == "cpu" else torch.allclose(a, c, rtol=1e-4, atol=1e-5)


def test_needed_rows_shrink():
    data, stats, b = _batch(True, "cpu")
    need = me._needed_rows(b.edge_index_dict, 4, "drivers", 2)
    assert torch.equal(need[1]["drivers"], torch.arange(4))
    total = sum(b[nt].num_nodes for nt in b.node_types)
    assert sum(r.numel() for r in need[0].values()) < total


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layers", [2, 3])
def test_edge_type_without_edges_keeps_root_term(device, layers):
    """Batch'te hiç kenarı olmayan bir tip (ör. seçilmemiş eklenen kenar tipi) SAGEConv'un kök terimini yine verir."""
    _, data, stats = _graph()
    add_injected_edge_types(data, ["races", "circuits"], "drivers")   # hiçbir tohuma kenar eklenmedi
    t = _mid(data)
    b = next(iter(TemporalHeteroLoader(data, [8, 4], "time", ("drivers", torch.tensor([0, 1, 2, 3])),
                                       torch.full((4,), t), None, 4))).to(device)
    m = _model(data, stats, layers, device).train()
    ref = _run(m, b, lambda mm, bb: mm(bb, "drivers"))
    new = _run(m, b, lambda mm, bb: me.forward(mm, bb, "drivers"))
    rtol, atol = (1e-5, 1e-6) if device == "cpu" else (1e-2, 1e-4)
    close = lambda x, y: float((x - y).norm()) <= rtol * float(x.norm()) + atol
    assert close(ref[0], new[0])
    for k, g in ref[1].items():
        assert close(g, new[1].get(k, torch.zeros_like(g))), k
