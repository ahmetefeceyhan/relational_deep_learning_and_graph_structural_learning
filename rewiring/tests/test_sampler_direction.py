"""Örnekleyici kenar yönü: mesajlar tohuma DOĞRU akmalı (PyG NeighborLoader ile aynı).

2026-12-01 öncesi hata: kenarlar frontier -> yeni düğüm saklanıyordu; 2-hop düğümlerin (ör. races)
bilgisi tohuma (drivers) hiç ulaşmıyordu. Gerçek PyG (pyg-lib) ile birebir eşitlik ayrı bir ortamda
doğrulandı (results/diagnostic/sampler_fix/README.md); bu testler aynı özelliği PyG'siz korur.
"""

import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from rewiring.data.temporal_sampler import TemporalHeteroLoader

ETS = [("results", "f2p_driver", "drivers"), ("drivers", "rev_f2p_driver", "results"),
       ("results", "f2p_race", "races"), ("races", "rev_f2p_race", "results")]


def _chain():
    # drivers(1) <- results(1) -> races(1)
    d = HeteroData()
    for nt in ("drivers", "results", "races"):
        d[nt].tf = torch.zeros(1, 1)
        d[nt].num_nodes = 1
    for et in ETS:
        d[et].edge_index = torch.tensor([[0], [0]])
    return d


def _sample(d, hops=2):
    return next(iter(TemporalHeteroLoader(d, [-1] * hops, "time", ("drivers", torch.tensor([0])),
                                          None, None, 1)))


def test_edges_point_toward_seed_like_pyg():
    # PyG NeighborLoader çıktısı (pyg-lib 0.4.0, aynı graf): f2p_driver, rev_f2p_driver ve
    # rev_f2p_race dolu; f2p_race (tohumdan uzağa) boş.
    b = _sample(_chain())
    got = {et[1]: b[et].edge_index.tolist() for et in ETS}
    assert got == {"f2p_driver": [[0], [0]], "rev_f2p_driver": [[0], [0]],
                   "f2p_race": [[], []], "rev_f2p_race": [[0], [0]]}


def test_two_hop_feature_reaches_seed():
    b = _sample(_chain())
    torch.manual_seed(0)
    convs = [HeteroConv({et: SAGEConv(4, 4, aggr="sum") for et in ETS}, aggr="sum") for _ in range(2)]

    def run(race_val):
        x = {"drivers": torch.ones(1, 4), "results": torch.ones(1, 4) * 2,
             "races": torch.ones(1, 4) * race_val}
        for c in convs:
            out = c(x, {et: b[et].edge_index for et in ETS})
            x = {k: out.get(k, x[k]).relu() for k in x}
        return x["drivers"]

    assert (run(3.0) - run(-50.0)).abs().max() > 1e-3


def test_every_sampled_node_reaches_a_seed_within_hops():
    g = torch.Generator().manual_seed(0)
    d = HeteroData()
    n = {"drivers": 10, "races": 15, "results": 120}
    for nt, k in n.items():
        d[nt].tf = torch.zeros(k, 1)
        d[nt].num_nodes = k
    d["races"].time = torch.randperm(15, generator=g) * 10
    d["results"].time = torch.randperm(120, generator=g) * 10
    for name, parent in (("f2p_driver", "drivers"), ("f2p_race", "races")):
        p = torch.randint(0, n[parent], (120,), generator=g)
        c = torch.arange(120)
        d["results", name, parent].edge_index = torch.stack([c, p])
        d[parent, "rev_" + name, "results"].edge_index = torch.stack([p, c])
    hops = 2
    b = next(iter(TemporalHeteroLoader(d, [4] * hops, "time", ("drivers", torch.arange(10)),
                                       torch.full((10,), 900), None, 10)))
    # tohumlardan geriye: kenar u->v ve v ulaşılabilir ise u da ulaşılabilir
    reach = {nt: torch.zeros(b[nt].n_id.numel(), dtype=torch.bool) for nt in b.node_types}
    reach["drivers"][:10] = True
    for _ in range(hops):
        new = {nt: r.clone() for nt, r in reach.items()}
        for et in b.edge_types:
            s, t = b[et].edge_index
            new[et[0]][s[reach[et[2]][t]]] = True
        reach = new
    assert b["races"].n_id.numel() > 0
    for nt in b.node_types:
        assert bool(reach[nt].all()), nt
