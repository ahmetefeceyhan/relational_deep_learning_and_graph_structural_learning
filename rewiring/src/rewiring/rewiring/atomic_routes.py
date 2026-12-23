"""Atomic route'lar (RelGNN, Chen vd., ICML 2025): köprü (2 FK) ve hub (3+ FK) tabloları üzerinden bileşik mesaj.

Kaynak: github.com/snap-stanford/RelGNN, `examples/atomic_routes.py::get_atomic_routes` (rota kataloğu, birebir)
ve `examples/relgnn_conv.py::RelGNNConv` ("dim-fact-dim" mesajı).

Bir rota `src → mid → dst`: `mid` tablosunun iki farklı FK'si `src` ve `dst`'yi gösterir. Tek katmanda
1. FUSE(h_mid, h_src): `SAGEConv((src, mid))` (RelGNN'in `aggr_conv`'u: W_kök·h_mid + W_komşu·h_src);
2. sonuç `mid → dst` kenarlarıyla dst'ye toplanır.

RelGNN'den farklarımız (gerekçe: docs/structure_protocol.md §3):
- 2. adımda çok başlı attention yerine V0'ın toplaması (SAGEConv, kök terimi yok): yeni hiperparametre gelmez.
- Bileşik mesaj V0'ın temel mesajlarına **eklenir**, onların yerine geçmez; rota kapalıyken model V0'dır.
- Tek FK'li tablolar için ek rota yoktur: RelGNN'deki "dim-dim" mesajı V0'ın FK kenarının kendisidir.
Rotalar yalnızca örneklenmiş alt-graftaki FK kenarlarını kullanır: yeni düğüm ya da kenar örneklenmez, bu yüzden
zaman sızıntısı açısından V0'dan farkı yoktur.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple

from torch import Tensor, nn
from torch_geometric.nn import SAGEConv

EdgeType = Tuple[str, str, str]


@dataclass(frozen=True)
class Route:
    inflow: EdgeType    # (src, rev_f2p_v, mid)
    outflow: EdgeType   # (mid, f2p_q, dst)

    @property
    def src(self) -> str:
        return self.inflow[0]

    @property
    def mid(self) -> str:
        return self.outflow[0]

    @property
    def dst(self) -> str:
        return self.outflow[2]

    def name(self) -> str:
        return f"route:{self.src}>{self.mid}>{self.dst}|{self.inflow[1]}|{self.outflow[1]}"


def route_catalog(edge_types) -> List[Route]:
    """RelGNN `get_atomic_routes`'un "dim-fact-dim" rotaları, aynı sırada. Kendine FK (src == dst) RelGNN'deki gibi
    ayrı tutulur, rotaya girmez."""
    by_table = defaultdict(list)
    for et in edge_types:
        if et[1].startswith("f2p") and et[0] != et[2]:
            by_table[et[0]].append(et)
    return [Route(inflow=(v[2], "rev_" + v[1], v[0]), outflow=q)
            for fks in by_table.values() if len(fks) >= 2 for q in fks for v in fks if q[1] != v[1]]


class RouteConv(nn.Module):
    def __init__(self, channels: int, aggr: str):
        super().__init__()
        self.fuse = SAGEConv((channels, channels), channels, aggr=aggr)
        self.send = SAGEConv((channels, channels), channels, aggr=aggr, root_weight=False, bias=False)

    def forward(self, x_src: Tensor, x_mid: Tensor, x_dst: Tensor, inflow: Tensor, outflow: Tensor) -> Tensor:
        return self.send((self.fuse((x_src, x_mid), inflow), x_dst), outflow)
