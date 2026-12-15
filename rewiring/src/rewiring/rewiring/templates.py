"""Cheng & Luo (ICML 2026) baseline'ının dört enjeksiyon şablonu: knn, two_hop, behavioral, temporal.

Kaynak: github.com/cy623/Structural_Optimizer_RDL, commit 030b07c, `model.py` (`template_catalog`,
`similarity_edges`, `compose_edges`, `temporal_edges`, `build_templates`). Kenar üretim mantığı birebir
korunur; yalnızca biçim okunur hale getirildi. Bütün kenarlar **örneklenen alt-graf içinde**, tohum başına
ayrı (disjoint) kurulur: global graf hiç kullanılmaz, bu yüzden zaman sızıntısı sampler'ın zaman filtresiyle
sınırlıdır (docs/rewiring_criterion_literature.md §9.1).

Bizim pipeline'a uyarlama (docs/cheng_luo_baseline.md §2):
- Cheng & Luo, temporal şablonu için her zamanlı tablonun FK değerlerini `temporal_entity_<i>` alanlarında
  tutar. Bizim graf bunları tutmaz; `fk_fields` aynı alanları grafın `f2p_*` kenarlarından üretir,
  `TemplateFields` transform'u mini-batch'e ekler.
- `available` maskesi: Cheng & Luo'nun `CausalTransform`'u, sampler'ın kaçırdığı gelecek düğümleri maskeler.
  Bizim sampler zaman filtresini zaten uygular (`time <= seed_time`, RelBench ile aynı); maske yine de
  hesaplanır ve ihlalde hata fırlatılır (sızıntı denetimi).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData

KINDS = ("knn", "two_hop", "behavioral", "temporal")


@dataclass(frozen=True)
class Template:
    kind: str
    src: str
    dst: str
    route: tuple = ()

    def name(self) -> str:
        if self.kind in ("two_hop", "behavioral"):
            return f"{self.kind}:" + "|".join("/".join(r) for r in self.route)
        if self.kind == "temporal":
            return f"temporal:{self.src}/{self.route[0]}"
        return f"knn:{self.src}"


def template_catalog(node_types, edge_types, temporal_fields: Dict[str, List[str]], strategies) -> List[Template]:
    """Cheng & Luo ile aynı sıra ve kapsam. `strategies`: liste ya da "all" / "none"."""
    if strategies in ("none", None, []):
        return []
    enabled = set(KINDS) if strategies == "all" else set(strategies)
    unknown = enabled - set(KINDS)
    if unknown:
        raise ValueError(f"bilinmeyen şablon(lar): {sorted(unknown)}; geçerli: {KINDS}")
    out: List[Template] = []
    if "knn" in enabled:
        out += [Template("knn", nt, nt) for nt in node_types]
    if "two_hop" in enabled:
        out += [Template("two_hop", a[0], b[2], (a, b)) for a in edge_types for b in edge_types if a[2] == b[0]]
    if "behavioral" in enabled:
        out += [Template("behavioral", e[0], e[0], (e,)) for e in edge_types]
    if "temporal" in enabled:
        out += [Template("temporal", nt, nt, (f,)) for nt in node_types for f in temporal_fields.get(nt, [])]
    return out


def manifest(templates: List[Template]) -> List[dict]:
    return [dict(asdict(t), name=t.name()) for t in templates]


def _empty(device) -> Tensor:
    return torch.empty((2, 0), dtype=torch.long, device=device)


# --------------------------------------------------------------------------------------------------------------
# Kenar üreticileri (Cheng & Luo, birebir)
# --------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def similarity_edges(x: Tensor, groups: Tensor, k: Optional[int] = None, threshold: Optional[float] = None,
                     eligible: Optional[Tensor] = None, budget: int = 1 << 24) -> Tensor:
    """Aynı gruptaki (= aynı tohumun alt-grafı) düğümler arasında kosinüs benzerliği.

    `k` verilirse her düğüm için en benzer k düğüm (kendisi hariç) → kenar (komşu → sorgu düğümü).
    `threshold` verilirse benzerliği eşiği aşan bütün çiftler. Bellek `budget` (eleman) ile bloklanır.
    """
    x = F.normalize(x.detach(), dim=-1)
    device = x.device
    allowed = torch.ones(len(groups), dtype=torch.bool, device=device) if eligible is None else eligible.to(device)
    order = allowed.nonzero().flatten()
    order = order[torch.sort(groups[order], stable=True).indices]
    _, sizes = torch.unique_consecutive(groups[order], return_counts=True)
    starts = sizes.cumsum(0) - sizes
    keep = (sizes >= 2).nonzero().flatten()
    if not keep.numel():
        return _empty(device)
    keep = keep[torch.sort(sizes[keep], descending=True, stable=True).indices]  # benzer boyutlar aynı blokta
    sizes, starts = sizes[keep], starts[keep]
    sizes_list = sizes.tolist()
    keys, edges, i = [], [], 0
    while i < len(keep):
        n = sizes_list[i]
        count = max(1, budget // (n * n))
        sz, st = sizes[i:i + count], starts[i:i + count]
        i += count
        slot = torch.arange(n, device=device)
        valid = slot[None, :] < sz[:, None]
        pos = torch.where(valid, st[:, None] + slot[None, :], 0)
        node = order[pos]
        feats = x[node] * valid[..., None]
        rows = max(256, budget // (n * len(sz)))
        for r0 in range(0, n, rows):
            r1 = min(r0 + rows, n)
            scores = feats[:, r0:r1] @ feats.transpose(1, 2)
            scores.masked_fill_(~valid[:, None, :], -torch.inf)
            scores[:, torch.arange(r1 - r0, device=device), torch.arange(r0, r1, device=device)] = -torch.inf
            query_ok = valid[:, r0:r1]
            if k is not None:
                width = min(k, n - 1)
                top = scores.topk(width, dim=2).indices
                rank = torch.arange(width, device=device)
                ok = query_ok[..., None] & (rank[None, None, :] < (sz - 1).clamp(max=k)[:, None, None])
                g, q, r = ok.nonzero(as_tuple=True)
                src = node[g, top[g, q, r]]
                keys.append(pos[g, r0 + q] * k + r)
            else:
                g, q, c = ((scores > threshold) & query_ok[..., None]).nonzero(as_tuple=True)
                src = node[g, c]
                keys.append(pos[g, r0 + q] * len(order) + pos[g, c])
            edges.append(torch.stack([src, node[g, r0 + q]]))
    edges = torch.cat(edges, dim=1)
    return edges[:, torch.argsort(torch.cat(keys))] if edges.numel() else _empty(device)


def compose_edges(first: Tensor, second: Tensor, shape, budget: int = 1 << 25) -> Tensor:
    """Kesin Boolean iki-adım birleşimi (kırpma yok): first X→Y, second Y→Z ⇒ X→Z, tekil, (satır, sütun) sıralı."""
    a, b, c = shape
    device = first.device
    if not first.shape[1] or not second.shape[1]:
        return _empty(device)
    mid, perm = torch.sort(second[0], stable=True)
    far = second[1][perm]
    lo = torch.searchsorted(mid, first[1])
    count = torch.searchsorted(mid, first[1], right=True) - lo
    total = count.cumsum(0)
    last = int(total[-1])
    if last == 0:
        return _empty(device)
    cuts = ([0] + (torch.searchsorted(total, torch.arange(budget, last, budget, device=device), right=True).tolist()
                   if last > budget else []) + [len(count)])
    keys = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        if s >= e:
            continue
        n = count[s:e]
        rep = torch.repeat_interleave(n)
        within = torch.arange(len(rep), device=device) - torch.repeat_interleave(n.cumsum(0) - n, n)
        keys.append(torch.unique(first[0][s:e][rep] * c + far[lo[s:e][rep] + within]))
    key = torch.unique(torch.cat(keys))
    return torch.stack([key // c, key % c])


def temporal_edges(groups: Tensor, entities: Tensor, times: Tensor, m: int) -> Tensor:
    """Aynı alt-grafta aynı FK varlığını paylaşan satırlar: her satıra, kesinlikle daha önceki en fazla m satırdan
    kenar (eski → yeni). Eşit zamanlı satırlar birbirine bağlanmaz."""
    device = groups.device
    order = (entities >= 0).nonzero().flatten()
    for key in (times, entities, groups):  # lexsort: alt-graf, FK varlığı, zaman, satır
        order = order[torch.sort(key[order], stable=True).indices]
    if not order.numel():
        return _empty(device)
    g, e, t = groups[order], entities[order], times[order]
    pos = torch.arange(len(order), device=device)
    segment = torch.ones_like(pos, dtype=torch.bool)
    segment[1:] = (g[1:] != g[:-1]) | (e[1:] != e[:-1])
    run = segment.clone()
    run[1:] |= t[1:] != t[:-1]
    segment_start = pos[segment][segment.cumsum(0) - 1]
    run_start = pos[run][run.cumsum(0) - 1]
    lo = torch.maximum(segment_start, run_start - m)
    count = run_start - lo
    target = torch.repeat_interleave(pos, count)
    source = lo[target] + torch.arange(len(target), device=device) - torch.repeat_interleave(count.cumsum(0) - count, count)
    return torch.stack([order[source], order[target]])


@torch.no_grad()
def build_templates(batch: HeteroData, features: Dict[str, Tensor], templates: List[Template], *, knn_k: int,
                    sim_threshold: float, recent_k: int, active: Optional[List[bool]] = None) -> Dict[int, Tensor]:
    """Şablon indeksi → (2, E) yerel kenar dizini. `active` verilirse kapalı şablonlar hiç kurulmaz (eval)."""
    base = batch.edge_index_dict
    result: Dict[int, Tensor] = {}
    for i, t in enumerate(templates):
        if active is not None and not active[i]:
            continue
        if t.kind == "knn":
            edges = similarity_edges(features[t.src], batch[t.src].batch, k=knn_k, eligible=batch[t.src].available)
        elif t.kind == "behavioral":
            rel = t.route[0]
            ei = base.get(rel)
            if ei is None or not ei.numel():
                continue
            agg = torch.zeros_like(features[t.src])
            cnt = agg.new_zeros((len(agg), 1))
            agg.index_add_(0, ei[0], features[rel[2]][ei[1]])
            cnt.index_add_(0, ei[0], cnt.new_ones((ei.size(1), 1)))
            agg = agg / cnt.clamp_min(1)
            edges = similarity_edges(agg, batch[t.src].batch, threshold=sim_threshold,
                                     eligible=(cnt[:, 0] > 0) & batch[t.src].available)
        elif t.kind == "two_hop":
            first, second = t.route
            if first not in base or second not in base:
                continue
            edges = compose_edges(base[first], base[second],
                                  (len(features[first[0]]), len(features[first[2]]), len(features[second[2]])))
        else:
            store = batch[t.src]
            edges = temporal_edges(store.batch, store[t.route[0]], store.time, recent_k)
        if edges.numel():
            result[i] = edges
    return result


# --------------------------------------------------------------------------------------------------------------
# Bizim pipeline'a uyarlama: FK alanları ve `available` maskesi
# --------------------------------------------------------------------------------------------------------------

def fk_fields(data: HeteroData) -> Dict[str, Dict[str, Tensor]]:
    """Zamanlı her tablo için FK değerleri (global hedef satır id'si, NULL → -1), Cheng & Luo'nun
    `temporal_entity_<i>` alanlarıyla aynı sırada (FK kolon adına göre sıralı). `f2p_<kolon>` kenarlarından üretilir."""
    out: Dict[str, Dict[str, Tensor]] = {}
    for nt in data.node_types:
        if "time" not in data[nt]:
            continue
        rels = sorted((et for et in data.edge_types if et[0] == nt and et[1].startswith("f2p_")), key=lambda e: e[1])
        fields = {}
        for i, et in enumerate(rels):
            ei = data[et].edge_index
            v = torch.full((data[nt].num_nodes,), -1, dtype=torch.long)
            v[ei[0]] = ei[1]
            fields[f"temporal_entity_{i}"] = v
        if fields:
            out[nt] = fields
    return out


class TemplateFields:
    """Mini-batch transform: önce verilen iç transform (RelBench'in hedef ekleyicisi), sonra her düğüm tipine
    `available` maskesi ve FK alanları. Maske: zamanlı düğüm, kendi tohumunun zamanından sonra olamaz
    (sampler zaten süzer; ihlal = sızıntı → hata)."""

    def __init__(self, inner, entity: str, fields: Dict[str, Dict[str, Tensor]]):
        self.inner, self.entity, self.fields = inner, entity, fields

    def __call__(self, batch: HeteroData) -> HeteroData:
        if self.inner is not None:
            batch = self.inner(batch)
        seed_time = batch[self.entity].seed_time
        for nt in batch.node_types:
            store = batch[nt]
            n = store.n_id.numel()
            available = torch.ones(n, dtype=torch.bool)
            if "time" in store and n:
                future = store.time > seed_time[store.batch]
                if bool(future.any()):
                    raise RuntimeError(f"sızıntı denetimi: {nt} tipinde tohum zamanından sonraki düğüm örneklendi")
            store.available = available
            for name, values in self.fields.get(nt, {}).items():
                store[name] = values[store.n_id]
        return batch


def template_fields_names(fields: Dict[str, Dict[str, Tensor]]) -> Dict[str, List[str]]:
    return {nt: sorted(f, key=lambda k: int(k.rsplit("_", 1)[1])) for nt, f in fields.items()}
