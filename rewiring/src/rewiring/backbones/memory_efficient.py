"""`Model.forward`'un (RelBench kopyası, `model.py`) bellek açısından verimli, sayısal olarak eşdeğer sürümü.

Neden: Aşama B'de kenar eklenen kolların train batch'i ~250K düğüm. 8 GB'lık Windows kartında tepe ayrılan bellek
(~8 GB, A100 ölçümü) kartı aşıyor, taşan kısım sistem RAM'ine gidiyor ve makine kilitleniyordu (2026-12-17).

İki değişiklik var. İkisi de hesaplanan fonksiyonu değiştirmez; parametreler, RNG akışı ve kayıp aynıdır:

1. **Katman kırpma.** HeteroGraphSAGE'te düğüm başına işlemler (SAGEConv'un kök terimi, `LayerNorm(mode="node")`,
   ReLU) satır bağımsızdır; düğümler yalnızca kenarlar üzerinden etkileşir. Çıktı yalnızca tohum düğümlerden okunur,
   bu yüzden son katman yalnızca tohumlar için, ondan önceki katman yalnızca tohumlara kenar gönderen düğümler (ve
   tohumlar) için hesaplanır. Kırpılan satırlar kayba hiç katkı vermediğinden gradyanları da sıfırdır; kalan
   satırlarda komşu kümeleri ve kenar sırası aynıdır.
2. **Encoder checkpoint'i.** torch_frame ResNet encoder'ının ara aktivasyonları (sütun başına gömmeler, 4 katman)
   saklanmaz, backward'da yeniden hesaplanır. Encoder'da dropout (p=0.2) var: RNG durumu ileri geçişte saklanır ve
   yeniden hesaplamada geri yüklenir, böylece aynı maske üretilir. TensorFrame bir tensör olmadığı için checkpoint
   cihazı kendisi bulamaz; cihaz RNG'sinin de saklanması için cihazdaki boş bir tensör ayrıca verilir.

Eşdeğerlik testi: `tests/test_memory_efficient.py` (CPU'da çıktı ve gradyanlar birebir; GPU varsa toleranslı).
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import HeteroData
from torch_geometric.nn.conv.hetero_conv import group


def _encode(model, tf_dict, checkpoint_encoder: bool, device: torch.device) -> Dict[str, Tensor]:
    enc = model.encoder.encoders
    if not (checkpoint_encoder and model.training and torch.is_grad_enabled()):
        return {nt: enc[nt](tf) for nt, tf in tf_dict.items()}
    anchor = torch.empty(0, device=device)   # cihaz RNG durumunun da saklanması için (modül belgesi, madde 2)
    return {nt: checkpoint(lambda _a, tf, m=enc[nt]: m(tf), anchor, tf, use_reentrant=False,
                           preserve_rng_state=True)
            for nt, tf in tf_dict.items()}


def _needed_rows(edge_index_dict, num_seeds: int, entity: str, num_layers: int) -> List[Dict[str, Tensor]]:
    """`need[l][nt]`: l. katmanın (0'dan) çıktısı gereken satırlar, artan sıralı. Son katman: tohumlar."""
    need: List[Dict[str, Tensor]] = [dict() for _ in range(num_layers)]
    dev = next(iter(edge_index_dict.values())).device
    need[-1] = {entity: torch.arange(num_seeds, device=dev)}
    for l in range(num_layers - 1, 0, -1):
        cur = {nt: [rows] for nt, rows in need[l].items()}   # kök terim: düğümün kendi önceki temsili
        for (src, _, dst), ei in edge_index_dict.items():
            if dst in need[l]:   # kenarı olmayan tip de (boş satır kümesiyle) kalır: conv'unun kök terimi hesaba girer
                hit = torch.isin(ei[1], need[l][dst])
                cur.setdefault(src, []).append(ei[0, hit])
        need[l - 1] = {nt: torch.unique(torch.cat(v)) for nt, v in cur.items()}
    return need


def _local(index: Tensor, rows: Tensor, size: int) -> Tensor:
    """Global satır indeksinden `rows` içindeki konuma (`rows` sıralı, `index` ⊆ `rows`)."""
    m = torch.full((size,), -1, dtype=torch.long, device=index.device)
    m[rows] = torch.arange(rows.numel(), device=index.device)
    out = m[index]
    assert out.numel() == 0 or int(out.min()) >= 0, "kırpma: gereken satır eksik"
    return out


def _gnn_trimmed(gnn, x_dict: Dict[str, Tensor], edge_index_dict, need) -> Dict[str, Tensor]:
    n_all = {nt: x.size(0) for nt, x in x_dict.items()}   # batch'teki toplam satır (global numaralama)
    pos: Dict[str, Tensor] = {nt: torch.arange(x.size(0), device=x.device) for nt, x in x_dict.items()}
    for l, (conv, norm_dict) in enumerate(zip(gnn.convs, gnn.norms)):
        rows = need[l]
        out: Dict[str, List[Tensor]] = {}
        for et, c in conv.convs.items():   # HeteroConv ile aynı sıra (kenar tipleri arası toplama sırası korunur)
            src, _, dst = et
            if et not in edge_index_dict or dst not in rows or src not in x_dict:
                continue
            ei = edge_index_dict[et]
            keep = torch.isin(ei[1], rows[dst])
            ei = torch.stack([_local(ei[0, keep], pos[src], n_all[src]),
                              _local(ei[1, keep], rows[dst], n_all[dst])])
            x_dst = x_dict[dst][_local(rows[dst], pos[dst], n_all[dst])]
            out.setdefault(dst, []).append(c((x_dict[src], x_dst), ei))
        x_dict = {nt: norm_dict[nt](group(v, conv.aggr)).relu() for nt, v in out.items()}
        pos = {nt: rows[nt] for nt in x_dict}
    return x_dict


def forward(model, batch: HeteroData, entity_table: str, *, trim_layers: bool = True,
            checkpoint_encoder: bool = True) -> Tensor:
    """`Model.forward` ile aynı çıktı (yalnızca `gnn="sage"`)."""
    seed_time = batch[entity_table].seed_time
    device = seed_time.device
    x_dict = _encode(model, batch.tf_dict, checkpoint_encoder, device)
    rel_time_dict = model.temporal_encoder(seed_time, batch.time_dict, batch.batch_dict)
    for nt, rel_time in rel_time_dict.items():
        x_dict[nt] = x_dict[nt] + rel_time
    for nt, emb in model.embedding_dict.items():
        x_dict[nt] = x_dict[nt] + emb(batch[nt].n_id)
    if trim_layers:
        need = _needed_rows(batch.edge_index_dict, seed_time.size(0), entity_table, len(model.gnn.convs))
        x_dict = _gnn_trimmed(model.gnn, x_dict, batch.edge_index_dict, need)
        return model.head(x_dict[entity_table])   # son katman yalnızca tohumları (sırasıyla) hesaplar
    x_dict = model.gnn(x_dict, batch.edge_index_dict, batch.num_sampled_nodes_dict, batch.num_sampled_edges_dict)
    return model.head(x_dict[entity_table][: seed_time.size(0)])
