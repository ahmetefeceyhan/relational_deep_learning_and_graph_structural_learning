"""Saf PyTorch heterojen zaman-farkındalıklı komşu örnekleyici.

NEDEN VAR: RelBench'in resmi `torch_geometric.loader.NeighborLoader`'ı,
komşu örnekleme için `pyg-lib` veya `torch-sparse` C++ uzantısını zorunlu
kılıyor (pure-Python fallback yok, torch_geometric 2.8.0 doğrulandı).
Hedef makinedeki AMD ROCm 7.2.1 Windows torch derlemesi, bu uzantıların
ihtiyaç duyduğu bazı `c10` sembollerini export etmiyor (hem hazır wheel hem
`/std:c++17` ile kaynaktan derleme aynı `c10::ValueError` linker hatasında
tıkandı — Task 1.1 hazırlığında keşfedildi, 2026-08-31). Bu modül, sadece
örnekleme adımını (NeighborLoader'ın yaptığı iş) saf PyTorch ile yeniden
üretir; model, eğitim döngüsü ve değerlendirme kodu (`model.py`,
`run_baseline.py`) resmi RelBench örneğiyle birebir aynı kalır (Karar D1).

Semantik (RelBench/PyG'nin `NeighborLoader(time_attr=..., temporal_strategy=
"uniform")` davranışıyla eşleştirilmeye çalışıldı):
- Her tohum (seed) düğüm kendi ayrık (disjoint) alt-grafını alır — bir düğüm
  birden fazla tohum için ayrı ayrı örneklenebilir (aynı global id, farklı
  `batch` indeksi).
- Zaman kısıtı SEED'in kendi `seed_time`'ına göredir ve tüm hoplarda sabit
  kalır (ara düğümün zamanına göre değil) — "center node" = alt-grafın
  tohumu. Bir düğüm zaman bilgisine sahipse (`time_attr` o node type'ta
  varsa) yalnızca `time <= seed_time` olan adaylar örneklenebilir.
- `temporal_strategy="uniform"`: geçerli adaylar `num_neighbors[hop]`'tan
  fazlaysa aralarından **yerine koymadan rastgele** seçilir (PyG'nin
  "uniform" stratejisiyle eşdeğer).
- `temporal_strategy="last"`: geçerli adaylardan en yeni `num_neighbors[hop]`
  tanesi (eşit zaman rastgele kırılır). Zamansız hedef tiplerde uniform'a düşer.
  Pilot Blok 5 için eklendi (docs/pilot_protocol.md).
- Zaman bilgisi olmayan node type'lar (ör. `drivers`, `circuits`,
  `constructors` — statik tablolar) hiçbir zaman filtrelenmez.

Bilinçli fark: RelBench'in C++ örnekleyicisiyle bit-bit aynı rastgele
örnekleme sonucu üretilmez (farklı RNG akışı), ama istatistiksel semantik
(zaman kısıtı + tekdüze örnekleme + ayrık alt-graf) eşdeğerdir.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType, NodeType


def injected_edge_types(node_type: NodeType, entity_type: NodeType) -> Tuple[EdgeType, EdgeType]:
    """Aşama B eklenen kenar tipleri: (T, "s1_to_<E>", E) ve (E, "rev_s1_to_<E>", T)."""
    return ((node_type, f"s1_to_{entity_type}", entity_type),
            (entity_type, f"rev_s1_to_{entity_type}", node_type))


def add_injected_edge_types(data: HeteroData, node_types, entity_type: NodeType) -> None:
    """Grafa boş eklenen-kenar tipleri koyar: model (HeteroConv) bu tipler için katman kurar."""
    for nt in node_types:
        for et in injected_edge_types(nt, entity_type):
            data[et].edge_index = torch.zeros(2, 0, dtype=torch.long)


class TemporalHeteroLoader:
    """`torch_geometric.loader.NeighborLoader` ile aynı arayüzün bir alt kümesi.

    Yalnızca `run_baseline.py`'nin kullandığı kadarını destekler: `__len__`,
    `__iter__` (her adımda bir `HeteroData` mini-batch döndürür).
    """

    def __init__(
        self,
        data: HeteroData,
        num_neighbors: List[int],
        time_attr: str,
        input_nodes: Tuple[NodeType, Tensor],
        input_time: Optional[Tensor],
        transform,
        batch_size: int,
        temporal_strategy: str = "uniform",
        shuffle: bool = False,
        num_workers: int = 0,
        persistent_workers: bool = False,
        inject: Optional[Tuple[Tensor, List[NodeType], Tensor]] = None,
    ):
        assert temporal_strategy in ("uniform", "last"), (
            f"temporal_strategy={temporal_strategy!r} desteklenmiyor ('uniform' | 'last')"
        )
        assert time_attr == "time"

        self.temporal_strategy = temporal_strategy
        self.data = data
        self.num_neighbors = list(num_neighbors)
        self.entity_type, self.seed_nodes = input_nodes
        self.seed_time = input_time
        self.transform = transform
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.node_types = data.node_types
        self.edge_types = data.edge_types
        self.time_dict_full: Dict[NodeType, Tensor] = {
            nt: data[nt].time for nt in self.node_types if "time" in data[nt]
        }
        self.num_nodes_dict = {nt: data[nt].num_nodes for nt in self.node_types}

        # Aşama B (docs/stage_b_protocol.md §3): tohum başına eklenen düğümler. inject = (ptr, types, gid):
        # tohum satırı r için ptr[r]:ptr[r+1] aralığındaki girdiler (types[e] tipinde gid[e] düğümü). Her biri
        # tohumun alt-grafına 1. adım düğümü olarak girer, (T, "s1_to_<E>", E) ve (E, "rev_s1_to_<E>", T)
        # kenarlarıyla bağlanır ve 2. adımda normal FK kenarlarıyla (tohum zamanı filtresiyle) genişletilir.
        self.inject = inject
        if inject is not None:
            ptr, types, gid = inject
            assert ptr.numel() == len(self.seed_nodes) + 1 and len(types) == gid.numel() == int(ptr[-1])
            for nt in set(types):
                for et in injected_edge_types(nt, self.entity_type):
                    assert et in self.edge_types, f"{et} grafta yok (add_injected_edge_types çağrılmalı)"

        # dst_type -> [(edge_type, (ptr, col))] — CSC komşuluk: her dst düğümü için ona
        # kenar veren src düğümleri. PyG NeighborLoader ile aynı yön: (A, r, B) kenar tipinde
        # B tipindeki frontier düğümü, kendisine mesaj gönderen A komşularını örnekler ve
        # kenar A(yeni) -> B(frontier) olarak saklanır. Böylece mesajlar tohuma DOĞRU akar
        # (2-hop düğümler 1-hop'a, 1-hop tohuma). 2026-12-01 öncesi CSR src->dst yönündeydi:
        # kenar frontier -> yeni saklanıyordu ve 2-hop bilgisi tohuma hiç ulaşmıyordu
        # (bkz. progress.md, Hafta 3 sampler yön hatası).
        self.adj: Dict[NodeType, List[Tuple[EdgeType, Tuple[Tensor, Tensor]]]] = {}
        for et in self.edge_types:
            _, _, dst_type = et
            edge_index = data[et].edge_index
            csc = self._to_csr(edge_index.flip(0), self.num_nodes_dict[dst_type])
            self.adj.setdefault(dst_type, []).append((et, csc))

    @staticmethod
    def _to_csr(edge_index: Tensor, num_src: int) -> Tuple[Tensor, Tensor]:
        src, dst = edge_index[0], edge_index[1]
        order = torch.argsort(src, stable=True)
        src_sorted, dst_sorted = src[order], dst[order]
        counts = torch.bincount(src_sorted, minlength=num_src)
        ptr = torch.zeros(num_src + 1, dtype=torch.long)
        ptr[1:] = torch.cumsum(counts, dim=0)
        return ptr, dst_sorted

    def __len__(self) -> int:
        return math.ceil(len(self.seed_nodes) / self.batch_size)

    def __iter__(self):
        n = len(self.seed_nodes)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            batch_idx = order[start : start + self.batch_size]
            yield self._sample_batch(batch_idx)

    def _expand_edge_type_vectorized(
        self,
        et: EdgeType,
        ptr: Tensor,
        col: Tensor,
        frontier_gid: Tensor,
        frontier_seed: Tensor,
        fanout: int,
        seed_times: Optional[Tensor],
    ) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
        """Tek (frontier tipi, edge_type) çifti için TÜM tohum-alt-graflarındaki
        tüm frontier düğümlerinin adaylarını tek seferde (döngüsüz, tensor
        operasyonlarıyla) toplar, zaman filtresi uygular ve grup başına (yani
        frontier düğümü başına) en fazla `fanout` adayı yerine koymadan
        rastgele seçer. Python döngüsü yok — F (frontier boyutu) onbinlerce
        olsa da bu tek seferlik vektörize işlemler saniyenin çok altında sürer.

        Döner: (kept_group, kept_dst_gid, kept_seed_idx) — `kept_group`
        `frontier_gid`/`frontier_seed`'e indeks; None ise hiç aday yok.
        """
        F = frontier_gid.numel()
        if F == 0:
            return None
        lo = ptr[frontier_gid]
        hi = ptr[frontier_gid + 1]
        deg = hi - lo
        total = int(deg.sum().item())
        if total == 0:
            return None

        group_idx = torch.repeat_interleave(torch.arange(F), deg)
        cum_deg_excl = torch.cumsum(deg, dim=0) - deg
        pos_in_group = torch.arange(total) - cum_deg_excl[group_idx]
        flat_ptr = lo[group_idx] + pos_in_group
        flat_col = col[flat_ptr]
        flat_seed_idx = frontier_seed[group_idx]

        # Örneklenen komşu, kenar tipinin KAYNAK tipindedir (CSC, bkz. __init__).
        nbr_type = et[0]
        dst_time = self.time_dict_full.get(nbr_type)
        if dst_time is not None and seed_times is not None:
            cutoff = seed_times[flat_seed_idx]
            valid = dst_time[flat_col] <= cutoff
        else:
            valid = torch.ones(total, dtype=torch.bool)
        if not bool(valid.any()):
            return None

        # Geçersiz (zaman kısıtını sağlamayan) adayları sıralamadan ÖNCE at.
        # Aksi halde geçersizlere verilen bir "sonsuz" anahtar, grup blok
        # sınırlarını bozup komşu gruba karışabilir (fanout sınırının bir
        # sonraki düğümde sessizce delinmesine yol açar — bulundu ve düzeltildi,
        # bkz. 2026-08-31 baseline koşusu: gözlenen tam olarak buydu).
        v_group_idx = group_idx[valid]
        v_flat_col = flat_col[valid]
        v_total = v_group_idx.numel()

        v_deg = torch.bincount(v_group_idx, minlength=F)
        v_cum_deg_excl = torch.cumsum(v_deg, dim=0) - v_deg

        if self.temporal_strategy == "last" and dst_time is not None:
            # "last" (PyG temporal_strategy="last" karşılığı): grup içinde en YENİ
            # `fanout` aday. Eşit zamanlar rastgele kırılır: önce rastgele permütasyon,
            # sonra zamana göre azalan kararlı sıralama, sonra gruba göre kararlı sıralama.
            perm = torch.randperm(v_total)
            o1 = perm[torch.argsort(-dst_time[v_flat_col][perm], stable=True)]
            order = o1[torch.argsort(v_group_idx[o1], stable=True)]
        else:
            # "uniform" — ya da zaman bilgisi olmayan hedef tip (statik tablo), "last"ta da
            # sıralanacak bir zaman yok, tekdüze seçilir.
            rand_keys = torch.rand(v_total, dtype=torch.float64)
            # Tamsayı kısmı grup, kesirli kısmı (rastgele anahtar, [0,1)) grup içi
            # sıralamayı belirler -> tek argsort ile "grup başına rastgele sıralı" elde edilir.
            composite = v_group_idx.to(torch.float64) + rand_keys
            order = torch.argsort(composite)
        sorted_group = v_group_idx[order]
        sorted_flat_col = v_flat_col[order]
        rank_in_group = torch.arange(v_total) - v_cum_deg_excl[sorted_group]

        keep_mask = torch.ones(v_total, dtype=torch.bool)
        if fanout >= 0:
            keep_mask = rank_in_group < fanout
        if not bool(keep_mask.any()):
            return None

        kept_group = sorted_group[keep_mask]
        kept_dst_gid = sorted_flat_col[keep_mask]
        kept_seed_idx = frontier_seed[kept_group]
        return kept_group, kept_dst_gid, kept_seed_idx

    def _inject(self, batch_idx, seed_times, sampled_index, n_id_list, batch_list, edge_lists, new_frontier):
        """1. adım sonunda eklenen düğümler (bkz. __init__). Düğüm bu tohum için zaten örneklenmişse yeniden
        eklenmez, yalnızca doğrudan kenar eklenir. Yeni düğümler 1. adım frontier'ına katılır."""
        ptr, types, gid = self.inject
        E = self.entity_type
        add: Dict[NodeType, Tuple[List[int], List[int], List[int]]] = {}
        for i, row in enumerate(batch_idx.tolist()):
            for e in range(int(ptr[row]), int(ptr[row + 1])):
                nt, g = types[e], int(gid[e])
                if seed_times is not None and nt in self.time_dict_full:
                    # Seçim yalnızca t'den önce görünen düğümleri verir; burası yalnızca güvenlik kontrolü.
                    assert int(self.time_dict_full[nt][g]) <= int(seed_times[i]), "eklenen düğüm gelecekte"
                key = (g, i)
                loc = sampled_index[nt].get(key)
                if loc is None:
                    loc = len(n_id_list[nt])
                    sampled_index[nt][key] = loc
                    n_id_list[nt].append(g)
                    batch_list[nt].append(i)
                    a = add.setdefault(nt, ([], [], []))
                    a[0].append(loc); a[1].append(g); a[2].append(i)
                fwd, rev = injected_edge_types(nt, E)
                edge_lists[fwd][0].append(loc)   # eklenen düğüm -> tohum (seed'in yerel indeksi = i)
                edge_lists[fwd][1].append(i)
                edge_lists[rev][0].append(i)
                edge_lists[rev][1].append(loc)
        for nt, (loc, g, sd) in add.items():
            t = (torch.tensor(loc, dtype=torch.long), torch.tensor(g, dtype=torch.long),
                 torch.tensor(sd, dtype=torch.long))
            if nt in new_frontier:
                t = tuple(torch.cat([a, b]) for a, b in zip(new_frontier[nt], t))
            new_frontier[nt] = t

    def _sample_batch(self, batch_idx: Tensor) -> HeteroData:
        B = len(batch_idx)
        seeds = self.seed_nodes[batch_idx]
        seed_times = self.seed_time[batch_idx] if self.seed_time is not None else None

        # (global_id, seed_idx) -> bu batch içindeki yerel indeks (tip başına)
        sampled_index: Dict[NodeType, Dict[Tuple[int, int], int]] = {
            nt: {} for nt in self.node_types
        }
        n_id_list: Dict[NodeType, List[int]] = {nt: [] for nt in self.node_types}
        batch_list: Dict[NodeType, List[int]] = {nt: [] for nt in self.node_types}
        edge_lists: Dict[EdgeType, Tuple[List[int], List[int]]] = {
            et: ([], []) for et in self.edge_types
        }

        entity_type = self.entity_type
        for i in range(B):
            gid = int(seeds[i])
            sampled_index[entity_type][(gid, i)] = len(n_id_list[entity_type])
            n_id_list[entity_type].append(gid)
            batch_list[entity_type].append(i)

        # frontier: node_type -> (local_idx tensor, global_id tensor, seed_idx tensor)
        frontier: Dict[NodeType, Tuple[Tensor, Tensor, Tensor]] = {
            entity_type: (torch.arange(B), seeds.clone().long(), torch.arange(B))
        }

        for hop, fanout in enumerate(self.num_neighbors):
            # Aşama A: her (frontier tipi, edge_type) için vektörize aday toplama —
            # sonuçları hedef node_type'a göre grupla (birden fazla kenar tipi
            # aynı komşu tipine akabilir, ör. results VE qualifying -> races tohumundan).
            pending: Dict[NodeType, List[Tuple[EdgeType, Tensor, Tensor, Tensor]]] = {}
            for ftype, (frontier_local, frontier_gid, frontier_seed) in frontier.items():
                if ftype not in self.adj or frontier_gid.numel() == 0:
                    continue
                for et, (ptr, col) in self.adj[ftype]:
                    result = self._expand_edge_type_vectorized(
                        et, ptr, col, frontier_gid, frontier_seed, fanout, seed_times
                    )
                    if result is None:
                        continue
                    kept_group, kept_dst_gid, kept_seed_idx = result
                    kept_src_local = frontier_local[kept_group]
                    pending.setdefault(et[0], []).append(
                        (et, kept_src_local, kept_dst_gid, kept_seed_idx)
                    )

            # Aşama B: hedef tipe göre toplanan (fanout ile zaten sınırlanmış,
            # dolayısıyla artık küçük) aday listesi üzerinde deduplikasyon +
            # yerel indeks atama — burada saf Python döngüsü var ama yalnızca
            # tensor işlemi olmayan ucuz dict/list operasyonları içeriyor.
            new_frontier: Dict[NodeType, Tuple[Tensor, Tensor, Tensor]] = {}
            for nbr_type, items in pending.items():
                dst_gid_list = torch.cat([x[2] for x in items]).tolist()
                seed_idx_list = torch.cat([x[3] for x in items]).tolist()
                src_local_list = torch.cat([x[1] for x in items]).tolist()
                et_list: List[EdgeType] = []
                for et, src_l, _, _ in items:
                    et_list.extend([et] * src_l.numel())

                existing = sampled_index[nbr_type]
                new_local: List[int] = []
                new_gid: List[int] = []
                new_seed: List[int] = []
                for j in range(len(dst_gid_list)):
                    c, seed_idx = dst_gid_list[j], seed_idx_list[j]
                    key = (c, seed_idx)
                    loc = existing.get(key)
                    if loc is None:
                        loc = len(n_id_list[nbr_type])
                        existing[key] = loc
                        n_id_list[nbr_type].append(c)
                        batch_list[nbr_type].append(seed_idx)
                        new_gid.append(c)
                        new_seed.append(seed_idx)
                        new_local.append(loc)
                    et_j = et_list[j]
                    # yeni (komşu) düğüm -> frontier düğümü: mesaj tohuma doğru akar
                    edge_lists[et_j][0].append(loc)
                    edge_lists[et_j][1].append(src_local_list[j])

                if new_local:
                    new_frontier[nbr_type] = (
                        torch.tensor(new_local, dtype=torch.long),
                        torch.tensor(new_gid, dtype=torch.long),
                        torch.tensor(new_seed, dtype=torch.long),
                    )

            if hop == 0 and self.inject is not None:
                self._inject(batch_idx, seed_times, sampled_index, n_id_list, batch_list, edge_lists,
                             new_frontier)
            frontier = new_frontier
            if not frontier:
                break

        batch = HeteroData()
        for nt in self.node_types:
            n_id = torch.tensor(n_id_list[nt], dtype=torch.long)
            batch[nt].tf = self.data[nt].tf[n_id]
            batch[nt].n_id = n_id
            batch[nt].batch = torch.tensor(batch_list[nt], dtype=torch.long)
            if nt in self.time_dict_full:
                batch[nt].time = self.time_dict_full[nt][n_id]
            # model.py (resmi kod) `batch.num_sampled_nodes_dict`'e doğrudan erişiyor;
            # HeteroData.collect() hiçbir depoda bu öznitelik yoksa KeyError fırlatıyor.
            # HeteroGraphSAGE.forward() değeri hiç kullanmıyor (bkz. relbench.modeling.nn),
            # o yüzden içerik önemsiz — sadece anahtarın var olması yeterli.
            batch[nt].num_sampled_nodes = [n_id.numel()]
        for et in self.edge_types:
            src_l, dst_l = edge_lists[et]
            batch[et].edge_index = torch.tensor([src_l, dst_l], dtype=torch.long)
            batch[et].num_sampled_edges = [len(src_l)]

        batch[entity_type].seed_time = (
            seed_times.clone() if seed_times is not None else torch.zeros(B, dtype=torch.long)
        )
        # AttachTargetTransform indexes the original (row-ordered) target tensor by this —
        # NOT the node id, since the same entity can recur with different timestamps/labels.
        batch[entity_type].input_id = batch_idx.clone()

        if self.transform is not None:
            batch = self.transform(batch)

        return batch
