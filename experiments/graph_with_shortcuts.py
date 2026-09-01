"""Shortcut kenarlarını (Task 3.1'in `ShortcutEdge` listesi) resmi `HeteroData`
grafına (run_baseline.py'nin kullandığı `data` nesnesi) enjekte eder.

Yeni edge_type isimlendirmesi, mevcut `f2p_`/`rev_f2p_` kuralıyla tutarlı:
  ('drivers', 'shortcut_k{k}_to_{dst_type}', dst_type)
  (dst_type, 'rev_shortcut_k{k}_to_{dst_type}', 'drivers')

model.py'ye HİÇBİR değişiklik gerekmiyor — HeteroGraphSAGE, `data.edge_types`'ı
Model kurulurken dinamik okuyor (Karar D1 korunur, bkz. Task 3.1 notları).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import HeteroData


def add_shortcuts_to_data(
    data: HeteroData,
    edges: list,
    full_graph_table_of: np.ndarray,
    full_graph_offsets: dict,
    k: int,
    src_table: str = "drivers",
) -> HeteroData:
    """`edges`: `shortcut_injection.ShortcutEdge` listesi (global id uzayında).
    `data`'yı YERİNDE değiştirir ve döndürür.

    `src_table`: anchor/entity tablosunun adı -- varsayılan "drivers" (rel-f1,
    Faz 1-3.5), Faz 6'nın çoklu-veri-seti genişlemesinde her görevin kendi
    `task.entity_table`'ı geçirilir."""
    by_dst_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for e in edges:
        dst_type = full_graph_table_of[e.v]
        u_local = e.u - full_graph_offsets[src_table]
        v_local = e.v - full_graph_offsets[dst_type]
        by_dst_type[dst_type].append((u_local, v_local))

    for dst_type, pairs in by_dst_type.items():
        src = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        dst = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        fwd_et = (src_table, f"shortcut_k{k}_to_{dst_type}", dst_type)
        rev_et = (dst_type, f"rev_shortcut_k{k}_to_{dst_type}", src_table)
        # Aynı (k, dst_type) için ikinci bir çağrı, ilkinin kenarlarını SESSİZCE
        # silerdi. Task 3.2'de her varyant taze `data` ile başladığı için sorun
        # çıkmadı, ama Task 3.3'ün m-sweep'i `data`'yı yeniden kullanırsa bu
        # sessiz bir veri kaybı olurdu — açık hata vermek doğrusu.
        if fwd_et in data.edge_types or rev_et in data.edge_types:
            raise ValueError(
                f"{fwd_et} zaten mevcut — `data` üzerine ikinci kez shortcut "
                f"enjekte ediliyor. Her varyant için TAZE bir `data` inşa edin "
                f"(bkz. run_variants.build_fresh_data)."
            )
        data[fwd_et].edge_index = torch.stack([src, dst])
        data[rev_et].edge_index = torch.stack([dst, src])

    return data
