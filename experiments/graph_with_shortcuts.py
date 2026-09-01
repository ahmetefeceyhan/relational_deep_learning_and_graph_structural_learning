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
) -> HeteroData:
    """`edges`: `shortcut_injection.ShortcutEdge` listesi (global id uzayında).
    `data`'yı YERİNDE değiştirir ve döndürür."""
    by_dst_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for e in edges:
        dst_type = full_graph_table_of[e.v]
        u_local = e.u - full_graph_offsets["drivers"]
        v_local = e.v - full_graph_offsets[dst_type]
        by_dst_type[dst_type].append((u_local, v_local))

    for dst_type, pairs in by_dst_type.items():
        src = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        dst = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        fwd_et = ("drivers", f"shortcut_k{k}_to_{dst_type}", dst_type)
        rev_et = (dst_type, f"rev_shortcut_k{k}_to_{dst_type}", "drivers")
        data[fwd_et].edge_index = torch.stack([src, dst])
        data[rev_et].edge_index = torch.stack([dst, src])

    return data
