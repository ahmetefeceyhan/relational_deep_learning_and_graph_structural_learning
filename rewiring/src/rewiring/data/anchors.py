"""Anchor (aday-tarama merkezi) seçimi — `legacy/experiments/anchor_utils.py`'nin birebir taşıması.

Büyük veri setlerinde tüm entity'leri anchor yapmak k=3 aday taramasını patlatır; bu yüzden sabit seed'li
rastgele örneklemeyle `max_anchors` tavanı uygulanır. `n_entities <= max_anchors` ise hepsi (sıralı) döner
(rel-f1: 857 sürücünün tamamı). Skor cache'i anahtarı bu listeye bağlıdır; aynı `max_anchors`/`sample_seed`
her yerde aynı listeyi üretmelidir.
"""

from __future__ import annotations

import numpy as np


def select_anchors(full_graph, entity_table: str, max_anchors: int, sample_seed: int = 0) -> list[int]:
    """`entity_table` düğümlerinin global id'leri; en fazla `max_anchors` tane, sıralı ve tekrarlanabilir."""
    entity_offset = full_graph.offsets[entity_table]
    n_entities = int((full_graph.table_of == entity_table).sum())
    if n_entities <= max_anchors:
        idx = np.arange(n_entities)
    else:
        rng = np.random.default_rng(sample_seed)
        idx = np.sort(rng.choice(n_entities, size=max_anchors, replace=False))
    return [entity_offset + int(i) for i in idx]
