"""Anchor (aday-tarama merkezi) seçimi -- Faz 6 (2026-09-02, çoklu-veri-seti
genişlemesi).

rel-f1'de (74K düğüm) tüm 857 `drivers` anchor olarak kullanılmıştı (D4'ün
"örneklenmiş/şema-seviyesi" kısayolunun bilinçli olarak ATLANMASI, kullanıcı
onayıyla -- bkz. Task 3.2 notu). Faz 6'nın yeni veri setleri (rel-avito: 20.6M,
rel-event: 41.3M satır -- rel-f1'den 280-560× büyük) için TÜM entity'leri
anchor kullanmak, k=3 aday üretiminde (hub düğümlerden geçen yollar) kombinatoryal
patlamaya yol açar -- rel-f1'de zaten 857 anchor'dan 3.87M aday çıkmıştı (k=3,
filtresiz); orantısal olarak büyük veri setlerinde bu yüz milyonlarca/milyarlarca
adaya çıkabilir, ne bellekte ne disk'te pratik olur.

Çözüm: D4'ün ORİJİNAL varsayılanına dönülüyor -- sabit-seed'li rastgele
örneklemeyle anchor sayısı bir tavana (`max_anchors`) sınırlanıyor. `n_entities
<= max_anchors` olan veri setlerinde (ör. rel-f1, 857 <= 1000) TÜM entity'ler
kullanılır -- rel-f1'in Faz 1-3.5'teki sonuçları bu fonksiyonla YENİDEN
üretilebilir (davranış değişmez, geriye dönük uyumlu).

🚨 KRİTİK: Bu fonksiyon, skor cache'inin anahtarına giren TAM anchor listesini
üretir (bkz. verify_confounds._cache_key). `run_single_seed.py` ve
`warm_score_cache.py` AYNI `max_anchors`/`sample_seed` değerleriyle çağırmalı,
aksi halde cache anahtarı uyuşmaz ve her seferinde yeniden puanlama tetiklenir.
"""

from __future__ import annotations

import numpy as np


def select_anchors(full_graph, entity_table: str, max_anchors: int, sample_seed: int = 0) -> list[int]:
    """`entity_table` tipindeki düğümlerin (global id uzayında) anchor listesi.

    `n_entities <= max_anchors` ise TÜMÜ (sıralı) döner. Aksi halde, sabit
    `sample_seed`'li `np.random.default_rng` ile TEKRARLANABİLİR bir rastgele
    alt küme seçilir (sıralı döndürülür -- deterministik, okunabilir cache
    dosya adları için)."""
    entity_offset = full_graph.offsets[entity_table]
    n_entities = int((full_graph.table_of == entity_table).sum())
    if n_entities <= max_anchors:
        idx = np.arange(n_entities)
    else:
        rng = np.random.default_rng(sample_seed)
        idx = np.sort(rng.choice(n_entities, size=max_anchors, replace=False))
    return [entity_offset + int(i) for i in idx]
