"""Tek bir (k, filtre) ikilisi için skor cache'ini ısıtır (hesaplar, diske
yazar) -- TAMAMEN AYRI bir OS sürecinde (Faz 6, 2026-09-02, çoklu-veri-seti
genişlemesi).

Amaç: `verify_confounds.inject_with_score_cache`'in "cache yok -> tam puanlama"
dalı büyük veri setlerinde ne kadar süreceği önceden bilinmiyor (rel-f1'de
176-193 dk, ama rel-avito/rel-event rel-f1'den 280-560× daha fazla düğüme
sahip). Bu adımı ayrı bir süreçte, ZAMAN AŞIMLI olarak çalıştırmak
(`run_multi_dataset.py`'de `subprocess.run(..., timeout=...)`), tek bir veri
setinin puanlaması günlerce sürerse tüm çoklu-veri-seti koşusunu kilitlemesini
önler -- zaman aşımı olursa o veri setinin V3/V4/V5'i (ilgili filtre) atlanır,
V0-V2 sonuçları yine de elde edilir.

Anchor sayısı `--max-anchors` ile sınırlanır (bkz. `anchor_utils.py`) --
`run_single_seed.py` ile AYNI `--max-anchors`/`--anchor-seed` kullanılmalı, aksi
halde cache anahtarı uyuşmaz.

Kullanım:
    python warm_score_cache.py --k 3 --filter hybrid_topm --m 250

Çıktı: stdout'a `LOG_JSON:{...}` satırı (`inject_with_score_cache`'in log'u +
kullanılan anchor sayısı).
"""

from __future__ import annotations

import argparse
import json

from anchor_utils import select_anchors
from effective_resistance import build_homogeneous_graph

import run_baseline as rb
from verify_confounds import inject_with_score_cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--filter", type=str, required=True)
    p.add_argument("--m", type=int, required=True)
    p.add_argument("--max-anchors", type=int, default=1000)
    p.add_argument("--anchor-seed", type=int, default=0)
    args = p.parse_args()

    # `rb.db` yeniden kullanılıyor -- ikinci bir tam `get_db()` yüklemesi
    # yapmamak için (bkz. run_single_seed.py'deki aynı düzeltmenin notu).
    db = rb.db
    rb.check_ram_or_raise("warm_score_cache: rb.db sonrasi")
    full_graph = build_homogeneous_graph(db)
    rb.check_ram_or_raise("warm_score_cache: build_homogeneous_graph sonrasi")
    entity_table = rb.task.entity_table
    anchors = select_anchors(full_graph, entity_table, args.max_anchors, args.anchor_seed)

    _edges, log = inject_with_score_cache(
        db, k=args.k, filter_name=args.filter, m=args.m, anchors=anchors
    )
    rb.check_ram_or_raise("warm_score_cache: inject_with_score_cache sonrasi")
    print("LOG_JSON:" + json.dumps({**log, "n_anchors_used": len(anchors)}))


if __name__ == "__main__":
    main()
