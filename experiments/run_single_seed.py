"""Tek bir seed'i TAMAMEN AYRI bir OS sürecinde çalıştırır.

Faz 3.5'te (2026-09-01) bulundu: `verify_confounds.py`'de 5 seed AYNI süreç içinde
art arda çalışınca, tam olarak 5. seed'de sistem RAM/commit'i tükenip süreç
CPU'suz şekilde donuyordu (WorkingSet ~5.4 GB, boş commit 0.67/31.93 GB'a düşmüştü).
`gc.collect()` + `torch.cuda.empty_cache()` seed'ler arasına eklendi ama sorunu
ÇÖZMEDİ -- seed'ler 1-4 arası bellek gerçekten sabit kaldı (temizlik kısmen işe
yaradı), ama seed 5 yine de tek seferde ~4 GB'lık bir sıçrama yaratıp dondu.
**Kanıt:** seed=5, İZOLE (önceki 4 seed olmadan, taze bir süreçte) çalıştırıldığında
159.6 saniyede sorunsuz tamamlandı (test_auroc=0.8024) -- yani sorun seed'in kendi
verisinde/örneklemesinde DEĞİL, önceki 4 seed'in süreçte bıraktığı (Python/CUDA
GC'sinin göremediği, muhtemelen ROCm context'i veya özel örnekleyicinin -- bkz.
`temporal_sampler.py` -- dahili durumuyla ilgili) birikimde. Kullanıcı talimatıyla
(2026-09-01) kalıcı çözüm: her seed'i AYRI bir Python süreci olarak çalıştırmak --
işletim sistemi süreç bitince TÜM belleği garanti geri alır, Python/CUDA GC'sine
güvenmeye gerek kalmaz.

Kullanım (shortcut YOK, V0 rejimi):
    python run_single_seed.py --seed 5 --batch-size 16

Kullanım (shortcut'lu, skor cache'i kullanılarak):
    python run_single_seed.py --seed 5 --batch-size 16 --k 3 --filter hybrid_topm --m 30584

Çıktı: stdout'a `RESULT_JSON:{...}` satırı (rb.run_seed()'in döndürdüğü dict +
`actual_batch_size`). Çağıran süreç (`verify_confounds.py`) bu satırı ayrıştırır.
"""

from __future__ import annotations

import argparse
import json

import run_baseline as rb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--filter", type=str, default=None)
    p.add_argument("--m", type=int, default=None)
    p.add_argument("--max-anchors", type=int, default=1000)
    p.add_argument("--anchor-seed", type=int, default=0)
    args = p.parse_args()

    rb.BATCH_SIZE = args.batch_size

    if args.filter is not None:
        from anchor_utils import select_anchors
        from effective_resistance import DATASET_SPEC, build_homogeneous_graph
        from graph_with_shortcuts import add_shortcuts_to_data
        from relbench import load_dataset
        from run_variants import build_fresh_data
        from verify_confounds import inject_with_score_cache

        db = load_dataset(DATASET_SPEC).get_db()
        full_graph = build_homogeneous_graph(db)
        entity_table = rb.task.entity_table  # "drivers" yerine görev-bağımsız (Faz 6)
        all_drivers = select_anchors(full_graph, entity_table, args.max_anchors, args.anchor_seed)

        edges, _log = inject_with_score_cache(
            db, k=args.k, filter_name=args.filter, m=args.m, anchors=all_drivers
        )
        data, col_stats_dict = build_fresh_data(db)
        add_shortcuts_to_data(
            data, edges, full_graph.table_of, full_graph.offsets, k=args.k, src_table=entity_table
        )
        rb.data = data
        rb.col_stats_dict = col_stats_dict

    result = rb.run_seed(args.seed)
    result["actual_batch_size"] = args.batch_size
    print("RESULT_JSON:" + json.dumps(result))


if __name__ == "__main__":
    main()
