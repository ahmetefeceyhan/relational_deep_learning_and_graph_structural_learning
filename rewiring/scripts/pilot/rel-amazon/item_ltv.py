"""Pilot: rel-amazon / item-ltv — V0 üzerinde test tabanlı sabit seçimi (docs/pilot_protocol.md §12, configs/pilot_v2.yaml).

Çalıştırma (rewiring/ içinden):
    ../.venv/bin/python scripts/pilot/rel-amazon/item_ltv.py            # Windows: ../.venv/Scripts/python.exe
Kesilirse aynı komutla yeniden başlatın; biten koşular atlanır.
Rapor: results/pilot/rel-amazon/item-ltv/report.md
"""

from rewiring.training.pilot_driver import main

if __name__ == "__main__":
    main(dataset="rel-amazon", task="item-ltv", default_config="pilot_v2.yaml")
