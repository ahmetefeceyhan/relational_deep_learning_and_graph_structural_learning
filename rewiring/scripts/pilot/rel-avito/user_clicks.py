"""Pilot: rel-avito / user-clicks — V0 üzerinde test tabanlı sabit seçimi (docs/pilot_protocol.md).

Çalıştırma (rewiring/ içinden):
    ../.venv/bin/python scripts/pilot/rel-avito/user_clicks.py            # Windows: ../.venv/Scripts/python.exe
Kesilirse aynı komutla yeniden başlatın; biten koşular atlanır.
Rapor: results/pilot/rel-avito/user-clicks/report.md
"""

from rewiring.training.pilot_driver import main

if __name__ == "__main__":
    main(dataset="rel-avito", task="user-clicks")
