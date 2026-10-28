"""Pilot: rel-f1 / driver-position — V0 üzerinde test tabanlı sabit seçimi (docs/pilot_protocol.md).

Çalıştırma (rewiring/ içinden):
    ../.venv/bin/python scripts/pilot/rel-f1/driver_position.py            # Windows: ../.venv/Scripts/python.exe
Kesilirse aynı komutla yeniden başlatın; biten koşular atlanır.
Rapor: results/pilot/rel-f1/driver-position/report.md
"""

from rewiring.training.pilot_driver import main

if __name__ == "__main__":
    main(dataset="rel-f1", task="driver-position")
