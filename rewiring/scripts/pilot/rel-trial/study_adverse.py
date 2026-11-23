"""Pilot: rel-trial / study-adverse — V0 üzerinde test tabanlı sabit seçimi (docs/pilot_protocol.md §12, configs/pilot_v2.yaml).

Çalıştırma (rewiring/ içinden):
    ../.venv/bin/python scripts/pilot/rel-trial/study_adverse.py            # Windows: ../.venv/Scripts/python.exe
Kesilirse aynı komutla yeniden başlatın; biten koşular atlanır.
Rapor: results/pilot/rel-trial/study-adverse/report.md
"""

from rewiring.training.pilot_driver import main

if __name__ == "__main__":
    main(dataset="rel-trial", task="study-adverse", default_config="pilot_v2.yaml")
