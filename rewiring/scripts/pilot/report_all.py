"""Tüm pilot görevlerinin raporlarını diskteki koşulardan yeniden üretir (koşu başlatmaz).

    ../.venv/bin/python scripts/pilot/report_all.py [--root results/pilot]
"""

import argparse
import traceback
from pathlib import Path

from rewiring.eval.pilot_report import build_summary, build_task_report

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "pilot"))
    root = Path(ap.parse_args().root)
    for plan in sorted(root.glob("*/*/plan.json")):
        try:
            print(build_task_report(plan.parent))
        except Exception:
            print(f"HATA {plan.parent}:\n{traceback.format_exc()}")
    print(build_summary(root))
