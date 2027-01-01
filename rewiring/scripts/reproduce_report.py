"""Rapordaki bütün sonuç tablolarını ve grafikleri tek komutla, kayıtlı seed dosyalarından yeniden üretir (GPU gerekmez).

    python scripts/reproduce_report.py

1. Ana deney, uzun bütçe ve edge scorer istatistikleri seed başına JSON'lardan yeniden hesaplanır ve depodaki dondurulmuş
   raporlarla karşılaştırılır (fark varsa çıkış 1). Dondurulmuş dosyaların üstüne yazılmaz.
2. Tablolar ve grafikler bu özetlerden üretilir (paper/final_report/generated/).
3. `tectonic` kuruluysa PDF derlenir.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_structure  # noqa: E402
import make_report_assets  # noqa: E402
import stage_b  # noqa: E402

REPO_DIR = Path(__file__).resolve().parent.parent
LONG = ["configs/structure/rel-trial_outcome_long.yaml"]


def check(name: str, text: str, frozen: str) -> bool:
    same = text == (REPO_DIR / frozen).read_text(encoding="utf-8")
    print(f"{name}: {'matches' if same else 'DIFFERS FROM'} {frozen}", flush=True)
    return same


def stage_b_summary() -> dict:
    """`stage_b.py --analyse --final` ile aynı analiz; özet geçici klasöre yazılır."""
    S = stage_b.Setup(REPO_DIR / "configs/stage_b/rel-f1.yaml", True)
    with tempfile.TemporaryDirectory() as d:
        write, root = stage_b.write_json_atomic, S.root
        out: dict = {}
        stage_b.write_json_atomic = lambda path, obj: out.update(json.loads(json.dumps(obj, default=float)))
        S.out = lambda task, arm, seed: root / task / arm / f"seed{seed}.json"   # girdiler asıl klasörden
        S.root = Path(d)
        try:
            if stage_b.analyse_all(S):
                raise SystemExit("edge scorer: missing runs")
        finally:
            stage_b.write_json_atomic = write
    return out


def main() -> int:
    main_ = json.loads(json.dumps(analyse_structure.collect(analyse_structure.DEFAULT), default=float))
    long_ = json.loads(json.dumps(analyse_structure.collect(LONG), default=float))
    scorer = stage_b_summary()
    ok = check("main experiment", analyse_structure.render(main_), "results/structure/report.md")
    ok &= check("long budget", analyse_structure.render(long_), "results/structure_long/report.md")
    ok &= check("edge scorer", stage_b.render(scorer), "results/stage_b/rel-f1/report_final.md")
    make_report_assets.build(main_, long_, scorer)
    print("tables and figures: paper/final_report/generated/", flush=True)
    if shutil.which("tectonic"):
        subprocess.run(["tectonic", "--chatter", "minimal", "main.tex"], cwd=REPO_DIR / "paper/final_report", check=True)
        print("report: paper/final_report/main.pdf", flush=True)
    else:
        print("tectonic not found: PDF not rebuilt", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
