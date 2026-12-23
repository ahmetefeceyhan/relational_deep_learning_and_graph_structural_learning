"""Zincirin durumunu özetler (salt okunur; koşular sürerken güvenle çağrılır). Skor göstermez.

    python scripts/chain_status.py [--configs a.yaml ...]

Satırlar: chain.log'un sonu, en son yazan adım log'u, görev başına biten/beklenen koşu ve kalan süre, uyarılar.
Çıkış: 0 uyarı yok · 1 uyarı var.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_structure import DEFAULT  # noqa: E402
from run_structure import REPO_DIR, Setup  # noqa: E402

STALE_MIN = 60     # hiçbir log bu kadar dakikadır yazılmadıysa zincir takılmış olabilir


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT)
    a = ap.parse_args()
    warn: list[str] = []

    logs = REPO_DIR / "results" / "chain"
    chain = (logs / "chain.log").read_text(encoding="utf-8").splitlines() if (logs / "chain.log").exists() else []
    print("chain.log (son 8 satır):", *(f"  {x}" for x in chain[-8:]), sep="\n")
    files = sorted(logs.glob("*.log"), key=lambda p: p.stat().st_mtime)
    if files:
        age = (time.time() - files[-1].stat().st_mtime) / 60
        print(f"\nson yazan log: {files[-1].name}, {age:.0f} dk önce")
        if age > STALE_MIN and not any(x in (chain or [""])[-1] for x in ("ALL DONE", "BAŞLATILMADI")):
            warn.append(f"{age:.0f} dakikadır log yazılmadı: zincir durmuş ya da takılmış olabilir")

    print("\nyapı deneyi:")
    for cp in a.configs:
        S = Setup(REPO_DIR / cp)
        for task in S.cfg["tasks"]:
            done, left, peak, cells = 0, 0.0, 0.0, []
            for arm in S.cfg["arms"]:
                rs = [json.loads(p.read_text(encoding="utf-8")) for s in S.seeds if (p := S.out(task, arm, s)).exists()]
                done += len(rs)
                sec = float(np.mean([r["train_seconds"] for r in rs])) if rs else None
                left = left + (len(S.seeds) - len(rs)) * sec if sec is not None else float("nan")
                cells.append(f"{arm} {len(rs)}/{len(S.seeds)}" + (f" ({sec / 60:.0f} dk)" if rs else ""))
                for r in rs:
                    peak = max([peak] + [p[1] for p in r["gpu_peak_gb"] or []])
                    if not r["meta"]["device"].startswith("cuda"):
                        warn.append(f"{task} {arm} seed {r['seed']}: GPU'da koşmamış ({r['meta']['device']})")
                    if r["meta"]["git"]["dirty"]:
                        warn.append(f"{task} {arm} seed {r['seed']}: kod commit'lenmemiş değişiklikle koşmuş")
            total = len(S.seeds) * len(S.cfg["arms"])
            eta = "bitti" if done == total else "kalan süre henüz bilinmiyor" if np.isnan(left) else f"kalan ~{left / 3600:.1f} sa"
            print(f"  {S.cfg['dataset']}/{task}: {done}/{total}, {eta}, GPU tepe {peak:.1f} GB\n    " + " · ".join(cells))
        for p in sorted((S.root / "_invalid").rglob("seed*.json")):
            again = (S.root / p.relative_to(S.root / "_invalid")).exists()
            warn.append(f"geçersiz sonuç: {p.relative_to(REPO_DIR).as_posix()}" + (" (sonradan başarıyla koştu)" if again else ""))

    C = yaml.safe_load((REPO_DIR / "configs/stage_b/rel-f1.yaml").read_text(encoding="utf-8"))
    root, n = REPO_DIR / C["output"]["root"], len(C["tasks"]) * len(C["arms"])
    have = [s for t in C["tasks"] for arm in C["arms"] for s in range(1, C["final_seeds"] + 1)
            if (root / t / arm / f"seed{s}.json").exists()]
    print(f"\nAşama B: seed 1–{len(C['seeds'])} {sum(s in C['seeds'] for s in have)}/{n * len(C['seeds'])}, "
          f"toplam (20 seed) {len(have)}/{n * C['final_seeds']}")

    print("\nuyarılar:" if warn else "\nuyarı yok", *(f"  - {w}" for w in warn), sep="\n")
    return int(bool(warn))


if __name__ == "__main__":
    raise SystemExit(main())
