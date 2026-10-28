"""Pilot karar kuralı (ön-kayıt: docs/pilot_protocol.md §5).

1. a* = seed ortalaması en iyi aday.
2. Her diğer aday c için seed-eşli iyileşme farkı d_c = metric(a*) - metric(c)
   (düşük-iyi metriklerde işaret çevrilir), SE_c = sd(d_c, ddof=1) / sqrt(n).
3. mean(d_c) <= SE_c olan adaylar a* ile EŞİT sayılır.
4. Eşitler kümesinden en ucuz olan seçilir: maliyet, sonra tepe bellek, sonra en iyi ortalama.

Saf fonksiyon; I/O yok. Eksik seed'li aday kabul edilmez (sessiz düşürme yok):
çağıran taraf ya tüm seed'leri tamamlar ya da adayı gerekçesiyle `excluded`'a koyar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Candidate:
    scores: Dict[int, float]          # seed -> best-val skoru
    cost: float                       # örn. best epoch'a kadar ortalama eğitim saniyesi
    peak_mem: float = 0.0             # GB; eşitlik kırıcı


@dataclass
class Decision:
    chosen: str
    best_by_mean: str
    higher_is_better: bool
    n_seeds: int
    stats: Dict[str, dict] = field(default_factory=dict)
    tied: List[str] = field(default_factory=list)
    excluded: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chosen": self.chosen,
            "best_by_mean": self.best_by_mean,
            "higher_is_better": self.higher_is_better,
            "n_seeds": self.n_seeds,
            "tied_with_best": self.tied,
            "excluded": self.excluded,
            "stats": self.stats,
            "rule": "1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)",
        }


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)


def _sd(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def select_one_se(
    candidates: Dict[str, Candidate],
    higher_is_better: bool,
    excluded: Optional[Dict[str, str]] = None,
) -> Decision:
    if not candidates:
        raise ValueError("Karar için en az bir aday gerekli.")
    seed_sets = {cid: frozenset(c.scores) for cid, c in candidates.items()}
    seeds = next(iter(seed_sets.values()))
    bad = [cid for cid, s in seed_sets.items() if s != seeds]
    if bad:
        raise ValueError(f"Adayların seed kümeleri eşleşmiyor (eşli test yapılamaz): {bad}")
    seeds = sorted(seeds)
    n = len(seeds)
    sign = 1.0 if higher_is_better else -1.0

    means = {cid: _mean([c.scores[s] for s in seeds]) for cid, c in candidates.items()}
    best = max(means, key=lambda cid: sign * means[cid])

    stats: Dict[str, dict] = {}
    tied = [best]
    for cid, c in candidates.items():
        vals = [c.scores[s] for s in seeds]
        entry = {
            "mean": means[cid],
            "std": _sd(vals),
            "scores": {str(s): c.scores[s] for s in seeds},
            "cost": c.cost,
            "peak_mem": c.peak_mem,
        }
        if cid != best:
            d = [sign * (candidates[best].scores[s] - c.scores[s]) for s in seeds]
            mean_d = _mean(d)
            se_d = _sd(d) / math.sqrt(n)
            is_tied = mean_d <= se_d
            entry.update({"mean_gap_to_best": mean_d, "se_gap": se_d, "tied_with_best": is_tied})
            if is_tied:
                tied.append(cid)
        else:
            entry.update({"mean_gap_to_best": 0.0, "se_gap": 0.0, "tied_with_best": True})
        stats[cid] = entry

    chosen = min(
        tied,
        key=lambda cid: (candidates[cid].cost, candidates[cid].peak_mem, -sign * means[cid]),
    )
    return Decision(
        chosen=chosen,
        best_by_mean=best,
        higher_is_better=higher_is_better,
        n_seeds=n,
        stats=stats,
        tied=sorted(tied),
        excluded=dict(excluded or {}),
    )


def select_epochs(
    curves: Dict[int, List[float]],
    higher_is_better: bool,
) -> Decision:
    """Blok 1b: seçilen (bs, lr) adayının seed başı epoch-başı val eğrilerinden epoch sayısı.

    Aday E'nin skoru = epoch E'deki val değeri (klasik 1-SE early-stopping); maliyet = E.
    En iyi ortalama E'den 1 SE'den fazla geride olmayan EN KÜÇÜK E seçilir.

    "E'ye kadar görülen en iyi val" KULLANILMAZ (protokol §5a, 2026-10-28 düzeltmesi): o seri
    seed başına monoton olduğundan eşli farklar hiç negatif olmaz; kural, gürültünün maksimumunu
    almaya yarayan her ek epoch'u "anlamlı" sayıp sistematik olarak en uzun eğitimi seçer.

    Aday E'ler 1..(en kısa eğrinin uzunluğu): her E'de tüm seed'lerin gerçek ölçümü vardır.
    """
    if not curves:
        raise ValueError("Epoch seçimi için eğri yok.")
    for seed, curve in curves.items():
        if not curve:
            raise ValueError(f"seed {seed}: hiç val değeri yok.")
    min_e = min(len(c) for c in curves.values())
    cands = {
        f"E{e}": Candidate(scores={s: curves[s][e - 1] for s in curves}, cost=float(e))
        for e in range(1, min_e + 1)
    }
    return select_one_se(cands, higher_is_better)
