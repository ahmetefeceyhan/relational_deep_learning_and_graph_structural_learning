"""Yapı deneyinin istatistikleri ve ön-kayıtlı karar kuralları. Ön-kayıt: docs/structure_protocol.md §5–6.

Bütün farklar "pozitif = daha iyi" yönündedir (MAE'nin işareti çevrilir) ve seed'e göre eşleştirilmiştir.
Karar yalnızca eşleştirilmiş t-testine ve birincil karşılaştırmaya (full − v0) dayanır; Wilcoxon betimseldir.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from rewiring.eval.stage_b_stats import paired

PRIMARY = ("full", "v0")
SECONDARY = [("cl", "v0"), ("atomic", "v0"), ("filter", "v0"), ("full", "cl"), ("full", "atomic")]


def _pair(a, b, alpha, k, ci) -> dict:
    out = paired(a, b, alpha, k, ci, False)
    d = np.asarray(out["d"])
    out["p_w"] = float(stats.wilcoxon(d, method="exact").pvalue) if len(d) > 1 and np.any(d != 0) else 1.0
    out["n_positive"] = int((d > 0).sum())
    return out


def compare(scores: dict, *, alpha: float, k_primary: int, k_secondary: int, ci: float) -> dict:
    """scores: {kol: seed sırasında skor}. Tek görevin birincil/ikincil farkları ve kararı."""
    p = _pair(scores[PRIMARY[0]], scores[PRIMARY[1]], alpha, k_primary, ci)
    return {"primary": p, "verdict": {1: "yararlı", -1: "zararlı", 0: "fark yok"}[p["sign"]],
            "secondary": {f"{a}-{b}": _pair(scores[a], scores[b], alpha, k_secondary, ci) for a, b in SECONDARY}}


def combined(verdicts: list[str], n_tasks: int) -> str:
    if len(verdicts) < n_tasks:
        return f"eksik: {len(verdicts)}/{n_tasks} görev bitti, birleşik karar verilmez"
    good, bad = verdicts.count("yararlı"), verdicts.count("zararlı")
    if good >= 2 and bad == 0:
        return "1: hipotez destekleniyor (bu iki veri seti, bu bütçe)"
    if good == 0:
        return "2: hipotez desteklenmiyor"
    return "3: karışık sonuç; görev bazında raporlanır"
