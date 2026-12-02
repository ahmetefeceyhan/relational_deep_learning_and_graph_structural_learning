"""Aşama B istatistikleri ve ön-kayıtlı karar kuralları. Ön-kayıt: docs/stage_b_protocol.md §5–6, Ek 1.

Bütün farklar "pozitif = daha iyi" yönündedir (MAE için işaret çevrilir) ve seed'e göre eşleştirilmiştir.
Ara aşama: eşleştirilmiş t-test. Son raporlama (`final=True`): t-test ve exact Wilcoxon birlikte; "anlamlı"
için ikisinin de p × k < alpha vermesi gerekir.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

SCORERS = ["own", "joint", "own_b", "joint_b"]


def random_arm(scorer: str) -> str:
    return "rest+random_b" if scorer.endswith("_b") else "rest+random"


def paired(a: np.ndarray, b: np.ndarray, alpha: float, k: int, ci: float, final: bool) -> dict:
    """d = a − b (seed eşleştirmeli). Döner: ortalama, t-CI, t-test p, (final'de) Wilcoxon p, anlamlılık."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        half = float(stats.t.ppf(0.5 + ci / 2, n - 1) * sd / np.sqrt(n))
        p_t = float(stats.ttest_rel(a, b).pvalue)
    else:
        half = 0.0 if n > 1 else float("nan")
        p_t = 1.0 if (n > 1 and mean == 0) else (0.0 if n > 1 else float("nan"))
    out = {"n": n, "mean": mean, "ci": [mean - half, mean + half], "p_t": p_t, "d": d.tolist()}
    sig = p_t * k < alpha
    if final:
        p_w = float(stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue) if np.any(d != 0) else 1.0
        out["p_w"] = p_w
        sig = sig and p_w * k < alpha
    out["sig"] = bool(sig)
    out["sign"] = int(np.sign(mean)) if sig else 0
    return out


def verdict(d_sel: dict, d_add: dict) -> str:
    if d_sel["sign"] == 1 and d_add["sign"] == 1:
        return "yararlı"
    if d_add["sign"] == -1:
        return "zararlı"
    return "fark yok"


def combined(verdicts: list[str]) -> str:
    n_good = sum(v == "yararlı" for v in verdicts)
    if n_good >= 2 and "zararlı" not in verdicts:
        return "1: scorer kenarları GNN'e katkı veriyor"
    if n_good == 0:
        return "2: katkı yok"
    return "3: kullanıcıyla yorumlanır"


def separation(d_full: dict) -> str:
    return {1: "ayırmaya değer", -1: "değmez", 0: "belirsiz"}[d_full["sign"]]


def analyse(scores: dict, scorers: list[str], alpha: float, k: int, ci: float, final: bool) -> dict:
    """scores: {görev: {kol: seed sırasında "pozitif = iyi" skor dizisi}}. Döner görev/scorer başına Δ'lar,
    kararlar ve scorer başına birleşik sonuç."""
    res = {"tasks": {}, "combined": {}, "descriptive": {}}
    for task, arms in scores.items():
        P = lambda x, y: paired(arms[x], arms[y], alpha, k, ci, final)
        res["descriptive"][task] = {"random_vs_rest": P("rest+random", "rest"),
                                    "random_b_vs_rest": P("rest+random_b", "rest"),
                                    "rest_vs_full": P("rest", "full")}
        res["tasks"][task] = {}
        for s in scorers:
            arm = f"rest+{s}"
            d = {"sel": P(arm, random_arm(s)), "add": P(arm, "rest"), "full": P(arm, "full")}
            d["verdict"] = verdict(d["sel"], d["add"])
            d["separation"] = separation(d["full"])
            res["tasks"][task][s] = d
    for s in scorers:
        res["combined"][s] = combined([res["tasks"][t][s]["verdict"] for t in scores])
    return res
