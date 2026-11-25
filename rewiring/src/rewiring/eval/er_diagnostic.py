"""ER tanı deneyi (M1–M3) için aday üretimi, alaka ölçümü ve karar kuralları.

Ön-kayıt: `docs/er_diagnostic_protocol.md`. Buradaki eşikler o dokümandaki kuralların birebir kodudur;
sayısal parametreler (eşikler dahil) config'ten gelir.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata


# ---------------------------------------------------------------------------------------------------------------
# Aday üretimi — `find_k_hop_candidates` ile aynı küme, yol listesi tutmadan (büyük graflarda bellek)
# ---------------------------------------------------------------------------------------------------------------

def khop_targets(A: sp.csr_matrix, u: int, k: int) -> np.ndarray:
    """`find_k_hop_candidates`'in u için ürettiği v kümesi (sıralı).

    k=2: u→a→v, v≠u.  k=3: u→a→c→v, c≠u, v≠u  (Cheng & Luo Eq. 7 genellemesi; düğüm tekrarına izin var).
    """
    n1 = A[u].indices
    n2 = np.unique(A[n1].indices)
    if k == 2:
        return n2[n2 != u]
    if k == 3:
        n2 = n2[n2 != u]
        n3 = np.unique(A[n2].indices) if len(n2) else np.array([], dtype=np.int64)
        return n3[n3 != u]
    raise ValueError(f"k={k} desteklenmiyor")


def sample_pairs(A: sp.csr_matrix, anchors: list[int], k: int, n_pairs: int, seed: int,
                 progress=lambda i, n: None) -> tuple[np.ndarray, np.ndarray, int]:
    """Tüm (anchor, k-hop hedef) çiftleri arasından düzgün rastgele `n_pairs` çift (iki geçiş, bellek dostu).

    Döner: (u, v, toplam_aday_sayısı). Toplam ≤ n_pairs ise hepsi döner.
    """
    sizes = np.empty(len(anchors), dtype=np.int64)
    for i, u in enumerate(anchors):
        sizes[i] = len(khop_targets(A, u, k))
        progress(i + 1, 2 * len(anchors))
    total = int(sizes.sum())
    rng = np.random.default_rng(seed)
    chosen = np.arange(total) if total <= n_pairs else np.sort(rng.choice(total, size=n_pairs, replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)])
    us, vs = [], []
    for i, u in enumerate(anchors):
        lo, hi = np.searchsorted(chosen, [starts[i], starts[i + 1]])
        if hi > lo:
            tv = khop_targets(A, u, k)
            vs.append(tv[chosen[lo:hi] - starts[i]])
            us.append(np.full(hi - lo, u, dtype=np.int64))
        progress(len(anchors) + i + 1, 2 * len(anchors))
    if not us:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), total
    return np.concatenate(us), np.concatenate(vs), total


# ---------------------------------------------------------------------------------------------------------------
# M1 — derece yozlaşması
# ---------------------------------------------------------------------------------------------------------------

def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------------------------------------------------
# M2 — alaka
# ---------------------------------------------------------------------------------------------------------------

def quantile_bins(score: np.ndarray, n_bins: int) -> np.ndarray:
    """Eşit boyutlu dilimler (0 = en düşük skor). Eşitlikler sıralamayla (kararlı) bölünür."""
    order = np.argsort(score, kind="stable")
    bins = np.empty(len(score), dtype=np.int64)
    bins[order] = (np.arange(len(score)) * n_bins) // len(score)
    return bins


def _abs_spearman_cols(X: np.ndarray, y: np.ndarray, min_n: int) -> np.ndarray:
    """X: [n, c] (NaN olabilir), y: [n]. Sütun başına |Spearman|; yetersiz veri → NaN."""
    out = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        out[j] = abs(spearman(X[:, j], y)) if np.isfinite(X[:, j]).sum() >= min_n else np.nan
    return out


def relevance(idx: np.ndarray, table_of_pair: np.ndarray, feats: dict, y_pair: np.ndarray,
              min_pairs: int) -> tuple[float, float, dict]:
    """Bir çift kümesi (`idx`) için alaka skoru.

    Tablo t için: max_c |ρ|(X_t[c], y). Tablolar, ölçülebilen (sayısal sütunu olan ve ≥ min_pairs çifti olan)
    tablolar arasında çift sayısıyla ağırlıklanır. Döner: (skor, kapsama_oranı, {tablo: (skor, n)}).
    `feats[t]`: [n_pairs_total, c_t] dizisi (tüm çiftler için, t dışındaki satırlar kullanılmaz) veya None.
    """
    per_table, num, den = {}, 0.0, 0
    for t in np.unique(table_of_pair[idx]):
        sel = idx[table_of_pair[idx] == t]
        X = feats.get(t)
        if X is None or len(sel) < min_pairs:
            per_table[t] = (float("nan"), int(len(sel)))
            continue
        r = _abs_spearman_cols(X[sel], y_pair[sel], min_pairs)
        s = float(np.nanmax(r)) if np.isfinite(r).any() else float("nan")
        per_table[t] = (s, int(len(sel)))
        if np.isfinite(s):
            num += s * len(sel)
            den += len(sel)
    score = num / den if den else float("nan")
    return score, (den / len(idx) if len(idx) else float("nan")), per_table


def bootstrap_delta(bins: np.ndarray, anchor_of_pair: np.ndarray, table_of_pair: np.ndarray, feats: dict,
                    y_pair: np.ndarray, min_pairs: int, n_boot: int, seed: int, top: int, bottom: int = 0
                    ) -> tuple[float, float, float]:
    """Δ = alaka(dilim `top`) − alaka(dilim `bottom`), anchor düzeyinde küme bootstrap'ıyla %95 GA."""
    def delta(idx_all):
        b = bins[idx_all]
        return (relevance(idx_all[b == top], table_of_pair, feats, y_pair, min_pairs)[0]
                - relevance(idx_all[b == bottom], table_of_pair, feats, y_pair, min_pairs)[0])

    all_idx = np.arange(len(bins))
    point = delta(all_idx)
    anchors = np.unique(anchor_of_pair)
    by_anchor = {a: np.where(anchor_of_pair == a)[0] for a in anchors}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.choice(anchors, size=len(anchors), replace=True)
        d = delta(np.concatenate([by_anchor[a] for a in draw]))
        if np.isfinite(d):
            boots.append(d)
    if len(boots) < 0.9 * n_boot:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def m2_verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "ölçülemedi"
    if hi < 0:
        return "yüksek ER daha alakasız"
    if lo > 0:
        return "yüksek ER daha alakalı"
    return "ayırt edilemez"


def m3_viable(ball_ok: np.ndarray, rel_gap: np.ndarray, gap_max: float, share_min: float) -> tuple[bool, float]:
    """d=2'de: çevre sınır içinde VE göreli aralık ≤ gap_max olan çiftlerin oranı ≥ share_min mi?"""
    good = ball_ok & np.isfinite(rel_gap) & (rel_gap <= gap_max)
    share = float(good.mean()) if len(good) else float("nan")
    return bool(share >= share_min), share
