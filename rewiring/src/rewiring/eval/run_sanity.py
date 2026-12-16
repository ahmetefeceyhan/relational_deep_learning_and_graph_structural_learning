"""Bir koşunun sonucu yazılmadan önceki akıl sağlığı denetimi.

Neden: 2026-12-16'da Windows'ta (RX 9060 XT, ROCm) driver-position rest+joint seed 1 GPU belleğini aştı, ekran
kartı sessizce bozuk hesap döndürdü; süreç çıkış 0 verdi ve test nmae 9,35e27 olan sonuç "tamam" diye yazıldı.
Ayrıntı: docs/windows_stage_b_v0_report.md. Bu denetim böyle bir sonucun diske yazılmasını engeller.

Denetimler yalnızca doğru hesapta imkânsız olan durumlara bakar, modelin iyi ya da kötü öğrenmesine bakmaz:
- tahmin, doğrulama eğrisi ve test metrikleri sonlu olmalı;
- tahminler çıkış dönüşümünün aralığında olmalı (sınıflandırma: sigmoid → [0, 1]; regresyon: clamp aralığı);
- doğrulama skoru art arda `max_identical_val_epochs` epoch'tan fazla bit bit aynı kalmamalı (ağırlıklar her adımda
  güncellenirken bu olmaz; pilot + V0 + Aşama B'deki ~1300 koşunun hiçbirinde 3 art arda eşitlik yok).
"""

from __future__ import annotations

import math

import numpy as np


def longest_identical_run(xs) -> int:
    best = run = 1 if len(xs) else 0
    for a, b in zip(xs, xs[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def check_run(pred, val_curve, test_metrics: dict, clamp: tuple[float, float] | None,
              max_identical_val_epochs: int) -> list[str]:
    """Hata listesi döner; boşsa sonuç yazılabilir."""
    errs = []
    pred = np.asarray(pred, dtype=float)
    if not np.isfinite(pred).all():
        errs.append(f"test tahminlerinde {int((~np.isfinite(pred)).sum())} sonlu olmayan değer var")
    lo, hi = (0.0, 1.0) if clamp is None else clamp
    fin = pred[np.isfinite(pred)]
    tol = 1e-5 * max(1.0, abs(lo), abs(hi))   # tahminler float32: sınırdaki yuvarlama hata sayılmaz
    if fin.size and (fin.min() < lo - tol or fin.max() > hi + tol):
        errs.append(f"test tahminleri çıkış aralığı [{lo}, {hi}] dışında (min {fin.min():.4g}, max {fin.max():.4g})")
    bad = [i + 1 for i, v in enumerate(val_curve) if not math.isfinite(v)]
    if bad:
        errs.append(f"doğrulama eğrisi sonlu değil (epoch {bad})")
    run = longest_identical_run(list(val_curve))
    if run > max_identical_val_epochs:
        errs.append(f"doğrulama skoru {run} epoch art arda bit bit aynı (sınır {max_identical_val_epochs})")
    bad = {k: v for k, v in test_metrics.items() if not math.isfinite(v)}
    if bad:
        errs.append(f"test metrikleri sonlu değil: {bad}")
    return errs
