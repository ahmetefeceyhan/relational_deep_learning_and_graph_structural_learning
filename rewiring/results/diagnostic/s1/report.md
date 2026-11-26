# S1 edge scorer — Aşama A (rel-f1)

Ön-kayıt: `docs/s1_scorer_protocol.md`. G = metrik(base+yöntem) − metrik(base+random), kalan kısmın eval bölümünde; %95 CI entity cluster bootstrap.

## Bölmeler

| görev | train | dilim | boşluk | kalan | dilim sonu q₃₀ | eval başlangıcı E | probe fit/eval |
|---|---|---|---|---|---|---|---|
| driver-top3 | 1353 | 402 | 24 | 927 | 1995-08-22 | 2003-06-11 | 637/290 |
| driver-dnf | 11411 | 3420 | 22 | 7969 | 1971-03-31 | 1995-09-21 | 6242/1727 |
| driver-position | 7453 | 2227 | 31 | 5195 | 1967-07-20 | 1995-09-21 | 4191/1004 |

## Scorer eğitimi

- `driver-top3/own`: en iyi epoch 78 / koşulan 99, holdout loss 0.1078, fit {'driver-top3': 322}, holdout {'driver-top3': 80}
- `driver-top3/own_25`: en iyi epoch 199 / koşulan 200, holdout loss 0.0616, fit {'driver-top3': 80}, holdout {'driver-top3': 20}
- `driver-top3/own_50`: en iyi epoch 49 / koşulan 70, holdout loss 0.1778, fit {'driver-top3': 161}, holdout {'driver-top3': 40}
- `driver-dnf/own`: en iyi epoch 17 / koşulan 38, holdout loss 0.3430, fit {'driver-dnf': 2736}, holdout {'driver-dnf': 684}
- `driver-dnf/own_25`: en iyi epoch 17 / koşulan 38, holdout loss 0.3152, fit {'driver-dnf': 684}, holdout {'driver-dnf': 171}
- `driver-dnf/own_50`: en iyi epoch 12 / koşulan 33, holdout loss 0.3315, fit {'driver-dnf': 1368}, holdout {'driver-dnf': 342}
- `driver-position/own`: en iyi epoch 5 / koşulan 26, holdout loss 0.5697, fit {'driver-position': 1782}, holdout {'driver-position': 445}
- `driver-position/own_25`: en iyi epoch 3 / koşulan 24, holdout loss 0.5484, fit {'driver-position': 446}, holdout {'driver-position': 111}
- `driver-position/own_50`: en iyi epoch 2 / koşulan 23, holdout loss 0.5147, fit {'driver-position': 891}, holdout {'driver-position': 223}
- `joint`: en iyi epoch 12 / koşulan 33, holdout loss 0.4231, fit {'driver-top3': 322, 'driver-dnf': 2736, 'driver-position': 1782}, holdout {'driver-top3': 80, 'driver-dnf': 684, 'driver-position': 445}

## driver-top3 (AUROC; medyan aday 438, adaysız örnek oranı 0.04)

base 0.803 (fit 0.998); random 0.791 (fit 0.999); komşu kazancı (random − base) -0.012 [-0.045, +0.032]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.811 | 0.999 | +0.020 [-0.037, +0.066] |
| ppr_high | 0.806 | 0.998 | +0.015 [-0.033, +0.060] |
| all | 0.789 | 0.999 | -0.003 [-0.077, +0.054] |
| own | 0.805 | 0.999 | +0.014 [-0.029, +0.057] |
| joint | 0.842 | 0.999 | +0.051 [+0.003, +0.117] |
| own_25 | 0.824 | 0.999 | +0.033 [-0.008, +0.085] |
| own_50 | 0.800 | 0.999 | +0.009 [-0.061, +0.060] |
| from_driver-dnf | 0.804 | 0.999 | +0.013 [-0.044, +0.057] |
| from_driver-position | 0.825 | 0.999 | +0.034 [-0.003, +0.074] |

- `own` − walks_high -0.006 [-0.056, +0.057]; − ppr_high -0.001 [-0.062, +0.067] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high +0.031 [-0.016, +0.118]; − ppr_high +0.036 [-0.030, +0.134] → Seviye 1: **evet**, basit kurallara göre: **denk**

## driver-dnf (AUROC; medyan aday 291, adaysız örnek oranı 0.04)

base 0.750 (fit 0.955); random 0.777 (fit 0.989); komşu kazancı (random − base) +0.027 [-0.014, +0.068]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.767 | 0.967 | -0.010 [-0.039, +0.017] |
| ppr_high | 0.748 | 0.970 | -0.029 [-0.054, -0.000] |
| all | 0.771 | 0.971 | -0.006 [-0.041, +0.022] |
| own | 0.724 | 0.974 | -0.053 [-0.090, -0.016] |
| joint | 0.757 | 0.974 | -0.020 [-0.052, +0.013] |
| own_25 | 0.772 | 0.972 | -0.005 [-0.030, +0.020] |
| own_50 | 0.773 | 0.974 | -0.005 [-0.035, +0.021] |
| from_driver-top3 | 0.759 | 0.971 | -0.018 [-0.042, +0.009] |
| from_driver-position | 0.746 | 0.974 | -0.031 [-0.060, +0.005] |

- `own` − walks_high -0.043 [-0.095, +0.003]; − ppr_high -0.023 [-0.056, +0.012] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high -0.011 [-0.041, +0.021]; − ppr_high +0.009 [-0.030, +0.055] → Seviye 1: **hayır**, basit kurallara göre: **denk**

## driver-position (ρ; medyan aday 278, adaysız örnek oranı 0.06)

base 0.443 (fit 0.694); random 0.471 (fit 0.759); komşu kazancı (random − base) +0.028 [+0.003, +0.056]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.493 | 0.732 | +0.022 [-0.018, +0.067] |
| ppr_high | 0.399 | 0.733 | -0.072 [-0.124, -0.013] |
| all | 0.347 | 0.742 | -0.124 [-0.234, -0.031] |
| own | 0.457 | 0.738 | -0.013 [-0.062, +0.040] |
| joint | 0.428 | 0.740 | -0.043 [-0.092, +0.005] |
| own_25 | 0.477 | 0.723 | +0.007 [-0.023, +0.041] |
| own_50 | 0.479 | 0.725 | +0.008 [-0.020, +0.041] |
| from_driver-top3 | 0.465 | 0.733 | -0.006 [-0.046, +0.032] |
| from_driver-dnf | 0.458 | 0.741 | -0.013 [-0.052, +0.023] |

- `own` − walks_high -0.036 [-0.094, +0.016]; − ppr_high +0.059 [-0.022, +0.134] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high -0.065 [-0.119, -0.017]; − ppr_high +0.029 [-0.036, +0.096] → Seviye 1: **hayır**, basit kurallara göre: **kötü**

## Birleşik sonuç (ön-kayıt §7)

- `own`: **2: scorer başarısız (bu kurulumla)**
- `joint`: **2: scorer başarısız (bu kurulumla)**

## Görevler arası (betimsel)

| hedef görev | from_driver-top3 | from_driver-dnf | from_driver-position |
|---|---|---|---|
| driver-top3 | (own) | +0.013 [-0.044, +0.057] | +0.034 [-0.003, +0.074] |
| driver-dnf | -0.018 [-0.042, +0.009] | (own) | -0.031 [-0.060, +0.005] |
| driver-position | -0.006 [-0.046, +0.032] | -0.013 [-0.052, +0.023] | (own) |
