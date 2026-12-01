# S1 edge scorer — Aşama A (rel-f1)

Ön-kayıt: `docs/s1_scorer_protocol.md`. G = metrik(base+yöntem) − metrik(base+random), kalan kısmın eval bölümünde; %95 CI entity cluster bootstrap.

## Bölmeler

| görev | train | dilim | boşluk | kalan | dilim sonu q₃₀ | eval başlangıcı E | probe fit/eval |
|---|---|---|---|---|---|---|---|
| driver-top3 | 1353 | 402 | 24 | 927 | 1995-08-22 | 2003-06-11 | 637/290 |
| driver-dnf | 11411 | 3420 | 22 | 7969 | 1971-03-31 | 1995-09-21 | 6242/1727 |
| driver-position | 7453 | 2227 | 31 | 5195 | 1967-07-20 | 1995-09-21 | 4191/1004 |

## Scorer eğitimi

- `driver-top3/own`: en iyi epoch 78 / koşulan 99, holdout loss 0.0937, fit {'driver-top3': 322}, holdout {'driver-top3': 80}
- `driver-top3/own_25`: en iyi epoch 199 / koşulan 200, holdout loss 0.0437, fit {'driver-top3': 80}, holdout {'driver-top3': 20}
- `driver-top3/own_50`: en iyi epoch 65 / koşulan 86, holdout loss 0.1748, fit {'driver-top3': 161}, holdout {'driver-top3': 40}
- `driver-dnf/own`: en iyi epoch 20 / koşulan 41, holdout loss 0.3214, fit {'driver-dnf': 2736}, holdout {'driver-dnf': 684}
- `driver-dnf/own_25`: en iyi epoch 42 / koşulan 63, holdout loss 0.3053, fit {'driver-dnf': 684}, holdout {'driver-dnf': 171}
- `driver-dnf/own_50`: en iyi epoch 24 / koşulan 45, holdout loss 0.3190, fit {'driver-dnf': 1368}, holdout {'driver-dnf': 342}
- `driver-position/own`: en iyi epoch 12 / koşulan 33, holdout loss 0.5503, fit {'driver-position': 1782}, holdout {'driver-position': 445}
- `driver-position/own_25`: en iyi epoch 1 / koşulan 22, holdout loss 0.5381, fit {'driver-position': 446}, holdout {'driver-position': 111}
- `driver-position/own_50`: en iyi epoch 1 / koşulan 22, holdout loss 0.5028, fit {'driver-position': 891}, holdout {'driver-position': 223}
- `joint`: en iyi epoch 12 / koşulan 33, holdout loss 0.4088, fit {'driver-top3': 322, 'driver-dnf': 2736, 'driver-position': 1782}, holdout {'driver-top3': 80, 'driver-dnf': 684, 'driver-position': 445}

## driver-top3 (AUROC; medyan aday 524, adaysız örnek oranı 0.04)

base 0.803 (fit 0.998); random 0.802 (fit 0.999); komşu kazancı (random − base) -0.001 [-0.037, +0.045]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.801 | 0.999 | -0.001 [-0.044, +0.040] |
| ppr_high | 0.802 | 0.999 | +0.000 [-0.051, +0.048] |
| all | 0.813 | 0.999 | +0.011 [-0.044, +0.060] |
| own | 0.774 | 0.999 | -0.028 [-0.064, +0.020] |
| joint | 0.815 | 0.999 | +0.013 [-0.031, +0.056] |
| own_25 | 0.827 | 0.999 | +0.025 [-0.008, +0.061] |
| own_50 | 0.815 | 0.999 | +0.013 [-0.026, +0.056] |
| from_driver-dnf | 0.802 | 0.998 | +0.000 [-0.030, +0.034] |
| from_driver-position | 0.817 | 0.999 | +0.015 [-0.027, +0.057] |

- `own` − walks_high -0.027 [-0.076, +0.031]; − ppr_high -0.028 [-0.091, +0.043] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high +0.014 [-0.026, +0.048]; − ppr_high +0.013 [-0.024, +0.056] → Seviye 1: **hayır**, basit kurallara göre: **denk**

## driver-dnf (AUROC; medyan aday 350, adaysız örnek oranı 0.04)

base 0.750 (fit 0.955); random 0.777 (fit 0.989); komşu kazancı (random − base) +0.027 [-0.013, +0.064]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.748 | 0.970 | -0.029 [-0.063, +0.006] |
| ppr_high | 0.759 | 0.967 | -0.018 [-0.048, +0.017] |
| all | 0.751 | 0.973 | -0.026 [-0.049, -0.003] |
| own | 0.766 | 0.974 | -0.011 [-0.028, +0.002] |
| joint | 0.771 | 0.983 | -0.006 [-0.038, +0.019] |
| own_25 | 0.785 | 0.975 | +0.008 [-0.012, +0.026] |
| own_50 | 0.768 | 0.967 | -0.009 [-0.028, +0.010] |
| from_driver-top3 | 0.788 | 0.972 | +0.011 [-0.014, +0.029] |
| from_driver-position | 0.751 | 0.978 | -0.026 [-0.045, -0.007] |

- `own` − walks_high +0.018 [-0.025, +0.053]; − ppr_high +0.007 [-0.034, +0.040] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high +0.023 [-0.030, +0.066]; − ppr_high +0.012 [-0.037, +0.058] → Seviye 1: **hayır**, basit kurallara göre: **denk**

## driver-position (ρ; medyan aday 333, adaysız örnek oranı 0.06)

base 0.443 (fit 0.694); random 0.482 (fit 0.756); komşu kazancı (random − base) +0.039 [+0.011, +0.071]

| yöntem | eval | fit | G (random'a karşı) |
|---|---|---|---|
| walks_high | 0.479 | 0.731 | -0.003 [-0.030, +0.025] |
| ppr_high | 0.443 | 0.736 | -0.040 [-0.083, -0.006] |
| all | 0.331 | 0.743 | -0.151 [-0.251, -0.044] |
| own | 0.477 | 0.733 | -0.005 [-0.036, +0.024] |
| joint | 0.445 | 0.752 | -0.037 [-0.071, -0.009] |
| own_25 | 0.473 | 0.740 | -0.009 [-0.039, +0.025] |
| own_50 | 0.488 | 0.736 | +0.006 [-0.025, +0.037] |
| from_driver-top3 | 0.439 | 0.736 | -0.043 [-0.101, +0.001] |
| from_driver-dnf | 0.457 | 0.719 | -0.025 [-0.065, +0.008] |

- `own` − walks_high -0.002 [-0.039, +0.028]; − ppr_high +0.035 [-0.007, +0.087] → Seviye 1: **hayır**, basit kurallara göre: **denk**

- `joint` − walks_high -0.034 [-0.080, +0.005]; − ppr_high +0.002 [-0.048, +0.052] → Seviye 1: **hayır**, basit kurallara göre: **denk**

## Birleşik sonuç (ön-kayıt §7)

- `own`: **2: scorer başarısız (bu kurulumla)**
- `joint`: **2: scorer başarısız (bu kurulumla)**

## Görevler arası (betimsel)

| hedef görev | from_driver-top3 | from_driver-dnf | from_driver-position |
|---|---|---|---|
| driver-top3 | (own) | +0.000 [-0.030, +0.034] | +0.015 [-0.027, +0.057] |
| driver-dnf | +0.011 [-0.014, +0.029] | (own) | -0.026 [-0.045, -0.007] |
| driver-position | -0.043 [-0.101, +0.001] | -0.025 [-0.065, +0.008] | (own) |
