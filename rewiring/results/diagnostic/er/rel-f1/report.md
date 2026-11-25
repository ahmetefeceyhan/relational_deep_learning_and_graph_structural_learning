# ER tanı deneyi — rel-f1

Graf: 74063 düğüm. Protokol: `docs/er_diagnostic_protocol.md`.

## k = 2

Toplam aday 30584, örneklenen 20000 (LCC dışı 0).

**M1** — Spearman ρ(ölçüt, 1/d_u + 1/d_v): R = 0.997, ΔR_tot(n_c) = 0.940; ρ(R, ΔR_tot) = 0.962. R ≈ derece: **evet**.

**M2** — alaka (dilim başına; Q1 = en düşük ER):

| Görev | Ölçüt | Q1 | Q2 | Q3 | Q4 | Q5 | Δ (Q5−Q1) | %95 GA | Karar |
|---|---|---|---|---|---|---|---|---|---|
| driver-top3 | R | 0.205 | 0.285 | 0.152 | 0.446 | 0.286 | 0.081 | [-0.302, 0.332] | ayırt edilemez |
| driver-top3 | dRtot_nc | 0.157 | 0.223 | 0.166 | 0.480 | 0.259 | 0.103 | [-0.188, 0.313] | ayırt edilemez |
| driver-dnf | R | 0.019 | 0.144 | 0.230 | 0.528 | 0.242 | 0.223 | [-0.028, 0.270] | ayırt edilemez |
| driver-dnf | dRtot_nc | 0.056 | 0.161 | 0.359 | 0.545 | 0.246 | 0.190 | [-0.049, 0.272] | ayırt edilemez |
| driver-position | R | 0.128 | 0.162 | 0.243 | 0.426 | 0.329 | 0.201 | [-0.032, 0.347] | ayırt edilemez |
| driver-position | dRtot_nc | 0.278 | 0.046 | 0.461 | 0.510 | 0.345 | 0.067 | [-0.134, 0.293] | ayırt edilemez |

Kapsama (alakası ölçülebilen çift oranı, Q1..Q5): driver-top3/R: 0.86 1.00 0.99 0.99 0.98; driver-dnf/R: 0.89 0.98 0.98 0.96 0.87; driver-position/R: 0.89 0.98 0.98 0.96 0.87

**M3** — yerel top (sınır 740 düğüm):

| d | sınır içinde | top medyan | top p90 | göreli aralık medyan | sınırlar tutuyor |
|---|---|---|---|---|---|
| 1 | 0.97 | 248 | 518 | 30.305 | True |
| 2 | 0.85 | 364 | 652 | 4.515 | True |
| 3 | 0.00 | 335 | 335 | 0.013 | True |

S3 tek başına yeterli (d=karar derinliği): **False** (uygun çift oranı 0.01).

## k = 3

Toplam aday 3867463, örneklenen 20000 (LCC dışı 0).

**M1** — Spearman ρ(ölçüt, 1/d_u + 1/d_v): R = 0.966, ΔR_tot(n_c) = 0.930; ρ(R, ΔR_tot) = 0.969. R ≈ derece: **evet**.

**M2** — alaka (dilim başına; Q1 = en düşük ER):

| Görev | Ölçüt | Q1 | Q2 | Q3 | Q4 | Q5 | Δ (Q5−Q1) | %95 GA | Karar |
|---|---|---|---|---|---|---|---|---|---|
| driver-top3 | R | 0.102 | 0.095 | 0.100 | 0.045 | 0.104 | 0.002 | [-0.367, 0.080] | ayırt edilemez |
| driver-top3 | dRtot_nc | 0.120 | 0.177 | 0.120 | 0.123 | 0.048 | -0.072 | [-0.377, 0.026] | ayırt edilemez |
| driver-dnf | R | 0.275 | 0.223 | 0.054 | 0.154 | 0.124 | -0.150 | [-0.345, -0.004] | yüksek ER daha alakasız |
| driver-dnf | dRtot_nc | 0.263 | 0.224 | 0.053 | 0.115 | 0.103 | -0.160 | [-0.338, -0.007] | yüksek ER daha alakasız |
| driver-position | R | 0.286 | 0.086 | 0.087 | 0.123 | 0.167 | -0.119 | [-0.339, 0.024] | ayırt edilemez |
| driver-position | dRtot_nc | 0.320 | 0.120 | 0.071 | 0.104 | 0.147 | -0.173 | [-0.374, 0.003] | ayırt edilemez |

Kapsama (alakası ölçülebilen çift oranı, Q1..Q5): driver-top3/R: 0.99 1.00 1.00 1.00 0.98; driver-dnf/R: 1.00 1.00 1.00 1.00 0.99; driver-position/R: 1.00 1.00 1.00 1.00 0.99

**M3** — yerel top (sınır 740 düğüm):

| d | sınır içinde | top medyan | top p90 | göreli aralık medyan | sınırlar tutuyor |
|---|---|---|---|---|---|
| 1 | 0.99 | 123 | 408 | 2.882 | True |
| 2 | 0.36 | 377 | 651 | 0.133 | True |
| 3 | 0.01 | 636 | 703 | 0.011 | True |

S3 tek başına yeterli (d=karar derinliği): **False** (uygun çift oranı 0.13).

