# ER tanı deneyi — rel-stack

Graf: 4247264 düğüm. Protokol: `docs/er_diagnostic_protocol.md`.

## k = 2

Toplam aday 21600, örneklenen 3000 (LCC dışı 27).

**M1** — Spearman ρ(ölçüt, 1/d_u + 1/d_v): R = 0.833, ΔR_tot(n_c) = 0.253; ρ(R, ΔR_tot) = 0.610. R ≈ derece: **hayır**.

**M2** — alaka (dilim başına; Q1 = en düşük ER):

| Görev | Ölçüt | Q1 | Q2 | Q3 | Q4 | Q5 | Δ (Q5−Q1) | %95 GA | Karar |
|---|---|---|---|---|---|---|---|---|---|
| user-engagement | R | 0.089 | 0.007 | 0.182 | 0.205 | 0.168 | 0.079 | [-0.106, 0.152] | ayırt edilemez |
| user-engagement | dRtot_nc | 0.122 | 0.105 | 0.292 | 0.103 | 0.266 | 0.144 | [-0.117, 0.305] | ayırt edilemez |
| user-badge | R | 0.083 | 0.098 | 0.161 | 0.302 | 0.212 | 0.130 | [-0.121, 0.221] | ayırt edilemez |
| user-badge | dRtot_nc | 0.154 | 0.129 | 0.330 | 0.130 | 0.276 | 0.121 | [-0.140, 0.283] | ayırt edilemez |

Kapsama (alakası ölçülebilen çift oranı, Q1..Q5): user-engagement/R: 0.95 0.66 0.79 0.78 0.92; user-badge/R: 0.95 0.66 0.79 0.78 0.92

**M3** — yerel top (sınır 42472 düğüm):

| d | sınır içinde | top medyan | top p90 | göreli aralık medyan | sınırlar tutuyor |
|---|---|---|---|---|---|
| 1 | 1.00 | 51 | 2639 | 0.224 | True |
| 2 | 0.96 | 191 | 4784 | 0.098 | True |
| 3 | 0.89 | 584 | 18390 | 0.037 | True |

S3 tek başına yeterli (d=karar derinliği): **False** (uygun çift oranı 0.48).

## k = 3

Toplam aday 67433, örneklenen 3000 (LCC dışı 4).

**M1** — Spearman ρ(ölçüt, 1/d_u + 1/d_v): R = 0.746, ΔR_tot(n_c) = 0.289; ρ(R, ΔR_tot) = 0.738. R ≈ derece: **hayır**.

**M2** — alaka (dilim başına; Q1 = en düşük ER):

| Görev | Ölçüt | Q1 | Q2 | Q3 | Q4 | Q5 | Δ (Q5−Q1) | %95 GA | Karar |
|---|---|---|---|---|---|---|---|---|---|
| user-engagement | R | 0.266 | 0.116 | 0.310 | 0.086 | 0.161 | -0.105 | [-0.227, 0.066] | ayırt edilemez |
| user-engagement | dRtot_nc | 0.254 | 0.292 | 0.146 | 0.045 | 0.209 | -0.045 | [-0.213, 0.047] | ayırt edilemez |
| user-badge | R | 0.322 | 0.167 | 0.311 | 0.028 | 0.147 | -0.175 | [-0.283, 0.021] | ayırt edilemez |
| user-badge | dRtot_nc | 0.311 | 0.246 | 0.120 | 0.068 | 0.228 | -0.083 | [-0.210, 0.012] | ayırt edilemez |

Kapsama (alakası ölçülebilen çift oranı, Q1..Q5): user-engagement/R: 0.77 0.56 0.62 0.91 0.85; user-badge/R: 0.77 0.56 0.61 0.91 0.85

**M3** — yerel top (sınır 42472 düğüm):

| d | sınır içinde | top medyan | top p90 | göreli aralık medyan | sınırlar tutuyor |
|---|---|---|---|---|---|
| 1 | 1.00 | 78 | 2642 | 1.133 | True |
| 2 | 0.93 | 520 | 4868 | 0.654 | True |
| 3 | 0.89 | 2052 | 18515 | 0.139 | True |

S3 tek başına yeterli (d=karar derinliği): **False** (uygun çift oranı 0.20).

