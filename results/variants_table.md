# Varyant Matrisi — Task 3.2

| # | Varyant | k | Filtre | m | Eklenen kenar | Test AUROC (ort±std) | Eğitim/seed |
|---|---|---|---|---|---|---|---|
| | V0_baseline | — | — | — | 0 | 0.7853 ± 0.0233 | 26.4 sn |
| | V1_cheng_luo | 2 | none | — | 30,584 | 0.8034 ± 0.0203 | 592.7 sn |
| | V2_naive_k3 | 3 | none | — | 3,867,463 | 0.7773 ± 0.0310 | 829.2 sn |
| | V3_er_filtered | 3 | er_topm | 250 | 250 | 0.7899 ± 0.0278 | 27.7 sn |
| | V4_semantic_filtered | 3 | semantic_topm | 250 | 250 | 0.7745 ± 0.0378 | 29.4 sn |
| | V5_hybrid | 3 | hybrid_topm | 250 | 250 | 0.7763 ± 0.0282 | 29.2 sn |

**V5 vs V1 farkı:** -0.0271 (havuzlanmış std: 0.0347)
→ Fark, havuzlanmış std'nin altında — **anlamlı değil, dikkatli yorumlanmalı** 🚩
