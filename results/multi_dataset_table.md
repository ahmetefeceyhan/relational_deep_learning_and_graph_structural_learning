# Çoklu Veri Seti Varyant Matrisi — Faz 6

| Veri seti | Görev | Satır | Varyant | Test AUROC (ort±std) | Kenar | Eğitim/seed |
|---|---|---|---|---|---|---|
| rel-f1 | driver-top3 | 74063 | V0_baseline | 0.7853 ± 0.0233 | 0 | 26.4 sn |
| rel-f1 | driver-top3 | 74063 | V1_cheng_luo | 0.8034 ± 0.0203 | 30584 | 592.7 sn |
| rel-f1 | driver-top3 | 74063 | V2_naive_k3 | 0.7773 ± 0.0310 | 3867463 | 829.2 sn |
| rel-f1 | driver-top3 | 74063 | V3_er_filtered | 0.7899 ± 0.0278 | 250 | 27.7 sn |
| rel-f1 | driver-top3 | 74063 | V4_semantic_filtered | 0.7745 ± 0.0378 | 250 | 29.4 sn |
| rel-f1 | driver-top3 | 74063 | V5_hybrid | 0.7763 ± 0.0282 | 250 | 29.2 sn |
| rel-stack | user-engagement | 4247264 | V0_baseline | 0.9061 ± 0.0006 | 0 | 4172.1 sn |
| rel-stack | user-engagement | 4247264 | V4_semantic_filtered | 🚩 ATLANDI (skor ısıtma zaman aşımı/başarısız) | | |
| rel-trial | study-outcome | 5434924 | V0_baseline | 0.6573 ± 0.0039 | 0 | 64.5 sn |
| rel-trial | study-outcome | 5434924 | V4_semantic_filtered | 🚩 ATLANDI (skor ısıtma zaman aşımı/başarısız) | | |
| rel-hm | user-churn | 16664809 | V0_baseline | 0.6838 ± 0.0027 | 0 | 2218.6 sn |
| rel-hm | user-churn | 16664809 | V4_semantic_filtered | 🚩 ATLANDI (skor ısıtma zaman aşımı/başarısız) | | |
