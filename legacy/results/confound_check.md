# Confound Doğrulama — Task 3.4 + 3.5

> Karar Noktası'ndan ÖNCE koşulması zorunlu (plan.md §Faz 3.5).
> Amaç 'DUR'u iptal etmek değil, kararın **doğru sebeple** verildiğinden emin olmak.

## Koşulan konfigürasyonlar

| Konf. | Görev | k | Filtre | m | Kenar | batch_size | Test AUROC (ort±std) | Eğitim/seed |
|---|---|---|---|---|---|---|---|---|
| V0_bs16 | 3.4 | — | — | — | 0 | 16 | 0.7994 ± 0.0187 | 144.5 sn |
| V5_fair_budget | 3.5 | 3 | hybrid_topm | 30584 | 30,584 | 16 | 0.7983 ± 0.0246 | 180.1 sn |

## Task 3.4 — batch_size confound'u (C1)

- V0 @ bs=512 (Task 1.1): **0.7853**
- V0 @ bs=16 (bu koşu): **0.7994**
- V1 @ bs=16 (Task 3.2): **0.8034**
- |V0@16 − V1| = 0.0039, |V0@16 − V0@512| = 0.0142

**Hüküm: `BATCH_SIZE_ACIKLIYOR`**

V0@16, V1'e V0@512'den daha yakın — V1'in üstünlüğü shortcut mekanizmasından değil, batch_size'dan (28× daha fazla gradyan güncellemesi) geliyor.

➡️ 🚩 'V5 < V1 → DUR' hükmü GEÇERSİZ. Karar tablosu, eşik olarak V1 yerine V0@16 alınarak yeniden uygulanmalı.

## Task 3.5 — kenar bütçesi eşitlenmiş adil karşılaştırma (C1 + C2)

- V5 @ m=30,584, bs=16 (bu koşu): **0.7983 ± 0.0246**
- V1 @ 30.584 kenar, bs=16 (Task 3.2): **0.8034**
- Fark: **-0.0050** (havuzlanmış std: 0.0319)

- **H1** (V5 > V0 ve V5 > V1): ❌ SAĞLANMADI
- **H2** (V5 > V2): ✅ SAĞLANDI

🚩 Fark havuzlanmış std'nin ALTINDA — istatistiksel olarak anlamlı değil. Bu durumda karar tablosunun 'V5 ≈ V1 ≈ V0 → GENİŞLET' satırı, 'V5 < V1 → DUR' satırından daha doğru bir okumadır (bkz. plan.md R11).

---

> Bu rapor `experiments/verify_confounds.py` tarafından otomatik üretildi. Yorum tabloları plan.md'de **koşudan önce** sabitlenmişti.
