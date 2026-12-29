# Yapı deneyi — sonuç

Ön-kayıt: `docs/structure_protocol.md`. Farklar pozitif = daha iyi (MAE işareti çevrildi), seed eşleştirmeli; ✓ = Bonferroni sonrası p < 0.01 (t-test).

**Keşif koşusu** (protokol §9): ana sonuç görüldükten sonra tasarlandı, birleşik karara girmez.

Commit: 49079cb · cihaz: AMD Radeon RX 9060 XT


## rel-trial/study-outcome (roc_auc, n=10, 2880 adım)

| kol | test ort. ± std | eğitim (sn) | açık şablon | açık rota |
|---|---|---|---|---|
| v0 | 0.6974 ± 0.0092 | 1484 | 0.0 / 0 | 0.0 / 0 |
| filter | 0.6682 ± 0.0092 | 1829 | 0.0 / 0 | 0.0 / 0 |
| atomic | 0.6919 ± 0.0105 | 1719 | 0.0 / 0 | 10.0 / 10 |
| cl | 0.6686 ± 0.0075 | 3033 | 74.0 / 192 | 0.0 / 0 |
| full | 0.6658 ± 0.0064 | 3264 | 38.4 / 192 | 4.5 / 10 |

| kol | en iyi epoch (medyan, aralık) | kapı eşiği (medyan) | açık kanal oranı |
|---|---|---|---|
| v0 | 10 (8–14) | 0.50 | 1.00 |
| filter | 34 (15–68) | 0.50 | 0.91 |
| atomic | 10 (9–14) | 0.50 | 1.00 |
| cl | 47 (15–61) | 0.84 | 0.80 |
| full | 42 (27–54) | 0.86 | 0.75 |

- **Birincil, full − v0:** -0.0316 [-0.0398, -0.0234] p=0.0000, 0/10 seed + **✓** → **zararlı**
- cl − v0: -0.0288 [-0.0376, -0.0199] p=0.0000, 0/10 seed + **✓**
- atomic − v0: -0.0055 [-0.0165, +0.0056] p=0.2909, 5/10 seed +
- filter − v0: -0.0292 [-0.0365, -0.0219] p=0.0000, 0/10 seed + **✓**
- full − cl: -0.0028 [-0.0105, +0.0048] p=0.4273, 6/10 seed +
- full − atomic: -0.0261 [-0.0337, -0.0186] p=0.0000, 0/10 seed + **✓**
