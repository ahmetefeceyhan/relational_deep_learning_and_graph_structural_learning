# Pilot raporu — rel-trial / study-outcome

_Otomatik üretildi: 2026-11-24T05:34:19+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2abfe7fc8d01`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-24T05:34:18+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [1] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 1, 'max_total_steps': 2, 'max_steps_per_epoch': 2}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| m1_worst_case | decided | `{'batch_size': 512, 'lr': 0.005, 'num_neighbors': 128, 'channels': 256}` |  |

## m1_worst_case

Adaylar: `{'batch_size': [512, 1024], 'lr': [0.005], 'num_neighbors': [128, 256], 'channels': [128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs512_lr0.005_fan128_ch128` | ✅ | 1/1 | 0.4897 | 0.0000 | 0.0611 | 0.0000 | hayır | 4.3 | 0.85 |  |
| `bs512_lr0.005_fan128_ch256` ★ | ✅ | 1/1 | 0.5508 | 0.0000 | 0.0000 | 0.0000 | evet | 4.4 | 1.06 |  |
| `bs512_lr0.005_fan256_ch128` | ✅ | 1/1 | 0.4750 | 0.0000 | 0.0758 | 0.0000 | hayır | 4.4 | 0.91 |  |
| `bs512_lr0.005_fan256_ch256` | ✅ | 1/1 | 0.5424 | 0.0000 | 0.0083 | 0.0000 | hayır | 4.3 | 1.18 |  |
| `bs1024_lr0.005_fan128_ch128` | ✅ | 1/1 | 0.4954 | 0.0000 | 0.0554 | 0.0000 | hayır | 5.6 | 1.44 |  |
| `bs1024_lr0.005_fan128_ch256` | ✅ | 1/1 | 0.5427 | 0.0000 | 0.0080 | 0.0000 | hayır | 5.2 | 1.94 |  |
| `bs1024_lr0.005_fan256_ch128` | ✅ | 1/1 | 0.4975 | 0.0000 | 0.0533 | 0.0000 | hayır | 5.2 | 1.61 |  |
| `bs1024_lr0.005_fan256_ch256` | ✅ | 1/1 | 0.5460 | 0.0000 | 0.0047 | 0.0000 | hayır | 5.5 | 2.13 |  |

**Karar:** `bs512_lr0.005_fan128_ch256` · en iyi ortalama `bs512_lr0.005_fan128_ch256` · eşitler ['bs512_lr0.005_fan128_ch256'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![m1_worst_case scores](figures/m1_worst_case_scores.png)
![m1_worst_case val_curves](figures/m1_worst_case_val_curves.png)
![m1_worst_case train_loss](figures/m1_worst_case_train_loss.png)
![m1_worst_case resources](figures/m1_worst_case_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
