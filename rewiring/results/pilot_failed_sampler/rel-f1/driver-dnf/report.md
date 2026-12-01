# Pilot raporu — rel-f1 / driver-dnf

_Otomatik üretildi: 2026-11-18T05:28:30+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-18T05:28:30+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.005, 'epochs': 13}` |  |
| b2_fanout | decided | `{'num_neighbors': 64}` |  |
| b3_channels | decided | `{'channels': 128}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [128, 256, 512], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.7440 | 0.0049 | 0.0324 | 0.0027 | hayır | 594.0 | 1.01 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.7551 | 0.0083 | 0.0213 | 0.0035 | hayır | 294.7 | 1.01 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.7636 | 0.0166 | 0.0128 | 0.0055 | hayır | 507.6 | 1.01 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.7764 | 0.0058 | 0.0000 | 0.0000 | evet | 380.7 | 1.01 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.7467 | 0.0125 | 0.0297 | 0.0077 | hayır | 781.8 | 1.73 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.7561 | 0.0135 | 0.0203 | 0.0051 | hayır | 234.1 | 1.73 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.7584 | 0.0129 | 0.0180 | 0.0043 | hayır | 254.5 | 1.73 |  |
| `bs256_lr0.005` ★ | ✅ | 5/5 | 0.7727 | 0.0089 | 0.0038 | 0.0041 | evet | 286.7 | 1.73 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.7378 | 0.0051 | 0.0386 | 0.0047 | hayır | 624.4 | 2.95 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.7516 | 0.0082 | 0.0248 | 0.0047 | hayır | 328.9 | 2.95 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.7562 | 0.0073 | 0.0202 | 0.0046 | hayır | 240.3 | 2.95 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.7692 | 0.0147 | 0.0072 | 0.0075 | evet | 404.9 | 2.95 |  |

**Karar:** `bs256_lr0.005` · en iyi ortalama `bs128_lr0.005` · eşitler ['bs128_lr0.005', 'bs256_lr0.005', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **13** (en iyi ortalama E = 19; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

### Hatalar / yeniden denemeler

| Koşu | Durum | Önceki deneme | Tür / aşama | Mesaj | Son olay | Log klasörü |
|---|---|---|---|---|---|---|
| `bs256_lr0.0001/103` | done | 1 | — / — |  | end @ 2026-11-17T12:19:17+03:00 | `blocks\b1_bs_lr\runs\bs256_lr0.0001\seed103` |

Her klasörde: `stderr.log` (traceback), `fault.log` (yerel çökme/askı yığın izi), `events.jsonl` (son olaylar + bellek), `status.json`; önceki denemeler `attempts/` altında.

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` | ✅ | 5/5 | 0.7533 | 0.0109 | 0.0184 | 0.0087 | hayır | 126.3 | 0.98 |  |
| `fan64` ★ | ✅ | 5/5 | 0.7717 | 0.0159 | 0.0000 | 0.0000 | evet | 147.4 | 1.36 |  |
| `fan128` | ✅ | 5/5 | 0.7622 | 0.0109 | 0.0095 | 0.0094 | hayır | 186.2 | 1.66 |  |
| `fan256` | ✅ | 5/5 | 0.7600 | 0.0175 | 0.0117 | 0.0064 | hayır | 190.9 | 1.72 |  |

**Karar:** `fan64` · en iyi ortalama `fan64` · eşitler ['fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.7556 | 0.0261 | 0.0169 | 0.0177 | evet | 157.7 | 1.17 |  |
| `ch128` ★ | ✅ | 5/5 | 0.7725 | 0.0150 | 0.0000 | 0.0000 | evet | 150.0 | 1.36 |  |
| `ch256` | ✅ | 5/5 | 0.7478 | 0.0083 | 0.0247 | 0.0041 | hayır | 196.9 | 1.76 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128', 'ch64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` ★ | ✅ | 5/5 | 0.7697 | 0.0116 | 0.0000 | 0.0000 | evet | 144.5 | 1.36 |  |
| `aggrmean` | ✅ | 5/5 | 0.7280 | 0.0108 | 0.0417 | 0.0038 | hayır | 137.1 | 1.36 |  |

**Karar:** `aggrsum` · en iyi ortalama `aggrsum` · eşitler ['aggrsum'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.7710 | 0.0158 | 0.0229 | 0.0028 | hayır | 146.9 | 1.36 |  |
| `templast` ★ | ✅ | 5/5 | 0.7938 | 0.0100 | 0.0000 | 0.0000 | evet | 136.1 | 1.29 |  |

**Karar:** `templast` · en iyi ortalama `templast` · eşitler ['templast'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b5_temporal scores](figures/b5_temporal_scores.png)
![b5_temporal val_curves](figures/b5_temporal_val_curves.png)
![b5_temporal train_loss](figures/b5_temporal_train_loss.png)
![b5_temporal resources](figures/b5_temporal_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
