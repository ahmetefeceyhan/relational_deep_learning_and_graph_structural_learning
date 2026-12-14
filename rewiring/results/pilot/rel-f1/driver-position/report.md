# Pilot raporu — rel-f1 / driver-position

_Otomatik üretildi: 2026-12-12T19:30:51+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-12-12T19:30:51+03:00
- **Metrik:** nmae (düşük iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.0005, 'epochs': 18}` |  |
| b2_fanout | decided | `{'num_neighbors': 64}` |  |
| b3_channels | decided | `{'channels': 128}` |  |
| b4_aggr | decided | `{'aggr': 'mean'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'uniform'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [128, 256, 512], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.4579 | 0.0108 | 0.0273 | 0.0074 | hayır | 475.1 | 0.96 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.4327 | 0.0024 | 0.0021 | 0.0041 | evet | 197.8 | 0.96 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.4341 | 0.0074 | 0.0036 | 0.0065 | evet | 213.5 | 0.96 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.4335 | 0.0071 | 0.0029 | 0.0047 | evet | 175.4 | 0.96 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.4628 | 0.0086 | 0.0323 | 0.0072 | hayır | 591.1 | 1.55 |  |
| `bs256_lr0.0005` ★ | ✅ | 5/5 | 0.4353 | 0.0056 | 0.0048 | 0.0051 | evet | 172.0 | 1.55 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.4389 | 0.0065 | 0.0083 | 0.0051 | hayır | 158.0 | 1.55 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.4306 | 0.0079 | 0.0000 | 0.0000 | evet | 234.5 | 1.55 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.4848 | 0.0063 | 0.0543 | 0.0058 | hayır | 653.1 | 2.79 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.4397 | 0.0047 | 0.0091 | 0.0031 | hayır | 239.5 | 2.79 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.4432 | 0.0035 | 0.0127 | 0.0040 | hayır | 145.9 | 2.79 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.4445 | 0.0030 | 0.0139 | 0.0022 | hayır | 131.2 | 2.79 |  |

**Karar:** `bs256_lr0.0005` · en iyi ortalama `bs256_lr0.005` · eşitler ['bs128_lr0.0005', 'bs128_lr0.001', 'bs128_lr0.005', 'bs256_lr0.0005', 'bs256_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **18** (en iyi ortalama E = 24; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` | ✅ | 5/5 | 0.4406 | 0.0029 | 0.0025 | 0.0019 | hayır | 105.2 | 0.94 |  |
| `fan64` ★ | ✅ | 5/5 | 0.4388 | 0.0041 | 0.0008 | 0.0013 | evet | 126.4 | 1.31 |  |
| `fan128` | ✅ | 5/5 | 0.4397 | 0.0054 | 0.0016 | 0.0029 | evet | 147.3 | 1.55 |  |
| `fan256` | ✅ | 5/5 | 0.4381 | 0.0019 | 0.0000 | 0.0000 | evet | 139.3 | 1.58 |  |

**Karar:** `fan64` · en iyi ortalama `fan256` · eşitler ['fan128', 'fan256', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

### Hatalar / yeniden denemeler

| Koşu | Durum | Önceki deneme | Tür / aşama | Mesaj | Son olay | Log klasörü |
|---|---|---|---|---|---|---|
| `fan128/102` | done | 1 | — / — |  | end @ 2026-12-06T01:27:45+03:00 | `blocks\b2_fanout\runs\fan128\seed102` |

Her klasörde: `stderr.log` (traceback), `fault.log` (yerel çökme/askı yığın izi), `events.jsonl` (son olaylar + bellek), `status.json`; önceki denemeler `attempts/` altında.

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.4791 | 0.0071 | 0.0378 | 0.0039 | hayır | 134.8 | 1.10 |  |
| `ch128` ★ | ✅ | 5/5 | 0.4413 | 0.0039 | 0.0000 | 0.0000 | evet | 122.6 | 1.31 |  |
| `ch256` | ✅ | 5/5 | 0.4422 | 0.0019 | 0.0009 | 0.0018 | evet | 133.5 | 1.66 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128', 'ch256'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` | ✅ | 5/5 | 0.4427 | 0.0025 | 0.0014 | 0.0006 | hayır | 125.6 | 1.31 |  |
| `aggrmean` ★ | ✅ | 5/5 | 0.4412 | 0.0020 | 0.0000 | 0.0000 | evet | 130.8 | 1.31 |  |

**Karar:** `aggrmean` · en iyi ortalama `aggrmean` · eşitler ['aggrmean'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` ★ | ✅ | 5/5 | 0.4442 | 0.0034 | 0.0016 | 0.0037 | evet | 128.0 | 1.31 |  |
| `templast` | ✅ | 5/5 | 0.4426 | 0.0077 | 0.0000 | 0.0000 | evet | 129.0 | 1.22 |  |

**Karar:** `tempuniform` · en iyi ortalama `templast` · eşitler ['templast', 'tempuniform'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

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
