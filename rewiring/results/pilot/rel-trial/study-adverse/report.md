# Pilot raporu — rel-trial / study-adverse

_Otomatik üretildi: 2026-12-14T22:04:10+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `c28f03db2cb8`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-12-14T22:04:10+03:00
- **Metrik:** nmae (düşük iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'last'}` |  |
| b2_bs_lr | decided | `{'batch_size': 512, 'lr': 0.005, 'epochs': 49}` |  |
| b3_fanout | decided | `{'num_neighbors': 64}` |  |
| b4_channels | decided | `{'channels': 128}` |  |
| b5_aggr | decided | `{'aggr': 'mean'}` |  |

## b1_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.1365 | 0.0003 | 0.0008 | 0.0004 | hayır | 1478.8 | 0.82 |  |
| `templast` ★ | ✅ | 5/5 | 0.1357 | 0.0010 | 0.0000 | 0.0000 | evet | 1960.7 | 0.80 |  |

**Karar:** `templast` · en iyi ortalama `templast` · eşitler ['templast'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b1_temporal scores](figures/b1_temporal_scores.png)
![b1_temporal val_curves](figures/b1_temporal_val_curves.png)
![b1_temporal train_loss](figures/b1_temporal_train_loss.png)
![b1_temporal resources](figures/b1_temporal_resources.png)

## b2_bs_lr

Adaylar: `{'batch_size': [128, 256, 512, 1024], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.1424 | 0.0005 | 0.0077 | 0.0003 | hayır | 5769.4 | 0.43 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.1387 | 0.0006 | 0.0039 | 0.0006 | hayır | 2330.9 | 0.43 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.1371 | 0.0006 | 0.0023 | 0.0006 | hayır | 3866.0 | 0.43 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.1353 | 0.0009 | 0.0006 | 0.0005 | hayır | 4466.1 | 0.43 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.1434 | 0.0003 | 0.0086 | 0.0005 | hayır | 5150.3 | 0.56 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.1381 | 0.0004 | 0.0034 | 0.0004 | hayır | 2450.4 | 0.56 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.1378 | 0.0004 | 0.0031 | 0.0003 | hayır | 1696.0 | 0.56 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.1347 | 0.0009 | 0.0000 | 0.0000 | evet | 4233.0 | 0.56 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.1479 | 0.0007 | 0.0132 | 0.0004 | hayır | 2858.9 | 0.80 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.1396 | 0.0009 | 0.0048 | 0.0003 | hayır | 2411.2 | 0.80 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.1386 | 0.0004 | 0.0038 | 0.0003 | hayır | 1670.8 | 0.80 |  |
| `bs512_lr0.005` ★ | ✅ | 5/5 | 0.1353 | 0.0010 | 0.0006 | 0.0006 | evet | 2044.4 | 0.80 |  |
| `bs1024_lr0.0001` | ✅ | 5/5 | 0.1529 | 0.0003 | 0.0182 | 0.0005 | hayır | 1706.5 | 1.28 |  |
| `bs1024_lr0.0005` | ✅ | 5/5 | 0.1406 | 0.0009 | 0.0059 | 0.0007 | hayır | 1569.5 | 1.28 |  |
| `bs1024_lr0.001` | ✅ | 5/5 | 0.1389 | 0.0007 | 0.0041 | 0.0005 | hayır | 1431.3 | 1.28 |  |
| `bs1024_lr0.005` | ✅ | 5/5 | 0.1362 | 0.0007 | 0.0015 | 0.0004 | hayır | 1099.0 | 1.28 |  |

**Karar:** `bs512_lr0.005` · en iyi ortalama `bs256_lr0.005` · eşitler ['bs256_lr0.005', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **49** (en iyi ortalama E = 83; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b2_bs_lr scores](figures/b2_bs_lr_scores.png)
![b2_bs_lr val_curves](figures/b2_bs_lr_val_curves.png)
![b2_bs_lr train_loss](figures/b2_bs_lr_train_loss.png)
![b2_bs_lr epochs](figures/b2_bs_lr_epochs.png)
![b2_bs_lr resources](figures/b2_bs_lr_resources.png)

### Hatalar / yeniden denemeler

| Koşu | Durum | Önceki deneme | Tür / aşama | Mesaj | Son olay | Log klasörü |
|---|---|---|---|---|---|---|
| `bs128_lr0.0001/103` | done | 1 | — / — |  | end @ 2026-12-10T18:15:41+03:00 | `blocks\b2_bs_lr\runs\bs128_lr0.0001\seed103` |
| `bs128_lr0.005/104` | done | 1 | — / — |  | end @ 2026-12-12T04:03:05+03:00 | `blocks\b2_bs_lr\runs\bs128_lr0.005\seed104` |
| `bs256_lr0.0001/102` | done | 1 | — / — |  | end @ 2026-12-10T01:15:59+03:00 | `blocks\b2_bs_lr\runs\bs256_lr0.0001\seed102` |
| `bs256_lr0.0001/104` | done | 1 | — / — |  | end @ 2026-12-12T21:04:59+03:00 | `blocks\b2_bs_lr\runs\bs256_lr0.0001\seed104` |

Her klasörde: `stderr.log` (traceback), `fault.log` (yerel çökme/askı yığın izi), `events.jsonl` (son olaylar + bellek), `status.json`; önceki denemeler `attempts/` altında.

## b3_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` | ✅ | 5/5 | 0.1362 | 0.0007 | 0.0002 | 0.0004 | evet | 1205.4 | 0.63 |  |
| `fan64` ★ | ✅ | 5/5 | 0.1360 | 0.0006 | 0.0000 | 0.0000 | evet | 1024.9 | 0.71 |  |
| `fan128` | ✅ | 5/5 | 0.1370 | 0.0008 | 0.0010 | 0.0004 | hayır | 972.0 | 0.80 |  |
| `fan256` | ✅ | 5/5 | 0.1369 | 0.0010 | 0.0009 | 0.0003 | hayır | 1051.8 | 0.89 |  |

**Karar:** `fan64` · en iyi ortalama `fan64` · eşitler ['fan32', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_fanout scores](figures/b3_fanout_scores.png)
![b3_fanout val_curves](figures/b3_fanout_val_curves.png)
![b3_fanout train_loss](figures/b3_fanout_train_loss.png)
![b3_fanout resources](figures/b3_fanout_resources.png)

## b4_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.1365 | 0.0005 | 0.0007 | 0.0006 | hayır | 1163.4 | 0.64 |  |
| `ch128` ★ | ✅ | 5/5 | 0.1358 | 0.0010 | 0.0000 | 0.0000 | evet | 1231.2 | 0.71 |  |
| `ch256` | ✅ | 5/5 | 0.1371 | 0.0012 | 0.0013 | 0.0007 | hayır | 1074.7 | 0.89 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_channels scores](figures/b4_channels_scores.png)
![b4_channels val_curves](figures/b4_channels_val_curves.png)
![b4_channels train_loss](figures/b4_channels_train_loss.png)
![b4_channels resources](figures/b4_channels_resources.png)

## b5_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` | ✅ | 5/5 | 0.1366 | 0.0013 | 0.0010 | 0.0006 | hayır | 1308.4 | 0.71 |  |
| `aggrmean` ★ | ✅ | 5/5 | 0.1356 | 0.0003 | 0.0000 | 0.0000 | evet | 1228.7 | 0.71 |  |

**Karar:** `aggrmean` · en iyi ortalama `aggrmean` · eşitler ['aggrmean'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b5_aggr scores](figures/b5_aggr_scores.png)
![b5_aggr val_curves](figures/b5_aggr_val_curves.png)
![b5_aggr train_loss](figures/b5_aggr_train_loss.png)
![b5_aggr resources](figures/b5_aggr_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
