# Pilot raporu — rel-f1 / driver-position

_Otomatik üretildi: 2026-11-19T03:02:45+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-19T03:02:45+03:00
- **Metrik:** nmae (düşük iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.0005, 'epochs': 19}` |  |
| b2_fanout | decided | `{'num_neighbors': 32}` |  |
| b3_channels | decided | `{'channels': 256}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [128, 256, 512], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.4466 | 0.0062 | 0.0173 | 0.0058 | hayır | 555.9 | 0.95 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.4341 | 0.0060 | 0.0048 | 0.0045 | hayır | 259.0 | 0.95 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.4293 | 0.0077 | 0.0000 | 0.0000 | evet | 246.2 | 0.95 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.4333 | 0.0040 | 0.0040 | 0.0032 | hayır | 246.0 | 0.95 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.4511 | 0.0066 | 0.0218 | 0.0030 | hayır | 619.7 | 1.56 |  |
| `bs256_lr0.0005` ★ | ✅ | 5/5 | 0.4322 | 0.0037 | 0.0030 | 0.0049 | evet | 234.5 | 1.56 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.4390 | 0.0030 | 0.0098 | 0.0042 | hayır | 264.0 | 1.56 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.4362 | 0.0042 | 0.0069 | 0.0044 | hayır | 218.9 | 1.56 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.4726 | 0.0055 | 0.0433 | 0.0048 | hayır | 706.8 | 2.79 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.4364 | 0.0042 | 0.0071 | 0.0043 | hayır | 255.2 | 2.79 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.4363 | 0.0045 | 0.0071 | 0.0046 | hayır | 201.2 | 2.79 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.4371 | 0.0055 | 0.0078 | 0.0039 | hayır | 176.5 | 2.79 |  |

**Karar:** `bs256_lr0.0005` · en iyi ortalama `bs128_lr0.001` · eşitler ['bs128_lr0.001', 'bs256_lr0.0005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **19** (en iyi ortalama E = 21; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` ★ | ✅ | 5/5 | 0.4396 | 0.0058 | 0.0006 | 0.0027 | evet | 121.9 | 0.94 |  |
| `fan64` | ✅ | 5/5 | 0.4404 | 0.0036 | 0.0015 | 0.0027 | evet | 129.9 | 1.31 |  |
| `fan128` | ✅ | 5/5 | 0.4411 | 0.0031 | 0.0022 | 0.0029 | evet | 156.9 | 1.56 |  |
| `fan256` | ✅ | 5/5 | 0.4390 | 0.0040 | 0.0000 | 0.0000 | evet | 149.8 | 1.58 |  |

**Karar:** `fan32` · en iyi ortalama `fan256` · eşitler ['fan128', 'fan256', 'fan32', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.4704 | 0.0092 | 0.0329 | 0.0051 | hayır | 127.5 | 0.83 |  |
| `ch128` | ✅ | 5/5 | 0.4411 | 0.0082 | 0.0037 | 0.0034 | hayır | 116.5 | 0.94 |  |
| `ch256` ★ | ✅ | 5/5 | 0.4375 | 0.0045 | 0.0000 | 0.0000 | evet | 117.2 | 1.21 |  |

**Karar:** `ch256` · en iyi ortalama `ch256` · eşitler ['ch256'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` ★ | ✅ | 5/5 | 0.4361 | 0.0013 | 0.0000 | 0.0000 | evet | 123.2 | 1.21 |  |
| `aggrmean` | ✅ | 5/5 | 0.4407 | 0.0027 | 0.0046 | 0.0010 | hayır | 113.4 | 1.21 |  |

**Karar:** `aggrsum` · en iyi ortalama `aggrsum` · eşitler ['aggrsum'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.4391 | 0.0025 | 0.0364 | 0.0021 | hayır | 100.1 | 1.21 |  |
| `templast` ★ | ✅ | 5/5 | 0.4026 | 0.0033 | 0.0000 | 0.0000 | evet | 125.7 | 1.10 |  |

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
