# Pilot raporu — rel-trial / study-outcome

_Otomatik üretildi: 2026-12-07T22:13:09+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `c28f03db2cb8`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-12-07T22:13:09+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'uniform'}` |  |
| b2_bs_lr | decided | `{'batch_size': 1024, 'lr': 0.001, 'epochs': 8}` |  |
| b3_fanout | decided | `{'num_neighbors': 32}` |  |
| b4_channels | decided | `{'channels': 64}` |  |
| b5_aggr | decided | `{'aggr': 'mean'}` |  |

## b1_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` ★ | ✅ | 5/5 | 0.6620 | 0.0045 | 0.0000 | 0.0000 | evet | 95.5 | 1.00 |  |
| `templast` | ✅ | 5/5 | 0.6598 | 0.0045 | 0.0022 | 0.0006 | hayır | 73.7 | 1.00 |  |

**Karar:** `tempuniform` · en iyi ortalama `tempuniform` · eşitler ['tempuniform'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b1_temporal scores](figures/b1_temporal_scores.png)
![b1_temporal val_curves](figures/b1_temporal_val_curves.png)
![b1_temporal train_loss](figures/b1_temporal_train_loss.png)
![b1_temporal resources](figures/b1_temporal_resources.png)

## b2_bs_lr

Adaylar: `{'batch_size': [128, 256, 512, 1024], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.6602 | 0.0083 | 0.0089 | 0.0046 | hayır | 264.3 | 0.49 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.6672 | 0.0027 | 0.0019 | 0.0027 | evet | 210.5 | 0.49 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.6604 | 0.0027 | 0.0087 | 0.0030 | hayır | 200.6 | 0.49 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.6603 | 0.0057 | 0.0088 | 0.0043 | hayır | 149.8 | 0.49 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.6593 | 0.0057 | 0.0099 | 0.0036 | hayır | 189.1 | 0.68 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.6671 | 0.0032 | 0.0020 | 0.0032 | evet | 105.9 | 0.68 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.6648 | 0.0034 | 0.0044 | 0.0031 | hayır | 135.4 | 0.68 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.6569 | 0.0031 | 0.0122 | 0.0027 | hayır | 173.8 | 0.68 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.6548 | 0.0035 | 0.0144 | 0.0015 | hayır | 154.3 | 1.00 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.6673 | 0.0042 | 0.0019 | 0.0015 | hayır | 60.9 | 1.00 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.6648 | 0.0054 | 0.0044 | 0.0026 | hayır | 65.9 | 1.00 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.6622 | 0.0034 | 0.0070 | 0.0020 | hayır | 116.1 | 1.00 |  |
| `bs1024_lr0.0001` | ✅ | 5/5 | 0.6557 | 0.0046 | 0.0134 | 0.0013 | hayır | 103.8 | 1.63 |  |
| `bs1024_lr0.0005` | ✅ | 5/5 | 0.6571 | 0.0057 | 0.0121 | 0.0025 | hayır | 57.6 | 1.63 |  |
| `bs1024_lr0.001` ★ | ✅ | 5/5 | 0.6692 | 0.0043 | 0.0000 | 0.0000 | evet | 60.8 | 1.63 |  |
| `bs1024_lr0.005` | ✅ | 5/5 | 0.6550 | 0.0058 | 0.0141 | 0.0026 | hayır | 79.9 | 1.63 |  |

**Karar:** `bs1024_lr0.001` · en iyi ortalama `bs1024_lr0.001` · eşitler ['bs1024_lr0.001', 'bs128_lr0.0005', 'bs256_lr0.0005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **8** (en iyi ortalama E = 10; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b2_bs_lr scores](figures/b2_bs_lr_scores.png)
![b2_bs_lr val_curves](figures/b2_bs_lr_val_curves.png)
![b2_bs_lr train_loss](figures/b2_bs_lr_train_loss.png)
![b2_bs_lr epochs](figures/b2_bs_lr_epochs.png)
![b2_bs_lr resources](figures/b2_bs_lr_resources.png)

## b3_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` ★ | ✅ | 5/5 | 0.6504 | 0.0204 | 0.0058 | 0.0080 | evet | 38.8 | 1.09 |  |
| `fan64` | ✅ | 5/5 | 0.6453 | 0.0141 | 0.0109 | 0.0077 | hayır | 39.4 | 1.35 |  |
| `fan128` | ✅ | 5/5 | 0.6562 | 0.0078 | 0.0000 | 0.0000 | evet | 43.7 | 1.60 |  |
| `fan256` | ✅ | 5/5 | 0.6530 | 0.0121 | 0.0031 | 0.0043 | evet | 44.2 | 1.85 |  |

**Karar:** `fan32` · en iyi ortalama `fan128` · eşitler ['fan128', 'fan256', 'fan32'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_fanout scores](figures/b3_fanout_scores.png)
![b3_fanout val_curves](figures/b3_fanout_val_curves.png)
![b3_fanout train_loss](figures/b3_fanout_train_loss.png)
![b3_fanout resources](figures/b3_fanout_resources.png)

## b4_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` ★ | ✅ | 5/5 | 0.6495 | 0.0061 | 0.0012 | 0.0102 | evet | 35.3 | 0.98 |  |
| `ch128` | ✅ | 5/5 | 0.6507 | 0.0206 | 0.0000 | 0.0000 | evet | 39.1 | 1.09 |  |
| `ch256` | ✅ | 5/5 | 0.6127 | 0.0254 | 0.0380 | 0.0099 | hayır | 39.1 | 1.38 |  |

**Karar:** `ch64` · en iyi ortalama `ch128` · eşitler ['ch128', 'ch64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_channels scores](figures/b4_channels_scores.png)
![b4_channels val_curves](figures/b4_channels_val_curves.png)
![b4_channels train_loss](figures/b4_channels_train_loss.png)
![b4_channels resources](figures/b4_channels_resources.png)

## b5_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` | ✅ | 5/5 | 0.6494 | 0.0095 | 0.0234 | 0.0031 | hayır | 35.5 | 0.98 |  |
| `aggrmean` ★ | ✅ | 5/5 | 0.6728 | 0.0039 | 0.0000 | 0.0000 | evet | 39.6 | 0.98 |  |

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
