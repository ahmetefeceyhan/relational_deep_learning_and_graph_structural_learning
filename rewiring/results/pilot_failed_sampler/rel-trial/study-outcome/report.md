# Pilot raporu — rel-trial / study-outcome

_Otomatik üretildi: 2026-11-26T15:27:52+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `c28f03db2cb8`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-26T15:27:52+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'last'}` |  |
| b2_bs_lr | decided | `{'batch_size': 512, 'lr': 0.001, 'epochs': 6}` |  |
| b3_fanout | decided | `{'num_neighbors': 32}` |  |
| b4_channels | decided | `{'channels': 128}` |  |
| b5_aggr | decided | `{'aggr': 'mean'}` |  |

## b1_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.6579 | 0.0047 | 0.0000 | 0.0000 | evet | 95.3 | 1.00 |  |
| `templast` ★ | ✅ | 5/5 | 0.6567 | 0.0069 | 0.0013 | 0.0021 | evet | 72.1 | 1.00 |  |

**Karar:** `templast` · en iyi ortalama `tempuniform` · eşitler ['templast', 'tempuniform'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b1_temporal scores](figures/b1_temporal_scores.png)
![b1_temporal val_curves](figures/b1_temporal_val_curves.png)
![b1_temporal train_loss](figures/b1_temporal_train_loss.png)
![b1_temporal resources](figures/b1_temporal_resources.png)

## b2_bs_lr

Adaylar: `{'batch_size': [128, 256, 512, 1024], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.6472 | 0.0046 | 0.0153 | 0.0029 | hayır | 211.8 | 0.49 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.6625 | 0.0051 | 0.0000 | 0.0000 | evet | 155.1 | 0.49 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.6624 | 0.0017 | 0.0001 | 0.0020 | evet | 149.1 | 0.49 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.6605 | 0.0029 | 0.0020 | 0.0020 | evet | 218.6 | 0.49 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.6477 | 0.0034 | 0.0148 | 0.0013 | hayır | 163.0 | 0.66 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.6588 | 0.0033 | 0.0037 | 0.0031 | hayır | 86.2 | 0.66 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.6597 | 0.0056 | 0.0028 | 0.0027 | hayır | 99.3 | 0.66 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.6565 | 0.0030 | 0.0060 | 0.0035 | hayır | 160.5 | 0.66 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.6449 | 0.0039 | 0.0176 | 0.0033 | hayır | 118.3 | 1.00 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.6565 | 0.0039 | 0.0060 | 0.0024 | hayır | 63.4 | 1.00 |  |
| `bs512_lr0.001` ★ | ✅ | 5/5 | 0.6597 | 0.0047 | 0.0028 | 0.0029 | evet | 65.6 | 1.00 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.6578 | 0.0070 | 0.0047 | 0.0049 | evet | 74.0 | 1.00 |  |
| `bs1024_lr0.0001` | ✅ | 5/5 | 0.6458 | 0.0036 | 0.0166 | 0.0009 | hayır | 102.5 | 1.63 |  |
| `bs1024_lr0.0005` | ✅ | 5/5 | 0.6541 | 0.0069 | 0.0084 | 0.0033 | hayır | 52.3 | 1.63 |  |
| `bs1024_lr0.001` | ✅ | 5/5 | 0.6574 | 0.0016 | 0.0051 | 0.0027 | hayır | 54.8 | 1.63 |  |
| `bs1024_lr0.005` | ✅ | 5/5 | 0.6537 | 0.0063 | 0.0088 | 0.0042 | hayır | 68.7 | 1.63 |  |

**Karar:** `bs512_lr0.001` · en iyi ortalama `bs128_lr0.0005` · eşitler ['bs128_lr0.0005', 'bs128_lr0.001', 'bs128_lr0.005', 'bs512_lr0.001', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **6** (en iyi ortalama E = 8; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b2_bs_lr scores](figures/b2_bs_lr_scores.png)
![b2_bs_lr val_curves](figures/b2_bs_lr_val_curves.png)
![b2_bs_lr train_loss](figures/b2_bs_lr_train_loss.png)
![b2_bs_lr epochs](figures/b2_bs_lr_epochs.png)
![b2_bs_lr resources](figures/b2_bs_lr_resources.png)

## b3_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` ★ | ✅ | 5/5 | 0.6598 | 0.0062 | 0.0000 | 0.0000 | evet | 49.1 | 0.70 |  |
| `fan64` | ✅ | 5/5 | 0.6517 | 0.0047 | 0.0081 | 0.0033 | hayır | 49.3 | 0.82 |  |
| `fan128` | ✅ | 5/5 | 0.6585 | 0.0062 | 0.0013 | 0.0031 | evet | 51.1 | 0.99 |  |
| `fan256` | ✅ | 5/5 | 0.6535 | 0.0090 | 0.0063 | 0.0036 | hayır | 48.8 | 1.12 |  |

**Karar:** `fan32` · en iyi ortalama `fan32` · eşitler ['fan128', 'fan32'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_fanout scores](figures/b3_fanout_scores.png)
![b3_fanout val_curves](figures/b3_fanout_val_curves.png)
![b3_fanout train_loss](figures/b3_fanout_train_loss.png)
![b3_fanout resources](figures/b3_fanout_resources.png)

## b4_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.6463 | 0.0044 | 0.0133 | 0.0020 | hayır | 49.2 | 0.63 |  |
| `ch128` ★ | ✅ | 5/5 | 0.6596 | 0.0059 | 0.0000 | 0.0000 | evet | 50.7 | 0.70 |  |
| `ch256` | ✅ | 5/5 | 0.6506 | 0.0078 | 0.0090 | 0.0045 | hayır | 51.1 | 0.86 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_channels scores](figures/b4_channels_scores.png)
![b4_channels val_curves](figures/b4_channels_val_curves.png)
![b4_channels train_loss](figures/b4_channels_train_loss.png)
![b4_channels resources](figures/b4_channels_resources.png)

## b5_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` | ✅ | 5/5 | 0.6593 | 0.0053 | 0.0117 | 0.0022 | hayır | 49.3 | 0.70 |  |
| `aggrmean` ★ | ✅ | 5/5 | 0.6709 | 0.0021 | 0.0000 | 0.0000 | evet | 51.8 | 0.70 |  |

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
