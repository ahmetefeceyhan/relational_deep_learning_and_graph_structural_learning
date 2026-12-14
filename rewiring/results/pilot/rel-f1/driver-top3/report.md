# Pilot raporu — rel-f1 / driver-top3

_Otomatik üretildi: 2026-12-12T19:30:07+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-12-12T19:30:06+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 128, 'lr': 0.001, 'epochs': 3}` |  |
| b2_fanout | decided | `{'num_neighbors': 64}` |  |
| b3_channels | decided | `{'channels': 128}` |  |
| b4_aggr | decided | `{'aggr': 'mean'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [128, 256, 512], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.7642 | 0.0026 | 0.0318 | 0.0073 | hayır | 51.1 | 1.28 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.7791 | 0.0086 | 0.0169 | 0.0049 | hayır | 26.7 | 1.28 |  |
| `bs128_lr0.001` ★ | ✅ | 5/5 | 0.7939 | 0.0057 | 0.0021 | 0.0049 | evet | 54.4 | 1.28 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.7878 | 0.0124 | 0.0082 | 0.0035 | hayır | 27.0 | 1.28 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.7646 | 0.0127 | 0.0314 | 0.0044 | hayır | 61.3 | 2.12 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.7755 | 0.0078 | 0.0205 | 0.0036 | hayır | 33.8 | 2.12 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.7817 | 0.0089 | 0.0143 | 0.0072 | hayır | 63.0 | 2.12 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.7878 | 0.0143 | 0.0081 | 0.0048 | hayır | 72.3 | 2.12 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.7541 | 0.0092 | 0.0419 | 0.0033 | hayır | 47.3 | 3.86 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.7788 | 0.0113 | 0.0172 | 0.0041 | hayır | 64.8 | 3.86 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.7840 | 0.0048 | 0.0120 | 0.0073 | hayır | 28.6 | 3.86 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.7960 | 0.0147 | 0.0000 | 0.0000 | evet | 64.5 | 3.86 |  |

**Karar:** `bs128_lr0.001` · en iyi ortalama `bs512_lr0.005` · eşitler ['bs128_lr0.001', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **3** (en iyi ortalama E = 4; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` | ✅ | 5/5 | 0.7738 | 0.0068 | 0.0087 | 0.0067 | hayır | 9.6 | 0.72 |  |
| `fan64` ★ | ✅ | 5/5 | 0.7825 | 0.0123 | 0.0000 | 0.0000 | evet | 10.3 | 0.97 |  |
| `fan128` | ✅ | 5/5 | 0.7777 | 0.0142 | 0.0048 | 0.0055 | evet | 10.6 | 1.17 |  |
| `fan256` | ✅ | 5/5 | 0.7735 | 0.0082 | 0.0091 | 0.0050 | hayır | 10.8 | 1.27 |  |

**Karar:** `fan64` · en iyi ortalama `fan64` · eşitler ['fan128', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.7731 | 0.0062 | 0.0086 | 0.0075 | hayır | 10.3 | 0.84 |  |
| `ch128` ★ | ✅ | 5/5 | 0.7817 | 0.0114 | 0.0000 | 0.0000 | evet | 10.3 | 0.97 |  |
| `ch256` | ✅ | 5/5 | 0.7415 | 0.0313 | 0.0401 | 0.0149 | hayır | 11.3 | 1.24 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` | ✅ | 5/5 | 0.7816 | 0.0119 | 0.0000 | 0.0000 | evet | 10.3 | 0.97 |  |
| `aggrmean` ★ | ✅ | 5/5 | 0.7798 | 0.0131 | 0.0018 | 0.0029 | evet | 9.9 | 0.96 |  |

**Karar:** `aggrmean` · en iyi ortalama `aggrsum` · eşitler ['aggrmean', 'aggrsum'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.7788 | 0.0136 | 0.0183 | 0.0083 | hayır | 10.0 | 0.96 |  |
| `templast` ★ | ✅ | 5/5 | 0.7972 | 0.0066 | 0.0000 | 0.0000 | evet | 9.4 | 0.94 |  |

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
