# Pilot raporu — rel-f1 / driver-top3

_Otomatik üretildi: 2026-11-16T19:53:46+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-16T19:53:46+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 128, 'lr': 0.001, 'epochs': 3}` |  |
| b2_fanout | decided | `{'num_neighbors': 32}` |  |
| b3_channels | decided | `{'channels': 64}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [128, 256, 512], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 5/5 | 0.7733 | 0.0041 | 0.0216 | 0.0045 | hayır | 68.7 | 1.28 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.7842 | 0.0041 | 0.0106 | 0.0061 | hayır | 44.8 | 1.28 |  |
| `bs128_lr0.001` ★ | ✅ | 5/5 | 0.7921 | 0.0033 | 0.0028 | 0.0062 | evet | 28.2 | 1.28 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.7821 | 0.0139 | 0.0127 | 0.0068 | hayır | 41.0 | 1.28 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.7703 | 0.0030 | 0.0246 | 0.0055 | hayır | 63.4 | 2.12 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.7759 | 0.0114 | 0.0190 | 0.0038 | hayır | 18.1 | 2.12 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.7870 | 0.0097 | 0.0078 | 0.0024 | hayır | 30.5 | 2.12 |  |
| `bs256_lr0.005` | ✅ | 5/5 | 0.7831 | 0.0136 | 0.0118 | 0.0034 | hayır | 48.4 | 2.12 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.7668 | 0.0062 | 0.0280 | 0.0044 | hayır | 141.7 | 3.86 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.7770 | 0.0107 | 0.0179 | 0.0061 | hayır | 73.0 | 3.86 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.7903 | 0.0061 | 0.0046 | 0.0044 | hayır | 76.8 | 3.86 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.7948 | 0.0117 | 0.0000 | 0.0000 | evet | 79.5 | 3.86 |  |

**Karar:** `bs128_lr0.001` · en iyi ortalama `bs512_lr0.005` · eşitler ['bs128_lr0.001', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **3** (en iyi ortalama E = 6; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` ★ | ✅ | 5/5 | 0.7826 | 0.0108 | 0.0032 | 0.0041 | evet | 9.9 | 0.72 |  |
| `fan64` | ✅ | 5/5 | 0.7858 | 0.0030 | 0.0000 | 0.0000 | evet | 10.1 | 0.97 |  |
| `fan128` | ✅ | 5/5 | 0.7799 | 0.0068 | 0.0059 | 0.0022 | hayır | 11.4 | 1.16 |  |
| `fan256` | ✅ | 5/5 | 0.7771 | 0.0050 | 0.0087 | 0.0020 | hayır | 11.0 | 1.27 |  |

**Karar:** `fan32` · en iyi ortalama `fan64` · eşitler ['fan32', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` ★ | ✅ | 5/5 | 0.7769 | 0.0142 | 0.0057 | 0.0091 | evet | 7.3 | 0.63 |  |
| `ch128` | ✅ | 5/5 | 0.7826 | 0.0107 | 0.0000 | 0.0000 | evet | 9.9 | 0.72 |  |
| `ch256` | ✅ | 5/5 | 0.7579 | 0.0240 | 0.0247 | 0.0138 | hayır | 10.1 | 0.92 |  |

**Karar:** `ch64` · en iyi ortalama `ch128` · eşitler ['ch128', 'ch64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` ★ | ✅ | 5/5 | 0.7780 | 0.0121 | 0.0000 | 0.0000 | evet | 7.3 | 0.63 |  |
| `aggrmean` | ✅ | 5/5 | 0.7734 | 0.0123 | 0.0045 | 0.0059 | evet | 10.0 | 0.63 |  |

**Karar:** `aggrsum` · en iyi ortalama `aggrsum` · eşitler ['aggrmean', 'aggrsum'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.7782 | 0.0127 | 0.0836 | 0.0022 | hayır | 7.2 | 0.63 |  |
| `templast` ★ | ✅ | 5/5 | 0.8618 | 0.0088 | 0.0000 | 0.0000 | evet | 6.8 | 0.58 |  |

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
