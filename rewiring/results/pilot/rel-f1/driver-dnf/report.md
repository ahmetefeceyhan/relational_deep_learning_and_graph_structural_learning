# Pilot raporu — rel-f1 / driver-dnf

_Otomatik üretildi: 2026-12-05T03:46:18+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2ab241fe07b5`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-12-05T03:46:18+03:00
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
| `bs128_lr0.0001` | ✅ | 5/5 | 0.7605 | 0.0057 | 0.0200 | 0.0108 | hayır | 850.8 | 1.01 |  |
| `bs128_lr0.0005` | ✅ | 5/5 | 0.7567 | 0.0096 | 0.0239 | 0.0101 | hayır | 666.4 | 1.01 |  |
| `bs128_lr0.001` | ✅ | 5/5 | 0.7725 | 0.0121 | 0.0081 | 0.0165 | evet | 425.5 | 1.01 |  |
| `bs128_lr0.005` | ✅ | 5/5 | 0.7743 | 0.0112 | 0.0062 | 0.0093 | evet | 311.7 | 1.01 |  |
| `bs256_lr0.0001` | ✅ | 5/5 | 0.7587 | 0.0090 | 0.0219 | 0.0121 | hayır | 916.8 | 1.73 |  |
| `bs256_lr0.0005` | ✅ | 5/5 | 0.7623 | 0.0036 | 0.0182 | 0.0141 | hayır | 381.5 | 1.73 |  |
| `bs256_lr0.001` | ✅ | 5/5 | 0.7650 | 0.0095 | 0.0156 | 0.0103 | hayır | 253.3 | 1.73 |  |
| `bs256_lr0.005` ★ | ✅ | 5/5 | 0.7743 | 0.0114 | 0.0063 | 0.0091 | evet | 212.1 | 1.73 |  |
| `bs512_lr0.0001` | ✅ | 5/5 | 0.7581 | 0.0092 | 0.0224 | 0.0119 | hayır | 484.6 | 2.95 |  |
| `bs512_lr0.0005` | ✅ | 5/5 | 0.7687 | 0.0078 | 0.0119 | 0.0123 | evet | 261.3 | 2.95 |  |
| `bs512_lr0.001` | ✅ | 5/5 | 0.7679 | 0.0140 | 0.0126 | 0.0116 | hayır | 256.4 | 2.95 |  |
| `bs512_lr0.005` | ✅ | 5/5 | 0.7805 | 0.0295 | 0.0000 | 0.0000 | evet | 298.7 | 2.95 |  |

**Karar:** `bs256_lr0.005` · en iyi ortalama `bs512_lr0.005` · eşitler ['bs128_lr0.001', 'bs128_lr0.005', 'bs256_lr0.005', 'bs512_lr0.0005', 'bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **13** (en iyi ortalama E = 13; durma nedenleri: ['max_epochs', 'max_epochs', 'max_epochs', 'max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b2_fanout

Adaylar: `{'num_neighbors': [32, 64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `fan32` | ✅ | 5/5 | 0.7555 | 0.0189 | 0.0213 | 0.0078 | hayır | 120.4 | 0.98 |  |
| `fan64` ★ | ✅ | 5/5 | 0.7768 | 0.0131 | 0.0000 | 0.0000 | evet | 147.2 | 1.36 |  |
| `fan128` | ✅ | 5/5 | 0.7655 | 0.0178 | 0.0113 | 0.0065 | hayır | 149.4 | 1.66 |  |
| `fan256` | ✅ | 5/5 | 0.7697 | 0.0141 | 0.0071 | 0.0078 | evet | 161.8 | 1.72 |  |

**Karar:** `fan64` · en iyi ortalama `fan64` · eşitler ['fan256', 'fan64'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b2_fanout scores](figures/b2_fanout_scores.png)
![b2_fanout val_curves](figures/b2_fanout_val_curves.png)
![b2_fanout train_loss](figures/b2_fanout_train_loss.png)
![b2_fanout resources](figures/b2_fanout_resources.png)

## b3_channels

Adaylar: `{'channels': [64, 128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `ch64` | ✅ | 5/5 | 0.7608 | 0.0066 | 0.0178 | 0.0081 | hayır | 147.4 | 1.17 |  |
| `ch128` ★ | ✅ | 5/5 | 0.7786 | 0.0145 | 0.0000 | 0.0000 | evet | 140.6 | 1.36 |  |
| `ch256` | ✅ | 5/5 | 0.7474 | 0.0160 | 0.0312 | 0.0099 | hayır | 181.6 | 1.76 |  |

**Karar:** `ch128` · en iyi ortalama `ch128` · eşitler ['ch128'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b3_channels scores](figures/b3_channels_scores.png)
![b3_channels val_curves](figures/b3_channels_val_curves.png)
![b3_channels train_loss](figures/b3_channels_train_loss.png)
![b3_channels resources](figures/b3_channels_resources.png)

## b4_aggr

Adaylar: `{'aggr': ['sum', 'mean']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `aggrsum` ★ | ✅ | 5/5 | 0.7701 | 0.0114 | 0.0000 | 0.0000 | evet | 147.9 | 1.36 |  |
| `aggrmean` | ✅ | 5/5 | 0.7338 | 0.0178 | 0.0363 | 0.0097 | hayır | 143.1 | 1.36 |  |

**Karar:** `aggrsum` · en iyi ortalama `aggrsum` · eşitler ['aggrsum'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b4_aggr scores](figures/b4_aggr_scores.png)
![b4_aggr val_curves](figures/b4_aggr_val_curves.png)
![b4_aggr train_loss](figures/b4_aggr_train_loss.png)
![b4_aggr resources](figures/b4_aggr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.7680 | 0.0235 | 0.0383 | 0.0129 | hayır | 149.2 | 1.36 |  |
| `templast` ★ | ✅ | 5/5 | 0.8063 | 0.0063 | 0.0000 | 0.0000 | evet | 147.0 | 1.29 |  |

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
