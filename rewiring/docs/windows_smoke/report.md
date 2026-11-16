# Pilot raporu — rel-f1 / driver-top3

_Otomatik üretildi: 2026-11-16T12:11:12+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `e9d60cdb7898`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-16T12:11:12+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [1, 2] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 3, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 512, 'lr': 0.005, 'epochs': 1}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

## b1_bs_lr

Adaylar: `{'batch_size': [512], 'lr': [0.005, 0.001]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs512_lr0.005` ★ | ✅ | 2/2 | 0.7890 | 0.0270 | 0.0000 | 0.0000 | evet | 5.9 | 1.11 |  |
| `bs512_lr0.001` | ✅ | 2/2 | 0.7534 | 0.0303 | 0.0356 | 0.0023 | hayır | 6.5 | 1.11 |  |

**Karar:** `bs512_lr0.005` · en iyi ortalama `bs512_lr0.005` · eşitler ['bs512_lr0.005'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

**Epoch seçimi:** E = **1** (en iyi ortalama E = 3; durma nedenleri: ['max_epochs', 'max_epochs'])

![b1_bs_lr scores](figures/b1_bs_lr_scores.png)
![b1_bs_lr val_curves](figures/b1_bs_lr_val_curves.png)
![b1_bs_lr train_loss](figures/b1_bs_lr_train_loss.png)
![b1_bs_lr epochs](figures/b1_bs_lr_epochs.png)
![b1_bs_lr resources](figures/b1_bs_lr_resources.png)

## b5_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 2/2 | 0.7441 | 0.0906 | 0.0890 | 0.0271 | hayır | 4.6 | 1.09 |  |
| `templast` ★ | ✅ | 2/2 | 0.8330 | 0.0523 | 0.0000 | 0.0000 | evet | 4.3 | 0.95 |  |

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
