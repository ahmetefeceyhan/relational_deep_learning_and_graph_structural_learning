# Pilot raporu — rel-trial / study-adverse

_Otomatik üretildi: 2026-11-29T09:53:47+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `c28f03db2cb8`_

- **Durum:** running (çıkış kodu —) · son güncelleme 2026-11-29T09:22:04+03:00
- **Metrik:** nmae (düşük iyi) · **seed'ler:** [101, 102, 103, 104, 105] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 100, 'max_total_steps': 20000, 'max_steps_per_epoch': 2000}
- **Şu an koşan:** `b2_bs_lr/bs1024_lr0.005/seed103` (deneme 1, 2026-11-29T09:22:04+03:00'den beri)

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'last'}` |  |
| b2_bs_lr | koşuyor | `—` | 48/80 koşu bitti |
| b3_fanout | başlamadı | `—` | 0/20 koşu bitti |
| b4_channels | başlamadı | `—` | 0/15 koşu bitti |
| b5_aggr | başlamadı | `—` | 0/10 koşu bitti |

## b1_temporal

Adaylar: `{'temporal_strategy': ['uniform', 'last']}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `tempuniform` | ✅ | 5/5 | 0.1384 | 0.0005 | 0.0000 | 0.0000 | evet | 1031.2 | 0.82 |  |
| `templast` ★ | ✅ | 5/5 | 0.1385 | 0.0003 | 0.0001 | 0.0002 | evet | 894.3 | 0.80 |  |

**Karar:** `templast` · en iyi ortalama `tempuniform` · eşitler ['templast', 'tempuniform'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![b1_temporal scores](figures/b1_temporal_scores.png)
![b1_temporal val_curves](figures/b1_temporal_val_curves.png)
![b1_temporal train_loss](figures/b1_temporal_train_loss.png)
![b1_temporal resources](figures/b1_temporal_resources.png)

## b2_bs_lr

Adaylar: `{'batch_size': [128, 256, 512, 1024], 'lr': [0.0001, 0.0005, 0.001, 0.005]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs128_lr0.0001` | ✅ | 3/5 | 0.1468 | 0.0010 | — | — | — | — | — |  |
| `bs128_lr0.0005` | ✅ | 3/5 | 0.1409 | 0.0003 | — | — | — | — | — |  |
| `bs128_lr0.001` | ✅ | 3/5 | 0.1400 | 0.0006 | — | — | — | — | — |  |
| `bs128_lr0.005` | ✅ | 3/5 | 0.1374 | 0.0006 | — | — | — | — | — |  |
| `bs256_lr0.0001` | ✅ | 3/5 | 0.1475 | 0.0004 | — | — | — | — | — |  |
| `bs256_lr0.0005` | ✅ | 3/5 | 0.1419 | 0.0003 | — | — | — | — | — |  |
| `bs256_lr0.001` | ✅ | 3/5 | 0.1396 | 0.0009 | — | — | — | — | — |  |
| `bs256_lr0.005` | ✅ | 3/5 | 0.1374 | 0.0008 | — | — | — | — | — |  |
| `bs512_lr0.0001` | ✅ | 3/5 | 0.1507 | 0.0005 | — | — | — | — | — |  |
| `bs512_lr0.0005` | ✅ | 3/5 | 0.1429 | 0.0007 | — | — | — | — | — |  |
| `bs512_lr0.001` | ✅ | 3/5 | 0.1418 | 0.0005 | — | — | — | — | — |  |
| `bs512_lr0.005` | ✅ | 3/5 | 0.1389 | 0.0009 | — | — | — | — | — |  |
| `bs1024_lr0.0001` | ✅ | 3/5 | 0.1539 | 0.0004 | — | — | — | — | — |  |
| `bs1024_lr0.0005` | ✅ | 3/5 | 0.1454 | 0.0003 | — | — | — | — | — |  |
| `bs1024_lr0.001` | ✅ | 3/5 | 0.1434 | 0.0004 | — | — | — | — | — |  |
| `bs1024_lr0.005` | ✅ | 3/5 | 0.1393 | 0.0001 | — | — | — | — | — |  |

![b2_bs_lr scores](figures/b2_bs_lr_scores.png)
![b2_bs_lr val_curves](figures/b2_bs_lr_val_curves.png)
![b2_bs_lr train_loss](figures/b2_bs_lr_train_loss.png)
![b2_bs_lr resources](figures/b2_bs_lr_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
