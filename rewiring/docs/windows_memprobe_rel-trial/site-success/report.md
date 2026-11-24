# Pilot raporu — rel-trial / site-success

_Otomatik üretildi: 2026-11-24T06:13:14+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `2abfe7fc8d01`_

- **Durum:** tamamlandı (çıkış kodu 0) · son güncelleme 2026-11-24T06:13:14+03:00
- **Metrik:** nmae (düşük iyi) · **seed'ler:** [1] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 1, 'max_total_steps': 2, 'max_steps_per_epoch': 2}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| m1_worst_case | decided | `{'batch_size': 512, 'lr': 0.005, 'num_neighbors': 128, 'channels': 128}` |  |

## m1_worst_case

Adaylar: `{'batch_size': [512, 1024], 'lr': [0.005], 'num_neighbors': [128, 256], 'channels': [128, 256]}`

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs512_lr0.005_fan128_ch128` ★ | ✅ | 1/1 | 0.9987 | 0.0000 | 0.0000 | 0.0000 | evet | 4.0 | 1.60 |  |
| `bs512_lr0.005_fan128_ch256` | ✅ | 1/1 | 1.1034 | 0.0000 | 0.1047 | 0.0000 | hayır | 4.1 | 1.66 |  |
| `bs512_lr0.005_fan256_ch128` | ✅ | 1/1 | 0.9996 | 0.0000 | 0.0010 | 0.0000 | hayır | 4.6 | 2.25 |  |
| `bs512_lr0.005_fan256_ch256` | ✅ | 1/1 | 1.1034 | 0.0000 | 0.1047 | 0.0000 | hayır | 4.7 | 2.31 |  |
| `bs1024_lr0.005_fan128_ch128` | ✅ | 1/1 | 1.0017 | 0.0000 | 0.0030 | 0.0000 | hayır | 5.0 | 2.85 |  |
| `bs1024_lr0.005_fan128_ch256` | ✅ | 1/1 | 1.1034 | 0.0000 | 0.1047 | 0.0000 | hayır | 5.0 | 2.92 |  |
| `bs1024_lr0.005_fan256_ch128` | ✅ | 1/1 | 1.0039 | 0.0000 | 0.0053 | 0.0000 | hayır | 4.9 | 3.83 |  |
| `bs1024_lr0.005_fan256_ch256` | ✅ | 1/1 | 1.1034 | 0.0000 | 0.1047 | 0.0000 | hayır | 4.9 | 3.91 |  |

**Karar:** `bs512_lr0.005_fan128_ch128` · en iyi ortalama `bs512_lr0.005_fan128_ch128` · eşitler ['bs512_lr0.005_fan128_ch128'] · kural: 1-SE seed-eşli; eşitlerden en ucuz (maliyet > tepe bellek > ortalama)

![m1_worst_case scores](figures/m1_worst_case_scores.png)
![m1_worst_case val_curves](figures/m1_worst_case_val_curves.png)
![m1_worst_case train_loss](figures/m1_worst_case_train_loss.png)
![m1_worst_case resources](figures/m1_worst_case_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
