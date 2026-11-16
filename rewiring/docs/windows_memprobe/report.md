# Pilot raporu — rel-f1 / driver-top3

_Otomatik üretildi: 2026-11-16T12:36:20+03:00 · protokol: `docs/pilot_protocol.md` · config sha256: `22bb9b8c51ce`_

- **Durum:** ertelendi (çıkış kodu 3) · son güncelleme 2026-11-16T12:36:20+03:00
- **Metrik:** roc_auc (yüksek iyi) · **seed'ler:** [1] · yalnızca val (test hiç yüklenmedi)
- **Sabit (tasarım):** {'num_layers': 2, 'gnn': 'sage', 'norm': 'batch_norm'} · **eğitim sınırları:** {'max_epochs': 1, 'max_total_steps': 2, 'max_steps_per_epoch': 2}

## Blok özeti

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| m1_worst_case | deferred | `—` | 0/8 koşu bitti |

## m1_worst_case

Adaylar: `{'batch_size': [512, 1024], 'lr': [0.005], 'num_neighbors': [128, 256], 'channels': [128, 256]}`

**ERTELENDİ — lokalde koşulamayan aday(lar):**

- `bs1024_lr0.005_fan128_ch256`: tepe cihaz belleği 8.64 GB > %85 × 8.5 GB
- `bs1024_lr0.005_fan256_ch256`: tepe cihaz belleği 9.07 GB > %85 × 8.5 GB

| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| `bs512_lr0.005_fan128_ch128` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs512_lr0.005_fan128_ch256` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs512_lr0.005_fan256_ch128` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs512_lr0.005_fan256_ch256` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs1024_lr0.005_fan128_ch128` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs1024_lr0.005_fan128_ch256` | ⛔ | 0/1 | — | — | — | — | — | — | — |  |
| `bs1024_lr0.005_fan256_ch128` | ✅ | 0/1 | — | — | — | — | — | — | — |  |
| `bs1024_lr0.005_fan256_ch256` | ⛔ | 0/1 | — | — | — | — | — | — | — |  |

![m1_worst_case scores](figures/m1_worst_case_scores.png)
![m1_worst_case resources](figures/m1_worst_case_resources.png)

## Dosyalar

- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)
- `timeline.jsonl` — sürücü olayları (makine-okur)
- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı
- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)
- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri
