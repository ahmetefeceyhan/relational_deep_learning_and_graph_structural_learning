# Windows zincir raporu (yapı deneyi + Aşama B)

Runbook: `docs/windows_final_agent_runbook.md`. Bu belge yalnızca koşu kaydıdır; skor yorumu yoktur, inceleme MacBook'ta.

## Makine ve commit

- Makine: AMD Ryzen 5 2600X (6 çekirdek), 15,9 GB RAM, AMD Radeon RX 9060 XT (8,5 GB, `torch.cuda` backend), Windows 11 Pro.
- Zincir komutu: `windows_run_all.bat --push` (kullanıcının kendi PowerShell penceresinde).
- Koşu commit'i: `af41705` (ölçüm + 1–8. adımlar bu commit'le başladı; zincir sonuç commit'leri bunun üstünde).

## Ön kontrol ve ilk deneme

| Zaman | Commit | Sonuç |
|---|---|---|
| 2026-12-23 22:01 | `2fd2f3f` | `ön kontrol tamam` (GPU tavanı çalışıyor, testler 104 passed) — ajan terminalinde `--check` |
| 2026-12-23 22:16 | `2fd2f3f` | `ön kontrol tamam`; `START olcum-rel-f1` |
| 2026-12-23 22:17–22:22 | `2fd2f3f` | **Düştü:** ölçüm koşuları eğitim başlamadan `ValueError: Expected a torch.device with a specified index or an integer, but got:cuda` (`run_structure.py:187`, `set_per_process_memory_fraction`). Sonuç dosyası yazılmadı. Kullanıcı Ctrl+C ile durdurdu. |
| 2026-12-23 22:22 | `af41705` | Düzeltme (kullanıcı onayıyla): `run_structure.py:187` ve `stage_b.py:224`'te `device` → `torch.cuda.current_device()`. `ön kontrol tamam` (104 passed); zincir yeniden başladı. |

Not: `results/chain/olcum-rel-f1.log` ilk denemenin üç `BAŞARISIZ` satırını da içerir (log ekleme kipinde yazılıyor); geçerli ölçüm satırları aşağıdadır.

## `[ölçüm]` satırları (commit `af41705`)

```
[ölçüm] driver-top3 v0: 0.27 sn/adım, koşu ~0.00 sa, GPU tepe [0.420348416, 0.85983232]
[ölçüm] driver-top3 full: 0.81 sn/adım, koşu ~0.01 sa, GPU tepe [0.8697728, 1.900019712]
[ölçüm] driver-dnf v0: 0.36 sn/adım, koşu ~0.06 sa, GPU tepe [0.523692032, 0.994050048]
[ölçüm] driver-dnf full: 0.98 sn/adım, koşu ~0.17 sa, GPU tepe [1.159310848, 2.919235584]
[ölçüm] driver-position v0: 0.32 sn/adım, koşu ~0.07 sa, GPU tepe [0.49955072, 0.98566144]
[ölçüm] driver-position full: 0.90 sn/adım, koşu ~0.19 sa, GPU tepe [1.103629824, 3.766484992]
[ölçüm] driver-top3: 10 seed × 5 kol ≈ 0.4 saat (kurulum hariç)
[ölçüm] driver-dnf: 10 seed × 5 kol ≈ 5.2 saat (kurulum hariç)
[ölçüm] driver-position: 10 seed × 5 kol ≈ 5.9 saat (kurulum hariç)
[ölçüm] study-outcome v0: 0.45 sn/adım, koşu ~0.02 sa, GPU tepe [0.506115072, 0.58720256]
[ölçüm] study-outcome full: 0.88 sn/adım, koşu ~0.03 sa, GPU tepe [0.63708672, 1.008730112]
[ölçüm] study-outcome: 10 seed × 5 kol ≈ 1.1 saat (kurulum hariç)
[ölçüm] study-adverse v0: 0.40 sn/adım, koşu ~0.82 sa, GPU tepe [0.413105664, 0.467664896]
[ölçüm] study-adverse full: 0.80 sn/adım, koşu ~1.69 sa, GPU tepe [0.704780288, 1.224736768]
[ölçüm] study-adverse: 5 seed × 5 kol ≈ 29.1 saat (kurulum hariç)
```

## Adımlar (`results/chain/chain.log`)

| # | Adım | Başlangıç | Bitiş | rc | Süre | commit / push |
|---|---|---|---|---|---|---|
| 1 | olcum-rel-f1 | 12-23 22:23:19 | 12-23 22:26:46 | 0 | 0,06 sa | — |
| 2 | olcum-outcome | 12-23 22:26:46 | 12-23 22:31:35 | 0 | 0,08 sa | — |
| 3 | olcum-adverse | 12-23 22:31:35 | 12-23 22:36:22 | 0 | 0,08 sa | — |
| 4 | yapi-rel-f1 | 12-23 22:36:22 | 12-24 12:17:53 | 0 | 13,69 sa | tamam / tamam (`e57a165`) |
| 5 | yapi-outcome | 12-24 12:17:58 | 12-24 15:19:17 | 0 | 3,02 sa | tamam / tamam (`b94396a`) |
| 6 | asama-b-eksik | 12-24 15:19:21 | 12-24 16:30:41 | 0 | 1,19 sa | tamam / tamam (`23e8946`) |
| 7 | yapi-adverse | 12-24 16:30:45 | 12-26 01:02:21 | 0 | 32,53 sa | tamam / tamam (`a11b411`) |
| 8 | analiz | 12-26 01:02:27 | 12-26 01:02:35 | 0 | ~0 sa | tamam / tamam (`0eb2285`) |
| — | `ANA ADIMLAR BİTTİ (rapor için yeterli)` | 12-26 01:02:38 | | | | |
| 9 | asama-b-20-seed (ek) | 12-26 01:02:38 | 12-27 21:13:13 | 0 | 44,18 sa | tamam / tamam (`470b078`) |
| — | `ALL DONE — hepsi başarılı` | 12-27 21:13:19 | | | | |

Tekrar denemesi gerekmedi (hiçbir adım `rc≠0` vermedi).

### `chain_status.py` son çıktısı (2026-12-27 22:01)

```
yapı deneyi:
  rel-f1/driver-top3: 50/50, bitti, GPU tepe 2.3 GB
    v0 10/10 (0 dk) · filter 10/10 (0 dk) · atomic 10/10 (0 dk) · cl 10/10 (1 dk) · full 10/10 (1 dk)
  rel-f1/driver-dnf: 50/50, bitti, GPU tepe 4.2 GB
    v0 10/10 (4 dk) · filter 10/10 (4 dk) · atomic 10/10 (5 dk) · cl 10/10 (10 dk) · full 10/10 (11 dk)
  rel-f1/driver-position: 50/50, bitti, GPU tepe 3.7 GB
    v0 10/10 (4 dk) · filter 10/10 (5 dk) · atomic 10/10 (6 dk) · cl 10/10 (12 dk) · full 10/10 (13 dk)
  rel-trial/study-outcome: 50/50, bitti, GPU tepe 1.2 GB
    v0 10/10 (1 dk) · filter 10/10 (1 dk) · atomic 10/10 (1 dk) · cl 10/10 (2 dk) · full 10/10 (2 dk)
  rel-trial/study-adverse: 25/25, bitti, GPU tepe 2.2 GB
    v0 5/5 (48 dk) · filter 5/5 (59 dk) · atomic 5/5 (54 dk) · cl 5/5 (105 dk) · full 5/5 (114 dk)

Aşama B: seed 1–5 120/120, toplam (20 seed) 480/480

uyarı yok
```

## Hatalar, geçersiz sonuçlar, yeniden başlatmalar

- 2026-12-23 22:17: yukarıdaki `ValueError` (ilk deneme, sonuç yazılmadı) → düzeltme `af41705`, 22:22'de yeniden başlatma.
- Sonrasında: `chain_status.py` uyarısı yok; adım log'larında (`yapi-*`, `asama-b-*` dahil `asama-b-20-seed`, `analiz`) `BAŞARISIZ`, `[akıl sağlığı]`, `OutOfMemoryError`, `çıkış 124` ya da `Traceback` yok. Zincir kesilmedi.
- İzleme boşlukları: Claude kullanım sınırı nedeniyle 12-25 01:43–03:43 ve 11:43–17:43 arası saatlik kontroller yapılamadı; sonraki kontrollerde sorun görülmedi.
- Aşama B JSON'larında `"dirty": true` olan 31 dosya var; hepsi Hafta 3 Colab A100 driver-position sonuçları (commit `cf8ed0a`), bu zincirde yazılmadı. Windows zincirinin yazdığı Aşama B dosyalarında `dirty: true` yok.
- Bellek tepeleri tavanın (6,8 GB) altında; en yüksek 4,2 GB (driver-dnf).

## Analiz raporları

- Yapı deneyi: `results/structure/report.md` (commit `0eb2285`)
- Aşama B ara analiz (seed 1–5): `results/stage_b/rel-f1/report.md` (commit `23e8946`)
- Aşama B son raporlama (seed 1–20): `results/stage_b/rel-f1/report_final.md`, `summary_final.json` (commit `470b078`)

## Uzun bütçe koşusu (study-outcome, 240 epoch; keşif, protokol §9)

Runbook: `docs/windows_long_budget_runbook.md`. Zincir: `windows_run_all.bat --config configs/chain/long_budget.yaml --push`, koşu commit'i `49079cb`.
Ön kontrol 12-27 23:33 (GPU tavanı çalışıyor, testler 88 passed).

| Adım | Başlangıç | Bitiş | rc | Süre | commit / push |
|---|---|---|---|---|---|
| olcum-outcome-uzun | 12-27 23:34:15 | 12-27 23:39:01 | 0 | 0,08 sa | — |
| yapi-outcome-uzun | 12-27 23:39:01 | 12-29 08:53:26 | 0 | 33,24 sa | tamam / tamam (`947b302`) |
| analiz-uzun | 12-29 08:53:31 | 12-29 08:53:33 | 0 | ~0 sa | tamam / tamam (`95b86f0`) |
| `ALL DONE — hepsi başarılı` | 12-29 08:53:36 | | | | |

```
[ölçüm] study-outcome v0: 0.44 sn/adım, koşu ~0.37 sa, GPU tepe [0.506115072, 0.58720256]
[ölçüm] study-outcome full: 1.04 sn/adım, koşu ~0.90 sa, GPU tepe [0.63708672, 1.008730112]
[ölçüm] study-outcome: 10 seed × 5 kol ≈ 29.0 saat (kurulum hariç)
```

Son `chain_status.py --configs configs/structure/rel-trial_outcome_long.yaml`: `rel-trial/study-outcome: 50/50, bitti, GPU tepe 1.3 GB`
(v0 25 dk · filter 30 dk · atomic 29 dk · cl 51 dk · full 54 dk), `uyarı yok`. Adım log'unda `BAŞARISIZ`, `OutOfMemoryError`,
`çıkış 124`, `Traceback` yok. Rapor: `results/structure_long/report.md`.