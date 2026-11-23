# Windows rel-f1 V0 ana koşusu raporu

`docs/windows_v0_runbook.md` adımlarına göre hazırlandı. Skorlar yorumlanmadan aktarılmıştır.

## Tarih, commit, makine

- **Tarih:** 2026-11-23
- **Commit:** `4dd134f` (Hafta 1: pilot v2 — temporal_strategy ilk blokta (protokol §12, rel-f1 dışı ön-kayıt)).
  `git pull --ff-only` → "Already up to date". Çalışma ağacında yalnızca izlenmeyen
  `results/pilot/summary.md` vardı (pilot sürücüsünün 2026-11-19'da ürettiği özet); kullanıcı onayıyla
  dokunulmadı, V0 commit'inden sonra ayrı commit'lenecek. `git.dirty` izlenmeyen dosyaları saymıyor (fb0ab8d).
- **Makine:** Windows 11 Pro, AMD Ryzen 5 2600X, AMD Radeon RX 9060 XT 8 GB, torch 2.9.1+rocm7.2.1 (HIP 7.2.53211)
- **Ortam:** kullanıcı uykuyu kapattığını ve Windows Update'i duraklattığını onayladı (sistem ayarı değiştirilmedi).
- **pytest:** `73 passed, 11 warnings in 99.28s` (atlanan yok).

## Görevler

| Görev | Başlangıç | Bitiş | Süre | Çıkış kodu |
|---|---|---|---|---|
| driver-top3 | 2026-11-23 16:18:29 | 16:22:49 | 4 dk 20 sn | 0 |
| driver-dnf | 16:22:49 | 16:42:33 | 19 dk 44 sn | 0 |
| driver-position | 16:42:33 | 16:56:02 | 13 dk 29 sn | 0 |

Toplam ≈ 37,5 dk. Yeniden başlatma olmadı (`.log.1` yok). Log'larda Python istisnası / NaN yok.

## Kabul ölçütleri

| # | Ölçüt | driver-top3 | driver-dnf | driver-position |
|---|---|---|---|---|
| 1 | Çıkış kodu 0 | ✅ | ✅ | ✅ |
| 2 | `runs` 5 eleman (seed 1–5), 5 `seed<N>.json`, `seed_isolation` = "ayrı OS süreci" | ✅ | ✅ | ✅ |
| 3 | `git.commit` = `4dd134f…`, `dirty == false`, `consistent == true` | ✅ | ✅ | ✅ |
| 4 | `hyperparams`, `epochs`, `seeds` config ile aynı | ✅ | ✅ | ✅ |
| 5 | Her seed'de `val_curve` uzunluğu = `epochs`, tüm değerler sonlu | ✅ | ✅ | ✅ |
| 6 | `device` GPU (`cuda`, ROCm) | ✅ | ✅ | ✅ |
| 7 | `clamp == [2.0, 31.0]` | — | — | ✅ |

## Sonuçlar (JSON'dan)

| Görev | Metrik | epochs | `test_mean` | `test_std_ddof1` |
|---|---|---|---|---|
| driver-top3 | roc_auc | 6 | 0.823225 | 0.004567 |
| driver-dnf | roc_auc | 19 | 0.724516 | 0.025350 |
| driver-position | nmae | 21 | 0.588612 | 0.021232 |

Seed başı `best_epoch` / `best_val` / `test`:

| Seed | driver-top3 | driver-dnf | driver-position |
|---|---|---|---|
| 1 | 2 / 0.8605 / 0.8295 | 13 / 0.7863 / 0.7622 | 21 / 0.3988 / 0.5860 |
| 2 | 1 / 0.8700 / 0.8230 | 11 / 0.8081 / 0.7252 | 16 / 0.4019 / 0.6158 |
| 3 | 2 / 0.8704 / 0.8194 | 17 / 0.8102 / 0.7250 | 15 / 0.4054 / 0.5571 |
| 4 | 3 / 0.8642 / 0.8184 | 13 / 0.7875 / 0.6911 | 13 / 0.4055 / 0.5964 |
| 5 | 2 / 0.8672 / 0.8257 | 15 / 0.7949 / 0.7190 | 18 / 0.4062 / 0.5878 |

## Dosyalar

- `results/v0/rel-f1/<görev>.json`, `results/v0/rel-f1/<görev>/seed{1..5}.json`, `results/v0/rel-f1/<görev>.log`
- `results/_preds/rel-f1/<görev>/rel-f1__<görev>__seed{1..5}.csv`
