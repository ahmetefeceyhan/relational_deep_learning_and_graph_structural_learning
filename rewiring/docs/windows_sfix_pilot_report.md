# Windows raporu: sampler düzeltmesi sonrası pilotların yeniden koşusu

Talimat: `docs/windows_sfix_pilot_runbook.md`. Bu rapor yalnızca olguları kaydeder; skor yorumu yoktur.

## Hazırlık (§3) — 2026-12-03

- **Makine:** Windows 11 Pro, AMD Ryzen 5 2600X, ~15,9 GB RAM, NVIDIA GPU (pilot sınırı 8,5 GB). AC'de uyku kapalı
  (`STANDBYIDLE = 0`).
- **Eski koşu:** eski rel-trial study-adverse pilotu zaten durmuştu (`state.json`: `durduruldu`, rc=130,
  2026-11-29 16:45, blok `b2_bs_lr`). Geride pilot Python süreci yoktu.
- **Pull:** `git pull --ff-only` → `c531204`. Talimattaki düzeltme hash'i `1c55e30` depoda yok (muhtemelen yeniden
  yazılmış); sampler düzeltmesi `8d81301` ("sampler yön hatası düzeltildi") HEAD'in atası.
- **Yerel değişiklik:** `results/pilot/summary.md` sürücü tarafından eski rel-trial satırlarıyla yeniden üretilmişti
  (pull'u engelliyordu). Kopyası `results/pilot_failed_sampler/rel-trial/summary_local_2026-11-29.md` olarak
  saklandı, dosya geri alındı.
- **Eski rel-trial taşıması:** `results/pilot/rel-trial/` → `results/pilot_failed_sampler/rel-trial/` (54 MB,
  `.pt` / >50 MB dosya yok). İçerik: `study-outcome` (tamamlandı, rc=0, 2026-11-26 15:27:52) ve `study-adverse`
  (durduruldu, rc=130, blok `b2_bs_lr` çalışıyordu). Commit `7ce9e0c`. Taşımadan sonra `results/pilot/` boş.
- **Testler:** ilk koşu 140 geçti, 1 başarısız: `tests/test_er_local.py::test_component_er_matches_dense[amg]` —
  `ModuleNotFoundError: pyamg`. `pyamg>=5.0` `requirements.txt`'te var (2026-11-25, `076d7e7`) ama venv'e
  kurulmamıştı; kod değişikliği yapılmadan `pip install "pyamg>=5.0"` ile kuruldu, test geçti. Sonuç: **141/141**
  (talimattaki 130, Aşama B testleri eklenmeden önceki sayı). `test_sampler_direction.py` geçti.
- **Başlatma:** zincir kullanıcının kendi açtığı PowerShell penceresinde, §4 bloğunun birebir kopyası olan
  `C:\Users\ahmet.ceyhan23\run_sfix_pilot_chain.ps1` ile başlatıldı.
- **Not:** sürücü başlangıçta "git çalışma ağacı temiz değil (3 dosya)" uyarısı verdi. Bunlar izlenmeyen iki eski
  `results/_smoke_memprobe_rel-trial_*.log` dosyası ve yeni `results/pilot/` klasörüdür; kod değişikliği yok.
- **Not:** `chain.log` Windows PowerShell `Tee-Object` nedeniyle UTF-16 kodlu.

## Görevler

### 1. rel-f1 / driver-top3 — rc=0

- **Başlangıç / bitiş:** 2026-12-03 14:57:35 → 21:34:37 (≈ 6 sa 37 dk).
- **Blok durumları ve seçilenler** (`results/pilot/rel-f1/driver-top3/report.md`):

| Blok | Durum | Seçilen |
|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 128, 'lr': 0.001, 'epochs': 3}` |
| b2_fanout | decided | `{'num_neighbors': 64}` |
| b3_channels | decided | `{'channels': 128}` |
| b4_aggr | decided | `{'aggr': 'mean'}` |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |

- **Seed başı gerçek ortalama süre (probe hariç):** b1_bs_lr 346 sn (60 koşu, 5,77 sa); b2–b5 ≈ 40 sn
  (b2 20, b3 15, b4 10, b5 10 koşu).
- **Tepe GPU belleği:** 3,86 GB (b1, bs512).
- **Hatalar / yeniden denemeler:** yok.

### 2. rel-f1 / driver-dnf — rc=0

- **Başlangıç / bitiş:** 2026-12-03 21:34:37 → 2026-12-05 03:46:25 (≈ 30 sa 12 dk).
- **Blok durumları ve seçilenler** (`results/pilot/rel-f1/driver-dnf/report.md`):

| Blok | Durum | Seçilen |
|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.005, 'epochs': 13}` |
| b2_fanout | decided | `{'num_neighbors': 64}` |
| b3_channels | decided | `{'channels': 128}` |
| b4_aggr | decided | `{'aggr': 'sum'}` |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |

- **Seed başı gerçek ortalama süre (probe hariç):** b1_bs_lr 1613 sn (60 koşu, 26,9 sa; bs128 ≈ 2070, bs256 ≈ 1500,
  bs512 ≈ 1290 sn); b2 201 sn (20), b3 205 sn (15), b4 195 sn (10), b5 196 sn (10).
- **Tepe GPU belleği:** 2,95 GB.
- **Hatalar / yeniden denemeler:** yok.
- **Not:** talimattaki tahmin ~1–1,5 gündü; gerçekleşen ≈ 1,26 gün.
