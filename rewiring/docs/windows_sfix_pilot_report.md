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

### 3. rel-f1 / driver-position — rc=0

- **Başlangıç / bitiş:** 2026-12-05 03:46:25 → 2026-12-06 03:56:25. İki oturum:
  - 1. oturum 03:46:25 → 2026-12-05 21:32:13, kullanıcı Ctrl+C ile durdurdu (rc=130, `b2_fanout` sırasında;
    makine başka iş için kullanılacaktı). Sürücü yarım koşuyu öldürdü.
  - 2. oturum 2026-12-06 01:24:04 → 03:56:24, kaldığı yerden (`b2_fanout`) devam etti, rc=0.
  - Fiili koşu süresi ≈ 20 sa 18 dk (duraklama ≈ 3 sa 52 dk hariç).
- **Blok durumları ve seçilenler** (`results/pilot/rel-f1/driver-position/report.md`):

| Blok | Durum | Seçilen |
|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.0005, 'epochs': 18}` |
| b2_fanout | decided | `{'num_neighbors': 64}` |
| b3_channels | decided | `{'channels': 128}` |
| b4_aggr | decided | `{'aggr': 'mean'}` |
| b5_temporal | decided | `{'temporal_strategy': 'uniform'}` |

- **Seed başı gerçek ortalama süre (probe hariç):** b1_bs_lr 1036 sn (60 koşu, 17,3 sa; bs128 ≈ 1340, bs256 ≈ 960,
  bs512 ≈ 810 sn); b2 182 sn (20), b3 183 sn (15), b4 175 sn (10), b5 175 sn (10).
- **Tepe GPU belleği:** 2,79 GB.
- **Hatalar / yeniden denemeler:** yok (yalnızca kullanıcı duraklatması).
- **Yeniden başlatma notu:** 2026-12-06 01:22 yeniden başlatmada zincir baştan geçti; driver-top3 ve driver-dnf
  "karar zaten var" ile hemen rc=0 çıktı (`chain.log`'da ek START/END satırları). Bu, ikisinin klasöründe
  `driver.log`, `report.md`, `state.json`, `timeline.jsonl` dosyalarını yeniden yazdı (sonuç değişmedi); talimat
  gereği bu görevler yeniden commit'lenmedi.

### 4. rel-trial / study-outcome — rc=0

- **Başlangıç / bitiş:** 2026-12-06 03:56:25 → 2026-12-07 22:13:18 (≈ 42 sa 17 dk), tek oturum.
- **Blok durumları ve seçilenler** (`results/pilot/rel-trial/study-outcome/report.md`):

| Blok | Durum | Seçilen |
|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'uniform'}` |
| b2_bs_lr | decided | `{'batch_size': 1024, 'lr': 0.001, 'epochs': 8}` |
| b3_fanout | decided | `{'num_neighbors': 32}` |
| b4_channels | decided | `{'channels': 64}` |
| b5_aggr | decided | `{'aggr': 'mean'}` |

- **Seed başı gerçek ortalama süre (probe hariç):** b1_temporal 1023 sn (10 koşu, 2,8 sa); b2_bs_lr 1619 sn (80 koşu,
  36,0 sa; bs128 ≈ 3095, bs256 ≈ 1680, bs512 ≈ 1020, bs1024 ≈ 682 sn); b3 185 sn (20), b4 182 sn (15),
  b5 182 sn (10).
- **Sürücü blok tahmini ile karşılaştırma:** b1 tahmin ~2,0 sa / gerçek 2,8 sa; b2 tahmin ~28,2 sa / gerçek 36,0 sa.
- **Tepe GPU belleği:** 1,85 GB (rapor tabloları; probe'larda en yüksek 1,70 GB).
- **Hatalar / yeniden denemeler:** yok.
- **Not:** talimattaki tahmin ~1–1,5 gündü; gerçekleşen ≈ 1,76 gün.

### 5. rel-trial / study-adverse — rc=0

- **Başlangıç / bitiş:** 2026-12-07 22:13:18 → 2026-12-14 22:04:18 (takvim ≈ 167 sa 51 dk; fiili koşu ≈ 128 sa 40 dk,
  kapalı/boşta ≈ 39 sa 11 dk). Beş oturum:

| Oturum | Başlangıç | Son kayıt | Bitiş nedeni | Yarıda kalan koşu |
|---|---|---|---|---|
| 1 | 12-07 22:13:18 | 12-09 10:43:28 | beklenmeyen kapanma (elektrik kesintisi) | `bs256_lr0.0001/seed102`, epoch 84 |
| 2 | 12-09 23:28:53 | 12-10 13:04:40 | beklenmeyen kapanma (elektrik kesintisi) | `bs128_lr0.0001/seed103`, epoch 1 |
| 3 | 12-10 16:24:51 | 12-11 17:08:32 | beklenmeyen kapanma (elektrik kesintisi) | `bs128_lr0.005/seed104`, epoch 28 |
| 4 | 12-12 02:12:27 | 12-12 05:29:13 | Windows Update yeniden başlatması (rc=1073807364) | `bs256_lr0.0001/seed104`, epoch 89 |
| 5 | 12-12 19:31:24 | 12-14 22:04:18 | tamamlandı (rc=0) | — |

- **Blok durumları ve seçilenler** (`results/pilot/rel-trial/study-adverse/report.md`):

| Blok | Durum | Seçilen |
|---|---|---|
| b1_temporal | decided | `{'temporal_strategy': 'last'}` |
| b2_bs_lr | decided | `{'batch_size': 512, 'lr': 0.005, 'epochs': 49}` |
| b3_fanout | decided | `{'num_neighbors': 64}` |
| b4_channels | decided | `{'channels': 128}` |
| b5_aggr | decided | `{'aggr': 'mean'}` |

- **Seed başı gerçek ortalama süre (probe hariç):** b1_temporal 3111 sn (10 koşu, 8,6 sa); b2_bs_lr 4294 sn (80 koşu,
  95,4 sa; bs128 ≈ 6208, bs256 ≈ 5805, bs512 ≈ 3209, bs1024 ≈ 1953 sn); b3 1580 sn (20, 8,8 sa), b4 1572 sn
  (15, 6,6 sa), b5 1574 sn (10, 4,4 sa). Toplam 135 koşu, 123,8 sa.
- **Sürücü blok tahmini ile karşılaştırma:** b1 ~6,6 / 8,6 sa; b2 ~78,0 / 95,4 sa; b3 ~13,8 / 8,8 sa;
  b4 ~10,4 / 6,6 sa; b5 ~7,1 / 4,4 sa (tahmin / gerçek).
- **Tepe GPU belleği:** 1,28 GB (b2, bs1024).
- **Hatalar / yeniden denemeler:** koşu hatası, ıraksama veya dışlanan aday yok. Yarıda kalan dört koşu baştan
  koşuldu (toplam ≈ 3,6 sa hesap kaybı); yarım denemeler `attempts/attempt1` altında duruyor.
- **Not:** talimattaki tahmin ~1–1,5 gündü (ölçülmemişti); fiili koşu ≈ 5,4 gün.

## Zincir sonu

- `ALL DONE` 2026-12-14 22:04:18; beş görevin beşi de rc=0. `chain.log`'daki 2026-12-12T05:29:13 tarihli `ALL DONE`
  satırı geçersizdir: Windows kapanırken yazıldı, study-adverse o sırada bitmemişti.
- Her yeniden başlatmada biten dört görev "karar zaten var" ile hemen rc=0 çıktı. Bu, klasörlerindeki `driver.log`,
  `report.md`, `state.json`, `timeline.jsonl` dosyalarına yalnızca oturum kaydı ve zaman damgası ekledi; kararlar ve
  koşu sonuçları değişmedi. Bu dosyalar zincir bitince ayrı bir commit'le eklendi (görev 3'teki nota ek).
- Sürücünün "git çalışma ağacı temiz değil (13/21 dosya)" uyarıları bu log dosyalarından, henüz commit'lenmemiş
  sonuçlardan ve iki eski `_smoke_memprobe` log'undan geliyordu; kod değişikliği yok.
