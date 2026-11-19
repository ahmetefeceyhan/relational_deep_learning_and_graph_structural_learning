# Windows bellek ölçümü ve rel-f1 pilotu raporu

`docs/windows_pilot_runbook.md` adımlarına göre hazırlandı. Bellek ölçümü çıktısının kopyası: `docs/windows_memprobe/`.

## Tarih, commit, makine

- **Tarih:** 2026-11-16
- **Commit:** `bbfef2d` (Hafta 1: 8 GB GPU düzeltmesi, bellek ölçümü ve pilot talimatları), çalışma ağacı temiz
- **Makine:** `DESKTOP-BCQ0BV0`, Windows 11 Pro, Ryzen 5 2600X, 17,1 GB RAM, AMD Radeon RX 9060 XT **8 GB**
  (torch `device_total_gb = 8.540`), ROCm 7.2.1, torch 2.9.1+rocm7.2.1
- **Güç ayarı:** prizdeyken uyku ve hazırda bekleme "hiçbir zaman" (`STANDBYIDLE` / `HIBERNATEIDLE` AC = 0);
  değiştirilmedi.

## pytest sonucu

`PYTHONUTF8` olmadan: **49 geçti**, 0 kaldı, 0 atlandı.

## Bellek ölçümü (§4)

Komut: `..\.venv\Scripts\python.exe scripts/pilot/rel-f1/driver_top3.py --config configs/pilot_memprobe.yaml`
Süre: 308 sn. **Çıkış kodu: 3** (blok `m1_worst_case` → `deferred`). Tüm adaylarda `lr = 0.005`, seed 1.

Değerler `blocks/m1_worst_case/probe/<aday>/result.json` ve `verdict.json` dosyalarından aynen alındı:

| Aday | `peak_dev_gb` | `device_total_gb` | `sampled_nodes_max` | `secs_per_step_median` | `peak_rss_gb` | `feasible` | `reason` |
|---|---|---|---|---|---|---|---|
| bs512_fan128_ch128 | 3.576 | 8.540 | 105491 | 0.533 | 2.122 | true | uygun (3.58/8.5 GB) |
| bs512_fan128_ch256 | 4.503 | 8.540 | 103199 | 0.720 | 2.122 | true | uygun (4.50/8.5 GB) |
| bs512_fan256_ch128 | 3.817 | 8.540 | 112780 | 0.620 | 2.131 | true | uygun (3.82/8.5 GB) |
| bs512_fan256_ch256 | 4.695 | 8.540 | 109178 | 0.815 | 2.131 | true | uygun (4.70/8.5 GB) |
| bs1024_fan128_ch128 | 6.707 | 8.540 | 205628 | 5.153 | 2.119 | true | uygun (6.71/8.5 GB) |
| bs1024_fan128_ch256 | 8.636 | 8.540 | 205792 | 14.135 | 2.145 | **false** | tepe cihaz belleği 8.64 GB > %85 × 8.5 GB |
| bs1024_fan256_ch128 | 7.052 | 8.540 | 217268 | 4.991 | 2.064 | true | uygun (7.05/8.5 GB) |
| bs1024_fan256_ch256 | 9.071 | 8.540 | 217126 | 7.172 | 2.092 | **false** | tepe cihaz belleği 9.07 GB > %85 × 8.5 GB |

Aday adlarında `_lr0.005` kısaltıldı; tam adlar `bs<bs>_lr0.005_fan<f>_ch<c>`. Eşik: 0,85 × 8,540 = 7,26 GB.

`decision.json`:
```
status: deferred
deferred: bs1024_lr0.005_fan128_ch256 → tepe cihaz belleği 8.64 GB > %85 × 8.5 GB
          bs1024_lr0.005_fan256_ch256 → tepe cihaz belleği 9.07 GB > %85 × 8.5 GB
note: Protokol §6: adaylar düşürülmez; bu adaylar kiralık donanımda koşulana kadar blok kararı verilmez.
```

Blok ertelendiği için 2 adımlık kısa eğitim koşuları (`runs/`) başlamadı.

Yorum değil, gözlem:
- Kalan iki adayın `peak_dev_gb` değeri fiziksel VRAM'den (8,54 GB) büyük. Sürücü belleği paylaşılan sistem
  belleğine taşmış görünüyor (Windows WDDM). OOM hatası olmadı.
- `bs1024_fan256_ch128` 7,05 GB ile eşiğin (7,26 GB) yalnızca 0,21 GB altında.
- bs1024 adaylarında adım süresi bs512'nin ~7–20 katı (5,0–14,1 sn).

**Kapı sonucu: GEÇMEDİ.** Runbook §4'e göre pilot başlatılmadı. Aday kümesi kararı Mac oturumunda verilecek.

## Görevler

| Görev | Durum |
|---|---|
| driver-top3 | başlatılmadı (kapı) |
| driver-dnf | başlatılmadı (kapı) |
| driver-position | başlatılmadı (kapı) |

`results/pilot/` altında hiçbir şey oluşturulmadı.

## Hatalar, yeniden başlatmalar, yapılanlar

- Hata, çökme veya yeniden başlatma olmadı. Ortamda değişiklik yapılmadı (yalnızca `pip install -e .`).
- Çözülmeyen: bs1024 × ch256 adayları bu makinede sığmıyor (yukarıdaki tablo).

## Pilot

Runbook güncellemesi (2026-11-16, commit `582362c`) uyarınca §4 atlandı, pilot doğrudan başlatıldı.

- **Commit:** `582362c` (Hafta 1: rel-f1 pilotunda bs=1024 aday kümesinden çıkarıldı (protokol §10a)).
- **pytest:** 49 geçti (`PYTHONUTF8` olmadan).
- **plan.json doğrulaması:** `b1_bs_lr` 12 aday (bs ∈ {128, 256, 512} × lr ∈ {0.0001, 0.0005, 0.001, 0.005}); bs=1024 yok.
  config sha256 `2ab241fe07b5…`, seed'ler [101, 102, 103, 104, 105].
- **Başlatma:** 2026-11-16 12:46:15, runbook §5'teki zincir komutuyla ayrı PowerShell penceresinde.
- **Uyarı (tüm koşularda):** sürücü `git çalışma ağacı temiz değil (1 dosya)` dedi; `env.git.dirty = true`,
  `dirty_files = ["?? rewiring/results/pilot/"]`. Tek kaynak pilotun kendi yazdığı, henüz izlenmeyen çıktı klasörü;
  kod `582362c`'de değişmedi.

### rel-f1 / driver-top3

- **Başlangıç / bitiş:** 2026-11-16 12:46:30 → 19:53:46 (≈ 7 sa 7 dk). **Çıkış kodu: 0** (`tamamlandı`).
- **Koşular:** 115/115 `done` + 23 probe; `diverged` 0; `nonfinite` içeren `events.jsonl` 0; yeniden deneme yok.
- **Tepe GPU belleği:** 3,86 GB (`b1_bs_lr`, bs512 adayları).
- **Klasör:** 1020 dosya, 15,1 MB, en büyük dosya 0,24 MB, `.pt` yok.

Blok tablosu (`results/pilot/rel-f1/driver-top3/report.md`'den aynen):

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 128, 'lr': 0.001, 'epochs': 3}` |  |
| b2_fanout | decided | `{'num_neighbors': 32}` |  |
| b3_channels | decided | `{'channels': 64}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

### rel-f1 / driver-dnf

- **Başlangıç / bitiş:** 2026-11-16 19:53:53 → 2026-11-18 05:28:36 (≈ 33 sa 35 dk duvar saati; içinde
  2026-11-17 09:56 → 11:51 arası ≈ 1 sa 55 dk kesinti). **Çıkış kodu: 0** (`tamamlandı`).
- **Oturumlar:** 2 (ilki Windows Update yeniden başlatmasıyla kesildi; aşağıdaki "Pilot sırasındaki olaylar").
- **Koşular:** 115/115 `done` + 23 probe; `diverged` 0; `nonfinite` içeren `events.jsonl` 0; hata nedeniyle
  yeniden deneme yok. Kesintide yarım kalan tek koşu (`b1_bs_lr/bs256_lr0.0001/seed103`) `attempts/attempt1`'de arşivli.
- **Tepe GPU belleği:** 2,95 GB (`b1_bs_lr/bs512_lr0.0001/seed104`).
- **Klasör:** 1025 dosya, 23 MB, 50 MB üstü dosya yok, `.pt` yok.

Blok tablosu (`results/pilot/rel-f1/driver-dnf/report.md`'den aynen):

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.005, 'epochs': 13}` |  |
| b2_fanout | decided | `{'num_neighbors': 64}` |  |
| b3_channels | decided | `{'channels': 128}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

### rel-f1 / driver-position

- **Başlangıç / bitiş:** 2026-11-18 05:28:38 → 2026-11-19 03:02:50 (≈ 21 sa 34 dk). **Çıkış kodu: 0** (`tamamlandı`).
- **Koşular:** 115/115 `done` + 23 probe; `diverged` 0; `nonfinite` içeren `events.jsonl` 0; yeniden deneme yok.
- **Tepe GPU belleği:** 2,79 GB (`b1_bs_lr/bs512_lr0.0001/seed101`).
- **Klasör:** 1020 dosya, 23 MB, 50 MB üstü dosya yok, `.pt` yok.

Blok tablosu (`results/pilot/rel-f1/driver-position/report.md`'den aynen):

| Blok | Durum | Seçilen | Not |
|---|---|---|---|
| b1_bs_lr | decided | `{'batch_size': 256, 'lr': 0.0005, 'epochs': 19}` |  |
| b2_fanout | decided | `{'num_neighbors': 32}` |  |
| b3_channels | decided | `{'channels': 256}` |  |
| b4_aggr | decided | `{'aggr': 'sum'}` |  |
| b5_temporal | decided | `{'temporal_strategy': 'last'}` |  |

### Pilot sırasındaki olaylar

- Claude Code oturumundaki arka plan izleyicisi bir kez sistem bellek baskısı nedeniyle kapatıldı ve yeniden kuruldu.
  Pilot süreci etkilenmedi (yeniden başlatma yok, `deneme 2/3` yok).
- **2026-11-17 09:56 — makine kendiliğinden yeniden başladı (Windows Update).** Sistem olay günlüğü: 09:56:17
  Olay 1074, `MoUsoCoreWorker.exe` (NT AUTHORITY\SYSTEM), "İşletim Sistemi: Hizmet paketi (Planlı)", neden kodu
  `0x80020010`; 09:58:13 açılış; 10:00:07 ikinci Olay 1074, `TrustedInstaller.exe`, "Yükseltme (Planlanmış)",
  `0x80020003`; 10:00:31 son açılış. Olay 41/6008 (beklenmedik kapanma) yok: çökme, güç kaybı veya bellek
  taşması değil. Etkin saatler 16:00–05:00 olduğundan Windows bu saatte yeniden başlatmaya izinliydi.
  - Kesilen koşu: `b1_bs_lr/bs256_lr0.0001/seed103`, epoch 97/100'de (son olay 09:56:15). Kesilmeden önce sağlıklı:
    RSS 2,0 GB, boş RAM 5,6 GB, GPU tepe 1,58 GB, `fault.log` boş, `nonfinite` yok. `status.json`/`result.json`
    yazılmadı; sürücü süreciyle birlikte öldü.
  - Kesinti anında b1_bs_lr'de 28/60 koşu bitmişti; bitenler etkilenmedi.
  - Yeniden başlatma: 11:51:36'da runbook §5 zincir komutu, top3 hariç (dnf → position). Sürücü biten koşuları
    atlıyor, yarım koşuyu `attempts/` altına arşivleyip aynı seed'le baştan koşuyor. Kodda ve config'te değişiklik yok.
  - Yeniden başlatma sonrası bekleyen güncelleme yeniden başlatması yok (`RebootPending`/`RebootRequired` kayıtları yok).
    Tekrarını önlemek için güncellemeler pilot süresince duraklatılmalı (Ayarlar → Windows Update → Duraklat);
    bu makine ayarı kullanıcıya bırakıldı.
- **Koşuların kaydettiği git durumu (`events.jsonl` → `env.git`).** Pilot sürerken depoya commit atıldı ve
  `origin/master` çekildi; koşular şu durumları kaydetti:

  | Görev | commit | çalışma ağacında merge'ü bekleyen kod | koşu + probe |
  |---|---|---|---|
  | driver-dnf | `582362c` | yok | 4 |
  | driver-dnf | `a9ee733` | yok | 36 |
  | driver-dnf | `bd4c1d6` | yok | 25 |
  | driver-dnf | `bd4c1d6` | var (2026-11-17 23:11'den itibaren) | 73 |
  | driver-position | `bd4c1d6` | var | 138 |

  `582362c..bd4c1d6` arasında `src/`, `configs/`, `scripts/` değişmedi (yalnızca sonuç ve doküman commit'leri).
  "Merge'ü bekleyen kod": `git pull` sonrası `progress.md` çakışmasıyla açık kalan merge'ün çalışma ağacına
  getirdiği `data/fkeys.py`, `rewiring/shortcut_injection.py`, `solvers/effective_resistance.py` (nullable-FK
  düzeltmesi). Bu üç modül pilot hattında (`training/pilot_worker`, `pilot_driver`, `data/missing.py`, backbones)
  import edilmiyor; pilot koşularının çalıştırdığı kod tüm koşularda aynı. Merge, pilot bittikten sonra
  `5d2f6ca` olarak commit'lendi (pytest 61/61).
