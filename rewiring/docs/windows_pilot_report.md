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
