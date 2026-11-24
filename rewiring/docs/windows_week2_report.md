# Windows Hafta 2 raporu: skorlama profili + rel-trial bellek ölçümü

`docs/windows_week2_runbook.md` adımlarına göre hazırlandı. Skorlar ve süreler yorumlanmadan aktarılmıştır.

## Tarih, commit, makine

- **Tarih:** 2026-11-23 → 2026-11-24
- **Commit:** runbook commit'i `2151718`; koşu, kullanıcı onayıyla yapılan test düzeltmesi **`a46bf42`** üzerinden
  koştu (aşağıya bkz.). Dört JSONL'ın `env.git.commit` alanı `a46bf42`.
- **Makine:** Windows 11 Pro, AMD Ryzen 5 2600X, 15,9 GB görünür RAM, AMD Radeon RX 9060 XT 8 GB
  (`device_total_gb = 8.540`), torch 2.9.1+rocm7.2.1
- **Ortam:** kullanıcı uykuyu kapattığını ve Windows Update'i duraklattığını onayladı.

## §3 Test sonucu

- `2151718` üzerinde: `1 failed, 86 passed, 18 warnings in 439.33s`. Başarısız:
  `tests/test_profile_scoring.py::test_report_shows_open_stage_and_budget_estimate`
  ```
  >  assert "| er_factorize |  | ≥2.0 sa | 14.50 |" in text and "kapanmadı" in text
  E  AssertionError: assert ('| er_factorize |  | ≥2.0 sa | 14.50 |' in '# Skorlama hattÄ± profili (Hafta 2)...
  ```
  Kök neden: test, UTF-8 yazılan raporu (`profile_scoring.py:271`, `encoding="utf-8"`) kodlama belirtmeden
  `read_text()` ile okuyordu; Windows varsayılanı cp1252 olduğundan `≥` → `â‰¥`. `PYTHONUTF8=1` ile geçiyordu.
- Kullanıcı onayıyla (runbook'un `tests/` kuralının dışında) `test_profile_scoring.py` ve `test_profiling.py`'deki
  iki `read_text()` çağrısına `encoding="utf-8"` eklendi; üretim kodu değişmedi (commit `a46bf42`).
- `a46bf42` üzerinde, `PYTHONUTF8` olmadan: **87 passed** (409 sn).
- O sırada başlatılmış olan ilk profil koşusu (~2 dk, rel-trial/semantic_topm `load_db` sonrası) durduruldu; çıktısı
  depoya alınmadı.

## A. Skorlama profili

### İşler

| İş | Başlangıç | Bitiş | Süre | Son olay / durum |
|---|---|---|---|---|
| rel-trial/semantic_topm | 2026-11-23 19:25:57 | 20:23:01 | 57,1 dk | `job_end` · `stopped_at_1000_anchors` |
| rel-trial/er_topm | 2026-11-23 22:55:45 | 11-24 01:40:41 | 164,9 dk | `job_end` · `stopped_at_10_anchors` |
| rel-hm/semantic_topm | 2026-11-24 01:41:36 | 01:55:20 | 13,7 dk | **`job_crash`** (rc=1) |
| rel-hm/er_topm | 2026-11-24 01:55:39 | 04:55:20 | 179,7 dk | `job_timeout` |

Orkestra çıkış kodu 1 (`job_crash` nedeniyle). Profil komutu ilk kez 2026-11-23 19:25:42'de, ikinci kez 22:55:28'de
başladı; 04:55:20'de bitti.

**Kesinti ve yeniden başlatma:** İlk koşu Claude Code'un arka plan komutu olarak başlatılmıştı. ~21:30'da sistem
belleği kritik düzeye inince Claude Code'un bellek baskısı koruması komutu durdurdu (profilin kendi RAM bekçisi
değil). O anda rel-trial/er_topm `er_factorize` aşamasındaydı (son heartbeat: 4457,6 sn, RSS 5,08 GB, boş fiziksel RAM
6,12 GB). Runbook §4'e göre `orchestra.log` → `orchestra.log.1` yapıldı ve aynı komut bağımsız bir PowerShell
penceresinde bir kez yeniden başlatıldı. Biten rel-trial/semantic_topm atlandı (`kayıt var, atlanıyor`); yarım
rel-trial/er_topm JSONL'ı `er_topm.jsonl.1` olarak saklandı ve iş baştan koştu.

### Kabul ölçütleri

| # | Ölçüt | Durum |
|---|---|---|
| 1 | Dört işin JSONL'ında son olay `job_end` / `job_timeout` / `job_ram_guard` | ❌ (rel-hm/semantic_topm: `job_crash`) |
| 2 | Hiçbir işte `job_crash` yok | ❌ (rel-hm/semantic_topm) |
| 3 | `results/profile/scoring/report.md` var ve dört bölüm içeriyor | ✅ |
| 4 | Her JSONL'ın `job_start` satırında `env.git.commit` = koşu commit'i (`a46bf42`) | ✅ |

### rel-hm/semantic_topm çökmesi

`semantic_topm.log`'un son satırları (traceback; ilerleme çubuğu satırları kısaltıldı):

```
Embedding raw data in mini-batch: 100%|██████████| 5360/5360 [00:15<00:00, 338.44it/s]
Traceback (most recent call last):
  File "...\rewiring\scripts\profile_scoring.py", line 294, in <module>
    raise SystemExit(main())
  File "...\rewiring\scripts\profile_scoring.py", line 288, in main
    run_job(cfg, dataset, filt)
  File "...\rewiring\scripts\profile_scoring.py", line 175, in run_job
    ctx = prepare_context(db, filt, data=data, col_stats_dict=col_stats_dict, full_graph=full_graph, prof=prof)
  File "...\rewiring\src\rewiring\rewiring\shortcut_injection.py", line 339, in prepare_context
    ctx.emb = compute_initial_embeddings(
  File "...\rewiring\src\rewiring\rewiring\shortcut_injection.py", line 198, in compute_initial_embeddings
    x_dict = encoder(data.tf_dict)
  File "...\.venv\Lib\site-packages\relbench\modeling\nn.py", line 91, in forward
    node_type: self.encoders[node_type](tf) for node_type, tf in tf_dict.items()
  File "...\.venv\Lib\site-packages\torch_frame\nn\models\resnet.py", line 197, in forward
    x, _ = self.encoder(tf)
  File "...\.venv\Lib\site-packages\torch_frame\nn\encoder\stypewise_encoder.py", line 87, in forward
    x = torch.cat(xs, dim=1)
RuntimeError: [enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: you tried to allocate 23327672832 bytes.
```

JSONL'da `stage_abort` (`embeddings`, 267,4 sn, tepe RSS 11,61 GB) ve ardından `job_crash` (`returncode: 1`).

**Kök neden (gözlem; düzeltilmedi):** `compute_initial_embeddings` (`src/rewiring/rewiring/shortcut_injection.py:175–208`)
rastgele başlatılmış `HeteroEncoder`'ı tüm `data.tf_dict` üzerinde tek çağrıda, bölmeden koşturuyor. rel-hm'de
`transactions` tablosu 15.187.287 satır; `StypeWiseFeatureEncoder` çıktısı `[N, kolon, channels]` boyutunda tek
`torch.cat` ile birleştiriliyor: 23.327.672.832 B / 4 B / 15.187.287 = 384 = 12 kolon × 32 kanal (varsayılan
`channels=32`). Yani tek bir ≈ 23,3 GB CPU tensörü isteniyor; makinede 15,9 GB fiziksel RAM var. Çökmeden önceki
heartbeat'lerde `phys_avail_gb = 0.0`. Python istisnası olduğundan runbook'a göre "hata"dır; kod değiştirilmedi.

### Sistem durumu

- rel-trial işlerinde boş fiziksel RAM yaklaşık 4,9–6,1 GB'a indi; rel-hm/semantic_topm'da `embeddings` aşamasında
  0,0 GB'a düştü (sanal bellek, swap dahil, `avail_gb ≈ 30`). Yoğun swap kullanıldı.
- Claude Code'un bellek baskısı koruması gece boyunca iki kez kendi arka plan izleme komutlarını sonlandırdı (ilki
  koşunun kendisini de; yukarıya bkz.). Bağımsız penceredeki koşu bundan etkilenmedi.
- Makinenin yanıt vermez hale gelip gelmediği gözlenmedi (gece gözetimsiz koştu).

### `results/profile/scoring/report.md` (tam içerik)

```markdown
# Skorlama hattı profili (Hafta 2)

k=3, m=250, anchor sayıları [10, 100, 1000], aşama bütçesi 20 dk, iş zaman aşımı 180 dk.

## rel-trial / semantic_topm — durum: `stopped_at_1000_anchors`

Satır: 5.434.924 · düğüm: 5.434.924 · yönlü kenar: 15.335.102

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 6.9 sn | 4.71 |  |  |
| trim_text |  | 17.5 sn | 3.85 |  |  |
| materialize |  | 7.0 dk | 7.14 |  |  |
| homogeneous_graph |  | 0.4 sn | 6.85 |  |  |
| typed_adjacency |  | 10.4 sn | 8.39 |  |  |
| embeddings |  | 6.1 dk | 11.78 |  |  |
| khop_candidates | 10 | 0.3 sn | 9.51 |  |  |
| edge_objects | 10 | 0.1 sn | 9.51 | 36.448 |  |
| type_correlations | 10 | 1.8 sn | 9.57 |  |  |
| cosine | 10 | 0.3 sn | 9.57 | 36.448 |  |
| corr_score | 10 | 0.0 sn | 9.57 | 36.448 |  |
| topm | 10 | 0.0 sn | 9.58 |  |  |
| khop_candidates | 100 | 19.6 sn | 11.59 |  |  |
| edge_objects | 100 | 7.2 sn | 11.59 | 1.178.506 |  |
| type_correlations | 100 | 2.0 sn | 11.53 |  |  |
| cosine | 100 | 8.7 sn | 11.48 | 1.178.506 |  |
| corr_score | 100 | 0.4 sn | 11.29 | 1.178.506 |  |
| topm | 100 | 0.6 sn | 11.43 |  |  |
| khop_candidates | 1000 | 6.0 dk | 11.62 |  |  |
| edge_objects | 1000 | 4.3 dk | 5.93 | 11.909.144 |  |
| type_correlations | 1000 | 9.9 dk | 14.79 |  |  |
| cosine | 1000 | 90.9 sn | 3.75 | 11.909.144 |  |
| corr_score | 1000 | 20.0 dk | 3.92 | 11.909.144 | ⛔ StageBudgetExceeded (corr_pairs 57.344/11.909.144; tahmini toplam 69.4 sa) |

- 10 anchor: 36.448 aday

- 100 anchor: 1.178.506 aday

- Durdu: corr_score/corr_pairs: 1203 sn bütçe aşıldı (57344/11909144); tahmini toplam 249781 sn

## rel-trial / er_topm — durum: `stopped_at_10_anchors`

Satır: 5.434.924 · düğüm: 5.434.924 · yönlü kenar: 15.335.102

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 8.4 sn | 4.51 |  |  |
| trim_text |  | 18.2 sn | 3.82 |  |  |
| homogeneous_graph |  | 0.3 sn | 1.87 |  |  |
| typed_adjacency |  | 10.9 sn | 4.04 |  |  |
| er_lcc |  | 2.7 sn | 4.69 |  |  |
| er_laplacian |  | 1.3 sn | 5.15 |  |  |
| er_factorize |  | 91.4 dk | 10.99 |  |  |
| khop_candidates | 10 | 0.0 sn | 8.77 |  |  |
| edge_objects | 10 | 0.0 sn | 8.77 | 36.448 |  |
| er_score | 10 | 72.9 dk | 8.95 | 36.448 | ⛔ StageBudgetExceeded (er_pairs 4.096/36.448; tahmini toplam 10.8 sa) |

- Durdu: er_score/er_pairs: 4372 sn bütçe aşıldı (4096/36448); tahmini toplam 38902 sn

## rel-hm / semantic_topm — durum: `job_crash`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 10.9 sn | 3.36 |  |  |
| trim_text |  | 4.1 sn | 2.97 |  |  |
| materialize |  | 7.0 dk | 7.92 |  |  |
| homogeneous_graph |  | 1.2 sn | 6.97 |  |  |
| typed_adjacency |  | 49.9 sn | 11.33 |  |  |
| embeddings |  | 4.5 dk | 11.61 |  | ⛔ RuntimeError |
| — | | | | | ⛔ job_crash: aşamalar arasında kesildi |

## rel-hm / er_topm — durum: `job_timeout`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.5 sn | 2.59 |  |  |
| trim_text |  | 3.7 sn | 2.59 |  |  |
| homogeneous_graph |  | 1.0 sn | 2.95 |  |  |
| typed_adjacency |  | 41.2 sn | 11.88 |  |  |
| er_lcc |  | 13.8 sn | 11.91 |  |  |
| er_laplacian |  | 6.5 sn | 11.64 |  |  |
| er_factorize |  | ≥0.0 sn | 0.00 | | ⛔ kapanmadı (job_timeout) |
```

Not (gözlem): rel-hm/er_topm'da `er_factorize` 01:56:49'da başladı (`nnz = 77.006.746`) ve `job_timeout`'a
(04:55:20) kadar bu aşama için JSONL'a hiç `heartbeat` yazılmadı (işin yalnızca iki heartbeat'i var, ikisi de
`typed_adjacency`'de; ikincisinde `phys_avail_gb = 0.57`). Raporun "≥0.0 sn · 0.00" satırı bu yüzden.
rel-trial/er_topm'un aynı aşamasında 37 heartbeat yazılmıştı.

## B. rel-trial bellek ölçümü

| Görev | Başlangıç | Bitiş | Çıkış kodu |
|---|---|---|---|
| study_outcome | 2026-11-24 04:55:20 | 05:34:22 | 0 |
| site_success | 2026-11-24 05:34:22 | 06:13:17 | 0 |

Kaynak: `blocks/m1_worst_case/probe/<aday>/result.json` ve `verdict.json`. Kopya: `docs/windows_memprobe_rel-trial/`.
`device_total_gb` tüm adaylarda 8.540. `lr` tüm adaylarda 0.005.

**study_outcome**

| Aday | peak_dev_gb | sampled_nodes_max | secs_per_step_median | peak_rss_gb | feasible | reason |
|---|---|---|---|---|---|---|
| bs512_fan128_ch128 | 0.878 | 25.823 | 0.291 | 6.343 | True | uygun (0.88/8.5 GB); seed başı tahmini ~0.0 dk |
| bs512_fan128_ch256 | 1.139 | 27.532 | 0.284 | 6.589 | True | uygun (1.14/8.5 GB); seed başı tahmini ~0.0 dk |
| bs512_fan256_ch128 | 0.985 | 30.196 | 0.284 | 6.364 | True | uygun (0.99/8.5 GB); seed başı tahmini ~0.0 dk |
| bs512_fan256_ch256 | 1.249 | 31.561 | 0.292 | 6.508 | True | uygun (1.25/8.5 GB); seed başı tahmini ~0.0 dk |
| bs1024_fan128_ch128 | 1.448 | 49.811 | 0.292 | 6.476 | True | uygun (1.45/8.5 GB); seed başı tahmini ~0.0 dk |
| bs1024_fan128_ch256 | 1.936 | 54.213 | 0.358 | 6.508 | True | uygun (1.94/8.5 GB); seed başı tahmini ~0.0 dk |
| bs1024_fan256_ch128 | 1.606 | 56.913 | 0.316 | 6.487 | True | uygun (1.61/8.5 GB); seed başı tahmini ~0.0 dk |
| bs1024_fan256_ch256 | 2.125 | 61.080 | 0.396 | 6.521 | True | uygun (2.13/8.5 GB); seed başı tahmini ~0.0 dk |

**site_success**

| Aday | peak_dev_gb | sampled_nodes_max | secs_per_step_median | peak_rss_gb | feasible | reason |
|---|---|---|---|---|---|---|
| bs512_fan128_ch128 | 1.601 | 16.303 | 0.167 | 6.419 | True | uygun (1.60/8.5 GB); seed başı tahmini ~0.4 dk |
| bs512_fan128_ch256 | 1.655 | 16.224 | 0.201 | 6.388 | True | uygun (1.66/8.5 GB); seed başı tahmini ~0.4 dk |
| bs512_fan256_ch128 | 2.242 | 18.627 | 0.172 | 6.547 | True | uygun (2.24/8.5 GB); seed başı tahmini ~0.4 dk |
| bs512_fan256_ch256 | 2.309 | 18.111 | 0.210 | 6.492 | True | uygun (2.31/8.5 GB); seed başı tahmini ~0.6 dk |
| bs1024_fan128_ch128 | 2.846 | 28.885 | 0.220 | 6.555 | True | uygun (2.85/8.5 GB); seed başı tahmini ~0.3 dk |
| bs1024_fan128_ch256 | 2.913 | 28.794 | 0.284 | 6.583 | True | uygun (2.91/8.5 GB); seed başı tahmini ~0.4 dk |
| bs1024_fan256_ch128 | 3.826 | 32.164 | 0.244 | 6.596 | True | uygun (3.83/8.5 GB); seed başı tahmini ~0.4 dk |
| bs1024_fan256_ch256 | 3.908 | 32.075 | 0.296 | 6.593 | True | uygun (3.91/8.5 GB); seed başı tahmini ~0.5 dk |

Sığmayan aday yok. Kapı kararı verilmedi. (Sürücü log'u, 2 adımlık skorlar üzerinden bir `KARAR m1_worst_case`
satırı yazıyor; runbook'a göre skorlar anlamsızdır, aktarılmadı.)

## Commit'lenen / commit'lenmeyen

- `.pt` veya 50 MB üstü dosya yok.
- `0c0e809` Hafta 2: skorlama profili (Windows): `results/profile/scoring/` (12 dosya) + `progress.md`.
- Bu rapor, `docs/windows_memprobe_rel-trial/` (iki görev + iki `_smoke_memprobe_rel-trial_*.log`) + `progress.md`:
  `Hafta 2: rel-trial bellek ölçümü (Windows)`.
