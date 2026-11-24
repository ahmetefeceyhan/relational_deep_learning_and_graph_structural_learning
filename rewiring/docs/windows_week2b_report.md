# Windows Hafta 2b raporu: rel-hm skorlama profili, ikinci koşu

Talimat: `docs/windows_week2b_runbook.md`. Config: `configs/profile/scoring_v2.yaml`. Çıktılar: `results/profile/scoring_v2/`.

## Ortam

- Tarih: 2026-11-24
- Commit: `77c54a4 Hafta 2: raporda swap işareti (boş fiziksel RAM < 0,5 GB olan aşamalar)`
- Makine: DESKTOP-BCQ0BV0, AMD Ryzen 5 2600X (12 mantıksal çekirdek), 15,9 GB fiziksel RAM, Windows 11 (26300),
  Python 3.12.9, torch 2.9.1+rocm7.2.1
- §3 testleri: `pytest tests -q` → **94 geçti**, 18 uyarı (7 dk 34 sn). Testlerden sonra geride proje Python süreci
  kalmadı (yalnızca claude-mem'in chroma sunucusu, projeyle ilgisiz).
- `job_start` kayıtlarında `env.git.dirty=true`: takip edilmeyen iki eski `results/_smoke_memprobe_rel-trial_*.log`
  (kopyaları `docs/windows_memprobe_rel-trial/` altında commit'li) ve henüz commit'lenmemiş `results/profile/scoring_v2/`.
  İzlenen kaynak dosyalarda değişiklik yok.

## Başlatma

Koşu, kullanıcının isteğiyle ajan tarafından **ayrı bir PowerShell penceresinde** başlatıldı
(`Start-Process powershell -File run_week2b.ps1`; runbook §4'teki satırların aynısı). Pencere Claude Code'dan
bağımsız bir konsoldur. Koşu sırasında Claude Code bellek baskısı nedeniyle ajanın kendi arka plan izleme komutunu
öldürdü (~12:05 civarı); koşu bundan etkilenmedi.

**Yarım kalan ilk deneme:** Ajanın başlatmasından ~30 sn önce (11:16:04) aynı komutla başka bir koşu başlamış ve
import sırasında `KeyboardInterrupt` ile (Ctrl+C / pencere kapatma) kesilmiş. Muhtemelen kullanıcının kendi
penceresinden. Orkestra bu yarım kaydı tasarım gereği `semantic_topm.jsonl.1` (boş) ve
`semantic_topm.watch.jsonl.1` (yalnızca `watch_start`) olarak sakladı. `semantic_topm.log`'un başındaki traceback bu
denemeye aittir. O denemenin `orchestra.log`'u ajanın komutundaki yönlendirmeyle üzerine yazıldı (`.1` kopyası yok).

## İşler

| İş | Başlangıç | Bitiş | Durum |
|---|---|---|---|
| rel-hm/semantic_topm | 2026-11-24 11:16:49 | 12:05:50 | `job_end` · `stopped_at_10_anchors` (corr_score aşama bütçesi) |
| rel-hm/er_topm | 2026-11-24 12:06:25 | 15:06:06 | `job_timeout` (180 dk; `er_factorize` kapanmadı) |

## Kabul ölçütleri

| # | Ölçüt | Sonuç |
|---|---|---|
| 1 | İki işin JSONL'ında son olay `job_end`, `job_timeout` ya da `job_ram_guard` | ✅ (`job_end`, `job_timeout`) |
| 2 | Hiçbir işte `job_crash` yok | ✅ |
| 3 | İki işin de `.watch.jsonl`'ı var; açık aşamada heartbeat boşluğu ≤ 60 sn | ✅ (en uzun 30,5 sn) |
| 4 | `results/profile/scoring_v2/report.md` var ve iki bölüm içeriyor | ✅ |
| 5 | Her JSONL'ın `job_start`'ında `env.git.commit` = `77c54a4…` | ✅ (ikisi de `77c54a41c1805dafb2dbba2762583bd32cc5786e`) |

Ölçüt 3 komutunun çıktısı:

```
results\profile\scoring_v2\rel-hm\semantic_topm.watch.jsonl 30.508999824523926
results\profile\scoring_v2\rel-hm\er_topm.watch.jsonl 30.50499987602234
```

Heartbeat sayısı: semantic_topm 96, er_topm 356 (bunun 353'ü `er_factorize`'da). 60 sn'yi aşan boşluk yok.
Bekçi hiçbir işte `ram_guard_exit` yazmadı.

## `results/profile/scoring_v2/report.md` (tam içerik)

```markdown
# Skorlama hattı profili (Hafta 2)

k=3, m=250, anchor sayıları [10, 100, 1000], aşama bütçesi 20 dk, iş zaman aşımı 180 dk.

⚠️ swap = aşama sırasında boş fiziksel RAM 0.5 GB altına indi; o aşamanın süresi diski de ölçer, algoritma maliyeti olarak okunmamalı.

## rel-hm / semantic_topm — durum: `stopped_at_10_anchors`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.9 sn | 3.07 |  |  |
| trim_text |  | 4.2 sn | 2.65 |  |  |
| materialize |  | 3.2 dk | 7.88 |  |  |
| homogeneous_graph |  | 1.5 sn | 7.61 |  |  |
| typed_adjacency |  | 45.7 sn | 10.07 |  | ⚠️ swap (boş fiziksel RAM en az 0.28 GB) |
| embeddings |  | 10.5 dk | 12.28 |  | ⚠️ swap (boş fiziksel RAM en az 0.18 GB) |
| khop_candidates | 10 | 2.2 sn | 10.68 |  |  |
| edge_objects | 10 | 0.5 sn | 10.74 | 438.164 |  |
| type_correlations | 10 | 55.5 sn | 11.69 |  | ⚠️ swap (boş fiziksel RAM en az 0.22 GB) |
| cosine | 10 | 24.2 sn | 11.23 | 438.164 | ⚠️ swap (boş fiziksel RAM en az 0.23 GB) |
| corr_score | 10 | 32.6 dk | 10.84 | 438.164 | ⛔ StageBudgetExceeded (corr_pairs 8.192/438.164; tahmini toplam 29.0 sa) ⚠️ swap (boş fiziksel RAM en az 0.23 GB) |

- Durdu: corr_score/corr_pairs: 1955 sn bütçe aşıldı (8192/438164); tahmini toplam 104567 sn

## rel-hm / er_topm — durum: `job_timeout`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.1 sn | 2.91 |  |  |
| trim_text |  | 3.8 sn | 2.57 |  |  |
| homogeneous_graph |  | 1.0 sn | 3.51 |  |  |
| typed_adjacency |  | 42.6 sn | 10.48 |  | ⚠️ swap (boş fiziksel RAM en az 0.28 GB) |
| er_lcc |  | 20.0 sn | 11.21 |  | ⚠️ swap (boş fiziksel RAM en az 0.33 GB) |
| er_laplacian |  | 6.8 sn | 11.04 |  | ⚠️ swap (boş fiziksel RAM en az 0.25 GB) |
| er_factorize |  | ≥3.0 sa | 7.70 | | ⛔ kapanmadı (job_timeout) |
```

## `er_factorize` heartbeat'leri (bekçi, `er_topm.watch.jsonl`)

| Kayıt | Saat | `elapsed_s` | `rss_gb` | `avail_gb` | `phys_avail_gb` |
|---|---|---|---|---|---|
| İlk | 12:08:12 | 29.2 | 7.634 | 24.34 | 4.79 |
| Orta (177/353) | 13:36:45 | 5342.4 | 6.354 | 24.75 | 4.98 |
| Son | 15:05:42 | 10679.2 | 6.355 | 24.85 | 5.08 |

## Gözlenen sistem durumu

- semantic_topm'da `typed_adjacency`, `embeddings`, `type_correlations`, `cosine` ve `corr_score` aşamalarında boş
  fiziksel RAM 0,18–0,28 GB'a indi (swap işareti). Bekçinin heartbeat'lerindeki en düşük boş fiziksel RAM 0,25 GB.
- er_topm'da `typed_adjacency`, `er_lcc`, `er_laplacian` swap işaretli; `er_factorize` boyunca boş fiziksel RAM
  ~4,8–5,1 GB'ta sabit kaldı (heartbeat'lerdeki en düşük 0,79 GB, aşama başındaki geçişte).
- Bu bellek baskısı sırasında Claude Code, ajanın kendi arka plan izleme komutunu "sistem belleği kritik" gerekçesiyle
  durdurdu. Ayrı penceredeki koşu etkilenmedi. Kullanıcı tarafında yanıt vermeme gözlenmedi/bildirilmedi.
- Job log'larında (`*.log`) traceback yok (yarım ilk denemeninki hariç); yalnızca HF Hub ve torch_frame/relbench
  uyarıları.
