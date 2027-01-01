# progress.md — Haftalık İlerleme Takibi

Her haftalık plan işi bittikten sonra güncellenir (kural: kök `CLAUDE.md`). Her kayıt: tarih,
yapılan iş, bu haftanın kalanında yapılacaklar, açık uçlar, ilgili commit.

## 12 Haftalık Plan (genel şema)

| Hafta | Faz | Başlık | Durum |
|---|---|---|---|
| 1–2 | 1 | Codebase Standardization, Bug Fixes & Profiling | 🟡 Hafta 2 hazırlığı |
| 3–4 | 1 | Scalable O(\|V\|) Resistance & ANN Solver | ⬜ |
| 5–6 | 2 | Differentiable Column/Table Filtering (L0 + VIB) | 🟡 kod hazır, koşu bekliyor |
| 7–8 | 2 | RELGNN Atomic Route & Template Injection Module | 🟡 kod hazır, koşu bekliyor |
| 9–10 | 3 | Full RelBench Benchmark & Density Sweeps | ⬜ |
| 11–12 | 3 | Statistical Verification, Ablations & Paper Writing | ⬜ |

### Ay 1 — Pipeline Engineering, Bug Remediation & Scalable Solvers
- **Hafta 1: Codebase Setup & Confound Control Fixes**
  - [~] Reusable PyG pipeline + saf-PyTorch neighbor sampler entegrasyonu
  - [~] Batch size / lr (ve diğer eğitim sabitleri) — PDF'teki sabit değerler yerine V0 pilotuyla test tabanlı seçim; protokol ön-kayıtlı (`docs/pilot_protocol.md`); sampler düzeltmesi sonrası pilot yeniden koşuldu (Windows, 2026-12-03 → 14); rel-f1 (3 görev) ve rel-trial (study-outcome, study-adverse) sabitlendi (`configs/<veri seti>/<görev>.yaml`, epoch: protokol §11, 2026-12-15); site-success ve diğer veri setleri bekliyor
  - [x] rel-stack nullable FK `int64` cast hatasının düzeltilmesi — S1 (RelBench ile aynı), flag yok; rel-stack/rel-avito/rel-f1'de RelBench kenar kümesiyle birebir (`docs/nullable_fk_literature.md` §10)
- **Hafta 2: Performance Profiling**
  - [x] rel-trial (5.4M) ve rel-hm (16.7M) skorlama hattının profili: aday madenciliği mi, öznitelik gömme mi >4 sa darboğazı? — ikisi de değil: korelasyon skorlaması (uygulama hatası, düzeltildi) ve ER çözücü (faktörizasyon + çift başına çözüm → Hafta 3–4)
- **Hafta 3–4: Scalable O(\|V\|) Structural Solver**
  - [ ] Localized Subgraph Resistance Solver + FAISS tabanlı ANN (kNN) indeksleyici (Cholesky yerine)
  - [ ] rel-trial skorlama süresi >4 sa → <15 dk doğrulaması
  - [ ] **Hafta başında karar verilecek:** rel-stack'te 170k kullanıcı + 87k rozet (kullanıcı+rozet adacıkları) en büyük bağlı bileşenin dışında, ER skorlamasına girmiyor; kullanıcı görevlerinde seed olabilirler (`docs/nullable_fk_literature.md` §10)

### Ay 2 — Dual Structural Optimizer & SOTA Backbones
- **Hafta 5–6: Differentiable Information Filtering**
  - [~] Kolon (g_Ti) ve tablo (s_Ti) için Hard-Concrete L0 kapıları — *2026-11-26: Cheng & Luo baseline'ı olarak (katkı değil)*; kod + testler 2026-12-15, config taslak (`docs/cheng_luo_baseline.md`)
  - [~] VIB sıkıştırma katmanı — aynı
  - [ ] rel-f1 ve rel-trial toy görevlerinde filtreleme davranışı doğrulaması
- **Hafta 7–8: Schema Rewiring & Atomic Route Integration**
  - [x] RELGNN şema ayrıştırıcı: köprü/hub düğümleri üzerinde atomic route çıkarımı (`rewiring/atomic_routes.py`)
  - [x] Türevlenebilir mesaj füzyonu FUSE(h_mid, h_src) + öğrenilebilir şablon kapıları g_k (kod + test; ölçüm yok)
  - [ ] RelGT backbone (5-elemanlı tokenization: feature, type, hop, time, GNN-PE)

### Ay 3 — Benchmarking, İstatistik, Makale
- **Hafta 9–10: Benchmark & Density Sweeps**
  - [ ] 5 seed × 5 veri seti (rel-f1, rel-avito, rel-trial, rel-amazon, rel-hm)
  - [ ] Filtreleme gücü × enjeksiyon yoğunluğu 2B log-grid sweep
- **Hafta 11: İstatistiksel anlamlılık & ablasyon**
  - [ ] Paired t-test (p<0.01), %95 GA
  - [ ] Ablasyon: Full / No Filtering / No Injection / No VIB / Base GNN / RelGT
- **Hafta 12: Makale & paketleme**
  - [ ] NeurIPS/ICLR formatında taslak
  - [ ] Açık kaynak paket (çözücü, atomic route parser, ön-kayıtlı confound doğrulama çerçevesi)

Gösterim: `[ ]` yapılmadı · `[~]` kısmen · `[x]` bitti.

---

## Kayıtlar (en yeni üstte)

### Hafta 4 — 2027-01-01 · Final rapor ders belgesine göre yeniden yazıldı

**Yapılan:**
- `paper/final_report/main.tex`: ACM sigconf, 6 sayfa + kaynakça; ders belgesinin istediği bütün bölümler (design,
  implementation, threats to validity dahil). Duyarlılık analizleri eklendi: eğitim bütçesi, kapı eşiği, baseline
  hiperparametreleri (hepsi mevcut sonuç dosyalarından, yeni koşu yok).
- Düzeltme: önceki taslak edge scorer'a yanlışlıkla "self-supervised" diyordu; scorer task label'larıyla eğitilir.
- `scripts/reproduce_report.py`: tek komutla istatistikler seed dosyalarından yeniden hesaplanır, dondurulmuş raporlarla
  karşılaştırılır (üçü de eşleşti), tablolar, grafikler ve PDF üretilir. Kök `README.md` yazıldı.
- `scripts/verify_duckdb.py`: 5 görevin label'ları DuckDB'de SQL ile yeniden üretildi, 15 bölmenin hepsi birebir aynı;
  28 FK'nin join satır sayısı grafın kenar sayısına eşit (rel-f1 169.421, rel-trial 7.667.551).
- Testler: 212 geçti.

**Açık uçlar (kullanıcı kararı):** commit'lerin push edilmesi, reponun public yapılması, yazar/kurum bilgisi ve yapay zekâ
kullanım notu, sunum + canlı demo.

### Hafta 4 — 2026-12-29 (3) · Final rapor taslağı

- `paper/final_report/{main.tex,refs.bib,main.pdf}`: İngilizce ilk taslak, 5 sayfa. Ana deney, uzun bütçe (keşif etiketiyle), ER tanısı,
  Aşama B, sınırlar. Sonuç tabloları ve grafik `scripts/make_report_assets.py` ile dondurulmuş JSON'lardan üretilir.
- rel-trial V0, RelBench'in yayınladığı değerlere yakın: outcome 0,702 / 0,686; adverse 44,32 / 44,47 (arXiv 2407.20060, Tablo 3–4).
- Derleme: `python scripts/make_report_assets.py && cd paper/final_report && tectonic main.tex`.
- **Açık uç:** ders teslim biçimi (sayfa sınırı, şablon) bilinmiyor; taslak kullanıcı ve profesör okumasını bekliyor.

### Hafta 4 — 2026-12-29 (2) · Uzun bütçe sonucu incelendi (keşif, protokol §9)

- **Okuma 1 geçerli:** `full − v0` = −0,0316 AUROC [−0,0398, −0,0234], 0/10 seed pozitif. Zarar kısa eğitimle açıklanmıyor
  (kısa bütçede −0,0337). Ana karar aynı: hipotez desteklenmiyor. JSON'lardan bağımsız hesapla doğrulandı.
- **Kapılar bu kez seçim yaptı:** `full`'da 9/10 seed'de seçilen modelde kapıların bir kısmı kapalı (ort. 38/192 şablon,
  4,5/10 rota). `filter`'da 7/10 seed'de seçilen modelde hâlâ bütün kapılar açık.
- **Zarar filtre bloğuyla birlikte geliyor:** `filter − v0` −0,0292; şablon ve rota eklemek bunu ne düzeltiyor ne anlamlı
  biçimde artırıyor. `filter` kapıları ve VIB'yi birlikte içerir; hangisinin zarar verdiği ayrılmadı.
- **Val–test farkı:** val'de `full` ≈ `v0` (0,673 / 0,675), test'te 0,03 geride. Nedeni sınanmadı.
- **Sırada:** rapor yazımı. Zorunlu Windows koşusu kalmadı.

### Hafta 4 — 2026-12-29 · Uzun bütçe koşusu Windows'ta tamamlandı (ALL DONE)

- `long_budget.yaml` zinciri `rc=0` (commit `49079cb`): study-outcome 50/50 koşu, 33,24 sa; sonuç commit'leri `947b302`, `95b86f0`.
  Rapor `results/structure_long/report.md` (keşif, birleşik karara girmez). Uyarı/geçersiz sonuç yok. Ayrıntı: `docs/windows_final_report.md`.

### Hafta 4 — 2026-12-27 (2) · Yapı deneyi sonucu + uzun bütçe koşusu hazır (koşulmadı)

- **Ana sonuç (ön-kayıtlı kural):** hipotez desteklenmiyor. `full − v0` hiçbir görevde yararlı değil, study-outcome'da
  zararlı (−0,034 AUROC). Aşama B (20 seed): dört scorer'da da katkı yok.
- **Sınır:** study-outcome ve driver-top3'te lr × adım (0,12 / 0,044) kapıların kapanmasına yetmiyor; seçilen modellerde
  hepsi açık. Bu iki görevde kapıların seçimi sınanmadı.
- **Ek koşu (kullanıcı onayı, keşif):** study-outcome, 240 epoch, 5 kol × 10 seed. Ön-kayıt eki `docs/structure_protocol.md`
  §9, config `configs/structure/rel-trial_outcome_long.yaml`, zincir `configs/chain/long_budget.yaml`. Analiz keşif
  koşularını ayrı etiketler; ana rapor aynı kaldı. Testler geçti (Mac); 240 epoch'luk koşu denenmedi.
- **Sırada:** kullanıcı Windows'ta başlatır (`docs/windows_long_budget_runbook.md`, ~1,5 gün), bu sırada rapor yazımı.

### Hafta 4 — 2026-12-27 · Windows zinciri tamamlandı (ALL DONE)

- 9. adım `asama-b-20-seed` 12-27 21:13'te `rc=0` bitti (44,18 sa; commit/push `470b078`): Aşama B 480/480,
  son raporlama `results/stage_b/rel-f1/report_final.md` + `summary_final.json`. Uyarı yok; `ALL DONE — hepsi başarılı`.
- Not: Aşama B'de `dirty: true` taşıyan 31 JSON Hafta 3 Colab driver-position sonuçları (`cf8ed0a`); Windows'ta yazılanlarda yok.
- Kalan: sonuçların MacBook'ta incelenmesi. Ayrıntı: `docs/windows_final_report.md`.

### Hafta 4 — 2026-12-26 · Windows zinciri: ana adımlar bitti

- 1–8. adımlar `rc=0` (commit `af41705`): yapı deneyi 225/225 koşu (rel-f1 150, outcome 50, adverse 25), Aşama B
  seed 1–5 120/120, analiz `results/structure/report.md`. Uyarı/geçersiz sonuç yok. Ayrıntı: `docs/windows_final_report.md`.
- 9. adım (Aşama B seed 6–20) 12-26 01:02'de başladı, sürüyor (355/480 @ 20:46).

### Hafta 4 — 2026-12-23 · Windows zinciri ilk denemede düştü: GPU bellek tavanı çağrısı düzeltildi

- 22:17'de başlatılan zincirin ilk ölçüm koşuları (`driver-top3` v0/full) eğitim başlamadan `ValueError` ile düştü:
  `set_per_process_memory_fraction(..., device)` numarasız `torch.device("cuda")` kabul etmiyor. Sonuç dosyası yazılmadı.
- Düzeltme (kullanıcı onayıyla, Windows'ta): `scripts/run_structure.py:187` ve `scripts/stage_b.py:224`'te `device` →
  `torch.cuda.current_device()`. Seed/hiperparametre/config değişmedi. `max_memory_*`/`reset_peak_memory_stats`
  numarasız cihazı kabul ediyor (RX 9060 XT'de denendi). Ön kontrol bunu yakalamıyordu (tavanı cihazsız deniyor).

### Hafta 4 — 2026-12-23 · Yapı deneyi: ana hipotezin ilk testi (kod + ön-kayıt + tek komutluk Windows zinciri)

- **Kapsam kararı (kullanıcı):** teslime ~2 hafta var. rel-f1 + rel-trial (study-outcome, study-adverse) ile ana hipotez
  test edilecek. RelGT, diğer veri setleri ve ER çözücü gelecek çalışma. Koşular Windows'ta, tek seferde.
- **Ön-kayıt:** `docs/structure_protocol.md`. Kollar: `v0`, `filter`, `atomic`, `cl`, `full`. Birincil karşılaştırma
  `full − v0`. Config'ler kilitli (`configs/structure/*.yaml`).
- **Kod:** atomic route'lar (`rewiring/atomic_routes.py`, RelGNN'in rota kataloğu), `StructuralOptimizer`'a rota
  mesajları ve bellek kırpma, sürücü (`scripts/run_structure.py`: GPU tavanı, akıl sağlığı denetimi, süre sınırı, ölçüm
  modu), analiz (`scripts/analyse_structure.py`), zincir (`scripts/run_chain.py`, `windows_run_all.bat`).
- **Bulunan hata:** 17 Aralık'ın bellek kırpması kenarı olmayan tiplerin kök terimini düşürüyordu; düzeltildi. Bu kodla
  üretilmiş sonuç yok (`docs/memory_efficient_forward.md`).
- **Not:** legacy sampler'ında 1 Aralık'ta düzeltilen yön hatası duruyor (`legacy/experiments/temporal_sampler.py:89`).
  Legacy'nin H1 reddi raporda kanıt olarak kullanılmayacak. Legacy'ye dokunulmadı.
- Doğrulama: 209 test; rel-f1 smoke'unda 5 kol × 2 görev uçtan uca (CPU; karara girmez). Gerçek batch'te `full` kolunun
  sakladığı bellek 0,62 GB. **Denenmedi:** GPU'da koşu ve rel-trial verisi; zincirin ilk adımı ikisini de ölçer.
- **Windows ajanı talimatı:** `docs/windows_final_agent_runbook.md`; izleme için salt okunur `scripts/chain_status.py`.
- **Sırada:** kullanıcı zinciri Windows'ta başlatır (`docs/windows_final_runbook.md`), bu sırada rapor metni yazılır.
- **Açık uç:** study-adverse ~32 sa; kesin süre ilk yarım saatteki ölçümden çıkar.

### Hafta 3 — 2026-12-17 (2) · Aşama B tekrar Windows'a: bellek düzeltmesi

- Colab uzun oturum tutmuyor, bağlantı kopunca zincir durdu. Bu arada A100'de 31 driver-position koşusu bitti
  (sağlık denetimi temiz), Drive'dan alınıp depoya kondu. position 35/40.
- Windows donmasının nedeni: kenar eklenen kollar ~7,9 GB GPU belleği istiyor, kart 8 GB. Hesabı değiştirmeyen düzeltme:
  katman kırpma + encoder checkpoint'i (`src/rewiring/backbones/memory_efficient.py`, `docs/memory_efficient_forward.md`).
  Saklanan aktivasyon 7,86 → 0,24 GB (gerçek rel-f1 batch'i). CPU'da çıktı birebir, gradyan farkı ≤9e-8 bağıl
  (`tests/test_memory_efficient.py`, 14 test). Ayrıca GPU bellek tavanı (%85): aşılırsa koşu düşer, makine donmaz.
- Windows talimatı §9. Kalan: position seed 5'in 5 kolu → rel-trial V0 → son raporlama.
- Not: Colab sonuçlarında `meta.git.dirty = true`. Neden: zincir izlenen `results/stage_b_v0_chain.log`'a yazıyor.
  Kod commit'i `9e5a147`, sürücü değişmemişti.
- Açık uç: seed 1 ve seed 5'te kollar iki makineye bölündü (Windows ROCm / A100). Hesap aynı, fark yalnızca
  deterministik olmayan GPU toplamları; raporda makine-seed eşlemesi verilecek.

### Hafta 3 — 2026-12-17 · Aşama B zinciri Colab'a taşındı

- Windows makinesi §8 zincirinde sürekli donuyor (uzaktan erişim kayboluyor). Zincir Colab'a taşındı:
  `colab/stage_b_colab.ipynb` + `colab/run_chain.sh`, talimat `docs/colab_stage_b_runbook.md`. Sürücü, config ve
  seçim dosyaları aynı; sonuçlar Drive'a eşitlenir, oturum düşerse aynı hücrelerle devam edilir.
- `stage_b.py` ve `run_baseline.py` sonuç JSON'una `meta.device_name` (GPU adı) yazıyor (donanım karşılaştırması için).
- Açık uç: driver-position seed 1'in 4 kolu Windows'ta koştu, kalan 4 kolu Colab'da koşacak (karışık donanım çifti).
  4 Windows sonucu ayrılıp seed 1 Colab'da baştan mı koşulacak, karar bekliyor.
- Açık uç: Colab compute unit bütçesi ilk koşu süresine göre hesaplanacak.

### Hafta 3 — 2026-12-16 · Hafta 4 ara raporu (ders teslimi)

- `paper/progress_report/{main.tex,refs.bib,main.pdf}`: 4 sayfa ve kaynakça, İngilizce. İçerik: araştırma sorusu,
  20 kaynaklı ilgili çalışma, sistem kurulumu, V0 yeniden üretimi (dnf 0.728 ± 0.014 / yayınlanan 0.726; position
  MAE 4.055 ± 0.101 / 4.022; top3 0.792 / 0.755), Cheng & Luo koşuları, kendi yöntemimizin ilk ölçümleri (legacy ER,
  ER tanısı, D0, S1 Aşama A, Aşama B sürüyor), Hafta 5–8 planı, riskler ve fallback.
- Derleme: `cd paper/progress_report && tectonic main.tex`.
- Takvim: dönem 2026-12-27'de bitiyor. Final teslim ve sunum takvimi ayrıca konuşulacak.

### Hafta 3 — 2026-12-16 (2) · Aşama B bozuk sonuç: karantina + koruma + bellek sondası (Mac)

- `driver-position/rest+joint/seed1.json` (test nmae 9,35e27, GPU bellek taşması) `results/stage_b/rel-f1/_invalid/`'e
  taşındı; orkestra yeniden başlatınca baştan koşar.
- Sürücüye akıl sağlığı denetimi (`rewiring.eval.run_sanity`; eşik `configs/stage_b/rel-f1.yaml` `sanity`):
  bozuk sonuç asıl yola yazılmaz, çıkış 3. Testler 166/166.
- Geriye dönük tarama: pilot, V0 ve Aşama B'nin diğer 84 sonucu temiz; pilot sonuçları bu sorundan etkilenmemiş.
- Bellek sondası: joint, own'dan büyük alt graf örneklemiyor; enjeksiyon her kolda batch'i ~7,5× büyütüyor.
  Ayrıntı: `docs/windows_stage_b_v0_report.md` "Mac incelemesi".
- Sürücü ayrıca epoch başına GPU tepe belleğini kaydediyor (`gpu_mem`) ve val 3 epoch aynı kalırsa eğitimi hemen
  kesiyor. Windows yeniden başlatma talimatı: `docs/windows_stage_b_v0_runbook.md` §8.
- Açık uç: Windows'ta driver-position'ın kalan 36 koşusu, rel-trial V0 ve son raporlama (§8 zinciri).

### Hafta 3 — 2026-12-15/16 · V0 ana koşuları + Aşama B (Windows, zincir DURDURULDU)

- Hazırlık: testler 141/141. GPU kontrol koşusu (driver-position rest+own seed 1) 6/6 ölçütü geçti (937 sn eğitim).
  Zincir 2026-12-15 23:31:51'de başladı (ilk deneme Ctrl+C ile kesildi, sonuç kaybı yok).
- rel-f1 V0 tamam (3 görev × 5 seed, hepsi rc=0, ölçütler ✅).
- Aşama B ara aşama **eksik**: top3 40/40, dnf 40/40, position 5/40. driver-position rest+joint seed 1 GPU belleğini
  aştı (8,1 GB sistem RAM'ine taştı), 11 saat sürdü, test nmae 9,35e27 ile **geçersiz** sonuç yazdı. Zincir 2026-12-16
  ~19:22'de durduruldu; joint kolları ve bu dosya için karar MacBook'ta. rel-trial V0 ve son raporlama koşulmadı.
  Ayrıntı: `docs/windows_stage_b_v0_report.md`.

### Hafta 3 — 2026-12-15 (2) · Cheng & Luo baseline kodu (Mac; config taslak)

- Aşama B Windows'ta koşarken sonraki iş olarak başlatıldı. Aşama B'nin sonucundan bağımsız: hangi sonuç çıkarsa
  çıksın makalede baseline olarak gerekiyor.
- Yazılanlar:
  - `filtering/gates.py`: Hard-Concrete L0, VIB, adım bazlı sıcaklık azaltımı.
  - `rewiring/templates.py`: knn, two_hop, behavioral ve temporal şablonları (C&L ile birebir), FK alanları,
    sızıntı denetimli transform.
  - `backbones/structural_optimizer.py`: V0 gövdesi + kapılar + şablon mesajları.
  - `scripts/run_cheng_luo.py`: süreç izolasyonu, eşik seçimi, V0'a karşı seed eşleştirmeli `--analyse`.
  - `configs/cheng_luo/{rel-f1,rel-trial}.yaml`: `status: draft`; sürücü kilitlenmemiş config'i koşmaz.
- Yayınlanan koddan farklar (V0 gövdesi, eşit bütçe, adım bazlı azaltım, regresyon uyarlaması):
  `docs/cheng_luo_baseline.md` §2.
- Testler: `tests/test_cheng_luo.py` 17 test. Bunlardan biri, kapılar ve şablonlar kapalıyken modelin V0 ile aynı
  çıktıyı verdiğini aynı ağırlıklarla doğruluyor. Toplam 158/158.
- Smoke (Mac CPU, karara girmez): rel-f1 top3 ve position, `cl` ve `cl_filter_only` kolları uçtan uca koştu.
  rel-f1'de 140 şablon var. Şablonlu kol adım başına ~3× maliyetli; en büyük pay two_hop kenarlarında (256
  tohumda 5,2M kenar).

**Açık uçlar (kullanıcı kararı, kilitlemeden önce):** `docs/cheng_luo_baseline.md` §5:
- kollar (yalnızca `cl` mi, ablasyonlar da mı);
- veri setleri;
- weight_decay;
- şablon conv aggr;
- C&L varsayılanları;
- seed sayısı.

Kararlar kapanınca config kilitlenir ve Windows talimatı yazılır.

### Hafta 3 — 2026-12-15 · Config'lerin yeniden sabitlenmesi (sampler-fix pilotu)

- `configs/rel-f1/{driver-top3,driver-dnf,driver-position}.yaml` yeni pilotla güncellendi. `configs/rel-trial/{study-outcome,study-adverse}.yaml`
  eklendi. Hepsinde `pilot_sampler: fixed` var; Aşama B koruması geçiyor. Testler 141/141.
- Epoch = §11 `best_by_mean` (1-SE değeri parantezde): top3 4 (3), dnf 13 (13), position 24 (18), study-outcome 10 (8),
  study-adverse 83 (49).
- Eski config'e göre değişenler: top3 fanout 32→64, channels 64→128, aggr sum→mean. dnf'de değişiklik yok. position
  fanout 32→64, channels 256→128, aggr sum→mean, temporal last→uniform.
- Windows talimatı: `docs/windows_stage_b_v0_runbook.md`. Önce GPU'da tek kontrol koşusu yapılır (driver-position
  rest+own seed 1, boş kenar tipi). Sonra tek zincir: rel-f1 V0 → Aşama B ara aşama (5 seed, 120 koşu) → rel-trial V0 →
  Aşama B son raporlama (`--final`, seed 6–20). Tahmini süre ~1–1,5 gün; adım bittikçe commit.

### Hafta 3 — 2026-12-03/14 · Sampler-fix pilotu (Windows, zincir tamamlandı)

- rel-f1/driver-top3: rc=0, 12-03 14:57 → 21:34 (≈ 6,6 sa).
- rel-f1/driver-dnf: rc=0, 12-03 21:34 → 12-05 03:46 (≈ 30,2 sa).
- rel-f1/driver-position: rc=0, 12-05 03:46 → 12-06 03:56 (≈ 20,3 sa fiili; arada kullanıcı duraklatması).
- rel-trial/study-outcome: rc=0, 12-06 03:56 → 12-07 22:13 (≈ 42,3 sa).
- rel-trial/study-adverse: rc=0, 12-07 22:13 → 12-14 22:04 (≈ 128,7 sa fiili; üç elektrik kesintisi ve bir Windows
  Update yeniden başlatması, yarıda kalan dört koşu baştan koşuldu). Zincir bitti: 5/5 görev rc=0.
- Sırada: sonuçların MacBook'ta incelenmesi ve config'lerin sabitlenmesi.
- Hazırlık: eski rel-trial sonuçları `results/pilot_failed_sampler/rel-trial/`'a taşındı (`7ce9e0c`); testler 141/141
  (`pyamg` venv'e kuruldu). Rapor: `docs/windows_sfix_pilot_report.md`.

### Hafta 3 — 2026-12-02 · Aşama B kodu (seçim + 8 kollu GNN + analiz)

**Yapılan**
- Sampler'a tohum başına kenar ekleme (`inject`): seçilen düğüm 1. adım düğümü olur, `(T, s1_to_drivers, drivers)`
  ve tersiyle bağlanır, 2. adımda tohum zamanı filtresiyle genişletilir. Zaten örneklenmiş düğüm yeniden eklenmez.
- `scripts/stage_b_select.py`: S1/S1b scorer'ları aynı seed'lerle yeniden eğitilir, holdout loss'u Aşama A ile
  karşılaştırılır (tutmazsa GNN başlamaz). Kalan/val/test için 6 kolun seçimi `results/stage_b/rel-f1/selections/`'a
  yazılır; scorer ağırlıkları da saklanır.
- `scripts/stage_b.py`: (görev, kol, seed) başına ayrı süreç, V0 ile aynı eğitim/model seçimi; `--analyse` Δ_sel,
  Δ_add, Δ_full, kararlar ve birleşik sonuç; `--final` 20 seed + Wilcoxon. Korumalar: GNN config'inde
  `pilot_sampler: fixed` yoksa ve seçim doğrulanmamışsa koşmaz (çıkış 5).
- Ön-kayda Ek 2 (ölçümden önce): uygulama ayrıntıları (rng akışları, kenar tipleri, ekleme anı, MAE, korumalar).
- Testler: `tests/test_stage_b.py` (yön, 2. adım genişletme, tekrar yok, zaman filtresi, gelecek düğüm reddi,
  gelecekteki satırlar seçimi değiştirmez, ≤ m, istatistik/karar kuralları). Toplam 141 test geçiyor.
- Not: RelBench rel-f1 veritabanı 2009-11'de bitiyor, test örnekleri 2010–2016; position test sürücülerinin ~%43'ünün
  geçmişi yok (aday da yok). Bütün kollarda aynı.
- Not: Mac MPS'te boş eklenen kenar tipinde backward iç hata veriyor; smoke config `device: cpu` kullanır.

**Sırada**
- ~~Seçimlerin tam koşusu~~ yapıldı (Mac, 12 dk): 8 scorer'ın holdout loss'u ve en iyi epoch'u Aşama A ile birebir
  aynı (`guard_ok=true`). `results/stage_b/rel-f1/selections/` (1.6 MB). Örnek başına ortalama seçim kalan/val'de
  9.4–9.7, test'te 5.7–7.2 (test'te adaysız örnek oranı top3 %28, dnf %29, position %43).
- Windows pilotları bitince `configs/rel-f1/<görev>.yaml` yeniden sabitlenir (+ `pilot_sampler: fixed`) → Aşama B
  Windows talimatı (önce smoke, ROCm'da boş kenar tipi kontrolü).

### Hafta 3 — 2026-12-01 · Windows talimatı: sampler-fix pilot yeniden koşusu

**Yapılan**
- `docs/windows_sfix_pilot_runbook.md`: rel-f1 (top3, dnf, position) + rel-trial (study-outcome, study-adverse)
  pilotları tek zincirde, eski config'lerle, çıktı yine `results/pilot/`. Ajan her görev bitince commit atar; zincir sürer.
- Tahmini toplam 5–7 gün.
- Geçersiz eski sonuçlar yeniden adlandırıldı (kullanıcı kararı), başlarına `README.md` açıklaması eklendi:
  `results/pilot/` → `results/pilot_failed_sampler/`, `results/v0/` → `results/v0_failed_sampler/`,
  `results/_preds/rel-f1/` → `results/_preds_failed_sampler/rel-f1/`. Windows'taki commit'lenmemiş eski rel-trial
  sonuçları da ajan tarafından `results/pilot_failed_sampler/rel-trial/`'a taşınır (yoksa yeni koşu onları atlardı).

**Sonra (MacBook)**
- Pilot sonuçlarıyla `configs/rel-f1/<görev>.yaml` yeniden sabitlenir → V0 için ayrı Windows talimatı → Aşama B.

### Hafta 3 — 2026-12-01 · S1b Aşama A sonucu (rel-f1) — own ve joint kural 2 (başarısız)

**Yapılan**
- Ön-kayıt `docs/s1b_scorer_protocol.md`, kod `dfee7ab`. Aday = doğrudan komşular ∪ 2 adım (medyan aday:
  top3 420, dnf 226, position 205). Sonuç: `results/diagnostic/s1b/{report.md,summary.json,log.txt}` (~9 dk).

**Sonuç** (G = probe metriği, seçim − rastgele, %95 CI)
- top3: own −0.028 [−0.064, +0.020], joint +0.013 [−0.031, +0.056].
- dnf: own −0.011 [−0.028, +0.002], joint −0.006 [−0.038, +0.019].
- position: own −0.005 [−0.036, +0.024], joint −0.037 [−0.071, −0.009] (rastgeleden kötü).
- Birleşik (S1 §7): own → 2, joint → 2. Basit kurallar da rastgeleden iyi değil; `all` dnf/position'da kötü.
- Ön-kayda göre S1b kolları Aşama B'de sonuçtan bağımsız koşulur (Ek 1a).

**Açık uçlar**
- Aşama B kodu: scorer'lar S1/S1b'de diske kaydedilmedi → aynı seed'lerle yeniden eğitilip kayıtlı holdout
  loss'larla eşitliği doğrulanacak, sonra kalan/val/test seçimleri dosyaya yazılacak.

### Hafta 3 — 2026-12-01 · S1b ön-kaydı + Aşama B Ek 1 (ölçümden önce)

**Yapılan**
- `docs/s1b_scorer_protocol.md` + `configs/diagnostic/s1b.yaml`: aday kümesi = doğrudan komşular (hub üzerinden
  bağlı gerçek düğümler) ∪ 2 adım; 3 ek çift özniteliği; geri kalan her şey S1 ile aynı.
- `docs/stage_b_protocol.md` Ek 1: S1b kolları (own_b, joint_b, random_b) S1b sonucundan bağımsız koşulur;
  Bonferroni k=12. Son raporlama 20 seed, t-test + Wilcoxon (ikisi de anlamlı olmalı); ara aşama 5 seed t-test.

**Açık uçlar**
- S1b kodu (aday kümesi seçeneği + ek öznitelikler) ve Aşama B kodu yazılmadı.

### Hafta 3 — 2026-12-01 · Aşama B ön-kaydı (ölçümden önce) + kullanıcı kararları

**Yapılan**
- `docs/stage_b_protocol.md` + `configs/stage_b/rel-f1.yaml`: rel-f1, 5 kol (full, rest, rest+own, rest+joint,
  rest+random), seed 1–5, eşleştirilmiş t-test + Bonferroni (k=6, p<0.01). Kenarlar örnek başına, sampler'da
  tohum alt-grafına eklenir. Aşama A kural 2 vermişti; Aşama B kullanıcı kararıyla (sonuç görüldükten sonra).

**Kullanıcı kararları (2026-12-01)**
- Eski sampler'la üretilen bütün GNN sonuçları (rel-f1 pilot + V0, rel-trial pilotları) yeniden koşulacak
  (Windows ajanına verilecek). Aşama B, yeniden koşulan rel-f1 pilotunun config değerleriyle başlar.
- rel-stack: kendine referans veren FK'lar da hub/bridge sayımına girer (≥2 FK kuralı); bütün görevler koşulur.

**Açık uçlar**
- Aşama B kodu (kenar seçimi dosyası, sampler'da örnek başına enjeksiyon, sürücü) yazılmadı.
- Hub-aracılı çiftler aday kümesine alınsın mı (yeni Aşama A gerektirir) — kullanıcı kararı.

### Hafta 3 — 2026-12-01 · Sampler yön hatası düzeltildi (PyG ile birebir)

**Yapılan**
- `TemporalHeteroLoader` kenarları tohumdan dışarı doğru saklıyordu; 2 katmanlı modellerde 2-hop bilgisi
  (rel-f1: races, constructors) tohuma ulaşmıyordu → bugüne kadarki tüm GNN koşuları fiilen 1-hop.
- Düzeltme: CSC komşuluk, kenar yeni düğüm -> frontier (PyG NeighborLoader yönü).
- Doğrulama: gerçek PyG (pyg-lib) ile sentetik grafta düğüm+kenar kümeleri birebir eşit (uniform `[-1,-1]` ve
  last `[2,2]`). Yeni test `tests/test_sampler_direction.py` (eski kodda 3/3 başarısız).
- V0 rel-f1/driver-top3, 3 seed: eski 0.8134 ± 0.0010, yeni 0.8080 ± 0.0154 test ROC-AUC (gürültü içinde).
  Ayrıntı: `results/diagnostic/sampler_fix/README.md`.

**Açık uçlar**
- Eski sampler'la üretilen GNN sonuçları (V0 rel-f1, rel-trial study-outcome/study-adverse pilotları) yeniden
  koşulmalı; hangilerinin koşulacağı kullanıcı kararı.
- Hub-aracılı çiftlerin aday kümesine girmesi, rel-stack kuralları, Aşama B ön-kaydı bekliyor.

### Hafta 3 — 2026-11-26 · S1 edge scorer Aşama A (rel-f1) — ön-kayıt kural 2: scorer başarısız

**Yapılan**
- Kullanıcı kararlarıyla yeni kurulum (ön-kayıt `docs/s1_scorer_protocol.md`, ölçümden önce commit `63b49ea`):
  - Scorer train'in zamanca en erken %30'uyla eğitilir; görev ufku kadar boşluk; kalan kısım scorer'ı görmez.
  - Kenarlar yalnızca gerçek düğümler arasında (drivers, constructors, races, circuits); hub/bridge tabloları aday değil.
  - Scorer girdisi yapı + davranış + içerik (text embedding dahil), 18 öznitelik; görev başına ve ortak; görevler arası transfer.
- Kod/testler `1a2fa20` (5 test). Sonuç: `results/diagnostic/s1/{report.md,summary.json,log.txt}` (~9 dk koşu).

**Sonuç**
- Birleşik (ön-kayıt §7): `own` → kural 2, `joint` → kural 2 (scorer başarısız, bu kurulumla).
- Scorer hiçbir görevde rastgele seçimden güvenilir biçimde iyi değil; tek istisna joint/top3 +0.051 [+0.003, +0.117].
  dnf'de own scorer rastgeleden kötü (−0.053).
- Basit kurallar da artık işe yaramıyor: walks_high top3 +0.020, dnf −0.010, position +0.022 (hepsi CI 0'ı kapsıyor).
- Komşu bilgisinin kendisi az şey katıyor: random − base top3 −0.012, dnf +0.027, position +0.028.
- D0'dan farkın ana nedeni: base artık sürücünün kendi geçmiş özetini (sonuç/sıralama ortalamaları) içeriyor
  (dnf base 0.750; D0'da 0.604). D0'daki büyük kazançların bir kısmı base'te eksik olan bilginin komşulardan gelmesiydi.
- Scorer'lar çok erken durdu (position en iyi epoch 2–5); öğrenme eğrisi düz → dilimde öğrenilecek seçim sinyali zayıf.
- top3 probe'u fit'te ~0.999: küçük veride ezber (bilinen sınır).

**Açık uçlar (kullanıcı kararı)**
- Aşama B (GNN) ön-kayıt kuralıyla tetiklenmedi.

### Hafta 3 — 2026-11-26 · D0 tanısı sonucu (rel-f1 + rel-stack) + Cheng & Luo driver-top3

**Yapılan**
- D0 koşuldu (Mac): rel-f1 ~13 dk (tüm train örnekleri), rel-stack ~10 dk (görev başına 8000 örnek, ~31 ms/örnek).
  - Raporlar: `results/diagnostic/d0/{rel-f1,rel-stack}/report.md`, birleşik: `results/diagnostic/d0/report.md`.
- **Birleşik sonuç: kural 3 (karışık, kullanıcıyla yorumlanır).**
  - rel-f1: 3 uyumlu, 2 çelişkili (dnf k=3, position k=3), 1 belirsiz.
  - rel-stack: 4/4 belirsiz.
- Bulgular:
  - **rel-f1 k=3'te çok-yollu adaylar görev için güçlü biçimde faydalı:** walks_high görev kazancı top3 +0.16,
    dnf +0.15 AUROC, position +0.21 ρ (CI'lar 0'ın üstünde); ppr_high benzer. Proxy90 aynı kurallarda
    **negatif**: "gelecek aktivite sayısı" katılımı ölçüyor, görevler ise sonucu (dnf, sıralama).
  - rel-f1 k=2: rastgele komşular bile base'e göre kazanç getiriyor (dnf +0.10, position +0.11). Seçim
    kuralları ek fark yaratmıyor.
  - rel-stack: komşu bilgisi base'in (geçmiş aktivite) üstüne hiçbir şey katmıyor. Medyan aday sayısı
    user-badge'de 0, user-engagement'ta 7/19. Proxy ile görev neredeyse aynı şey (ρ 0.67 / 0.91), yani orada
    "uyum" bilgi vermiyor.
  - Overfit göstergesi: probe fit metriği eval'den belirgin yüksek (ör. dnf k=3 random fit 0.92 / eval 0.60).
    Kazançlar ise random kontrolüne karşı ve zamansal holdout'ta ölçüldü.
- Cheng & Luo, kendi eğitimimiz (varsayılan ayar, seed 42, tek koşu):
  - driver-top3 test AUROC **0.822**. Val en iyisi 0.792, 50 epoch 52 dk.
  - Bizim RelBench V0: 0.823 ± 0.005. Yayınlanan ağırlıklar: 0.903.
  - driver-dnf test AUROC **0.727**. Val en iyisi 0.713, 50 epoch ~2,9 sa. RelBench V0: 0.7245 ± 0.025.
    Yayınlanan ağırlıklar: 0.804.
  - Sonuç: varsayılan ayarla tek seed'de Cheng & Luo, V0'ın üstüne çıkmadı; yayınlananla fark büyük
    (muhtemelen ayar araması). Kesin kıyas için eşit bütçeli 5 seed gerekir.
  - Test etiketleri HF snapshot'ıyla birebir aynı (iki görevde de doğrulandı).

**Sıradaki (kullanıcı kararı)**
- Proxy zayıf halka. Seçenek: şemadan kuralla türetilen, sayım yerine **gelecek satırların sayısal
  değerlerini** hedefleyen bir proxy (ör. u'nun gelecekteki çocuk satırlarının sütun ortalamaları).
  Yeni ön-kayıtlı tanı (D0b) gerekir.
- "k=3 walks_high" tek başına görevden bağımsız bir kural adayı (seçenek A'nın ER yerine walk-count'lu hâli).
  rel-f1'de güçlü, rel-stack'te nötr.

### Hafta 3 — 2026-11-26 · D0 tanısı ön-kaydı (ölçümden önce) + Cheng & Luo rel-f1 koşusu başladı

**Yapılan**
- D0 ön-kaydı: `docs/d0_diagnostic_protocol.md`, `configs/diagnostic/d0.yaml`. Soru: proxy target görev faydasını
  yakalıyor mu, hangi ölçütler faydalı komşu seçiyor. §4: overfit önlemleri.
- Cheng & Luo kodu `external/` altında (gitignore) ayrı bir venv ile kuruldu. Torch 2.7.1 CPU, sürümler
  repo'dakilerle aynı.
- Yayınlanan ağırlıklar, resmi test label'larıyla skorlandı (`scripts/cheng_luo/score_test.py`). HF snapshot'ın
  test label'ları bizim RelBench'imizle birebir aynı.
  - driver-top3 AUROC **0.9033**, driver-dnf **0.8041**.
- Kendi eğitimimiz (varsayılan ayarlar, seed 42, CPU tek thread) koşuyor:
  `scripts/cheng_luo/run_repro_f1.sh`.

### Hafta 3 — 2026-11-26 · Karar: Cheng & Luo baseline, katkı yönü D; Cheng & Luo kodu incelendi

**Yapılan**
- Kullanıcı kararı:
  - Cheng & Luo (ICML 2026) **baseline**.
  - Katkı yönü **D**: görevden bağımsız, self-supervised edge scorer.
  - Data leakage olmaması şart.
- Cheng & Luo kodu incelendi (`docs/rewiring_criterion_literature.md` §9.1):
  - Yalnızca binary classification (13 görev).
  - Template kenarları causal sampled subgraph içinde kuruluyor.
  - Gate template başına (kenar başına değil).
  - Leakage hijyeni örnek alınacak düzeyde.
- D için leakage kuralları yazıldı (§9.2): zaman < t, proxy penceresi ≤ val_timestamp, task label'ı yok,
  held-out setler, otomatik perturbation testleri.

**Sıradaki**
- Cheng & Luo'yu bizim kurulumda rel-f1 driver-top3/driver-dnf'de koşturma: veri snapshot eşleşmesi + eşit bütçe
  protokolü.
- D tanı testinin ön-kaydı:
  - ölçütler: PPR, common neighbors, feature similarity, zaman farkı, path type, ER;
  - proxy target tanımı;
  - held-out setlerin sabitlenmesi.

**Açık uçlar**
- Regression ve recommendation görevleri için Cheng & Luo kodu yok. Uyarlama "bizim uyarlamamız" olarak
  raporlanacak.
- Plan şemasında Faz 2'nin L0/VIB/şablon maddeleri: katkı değil, baseline (Cheng & Luo).

### Hafta 3 — 2026-11-26 · Kenar ekleme ölçütü literatür taraması (ER sonrası)

**Yapılan**
- ER tanı sonucunun ardından (ER tek başına ölçüt olamaz), görevden bağımsız kenar ekleme ölçütü için literatür
  taraması: `docs/rewiring_criterion_literature.md`.
- Bulgular:
  - Yapısal rewiring'in (ER, FoSR, eğrilik, DIGL) gerçek düğüm görevlerindeki kaydı zayıf (Tortorella & Micheli
    2025; Saber & Salehi-Abari 2025). Bu, M2 ile aynı yönde.
  - Cheng & Luo (ICML 2026): şablon faydası görev ailesine bağlı.
  - **Planın 1. bileşeni (L0 + VIB + dört şablon + g_k) Cheng & Luo'da birebir var.** Katkı değil, baseline olur.
  - RDB'de görevden bağımsız, öğrenilen bir kenar seçici bulunamadı. GraphGLOW ve SUBLIME genel graflarda var.
    Bu bir boşluk.
- Seçenekler A–E ve öneri (D: sabit girdiler + etiketsiz vekil hedef, veritabanları arası transfer; önce M2
  altyapısıyla ucuz tanı) dokümanın §6'sında.

**Sıradaki**
- K0/K1 kararı kullanıcıyla (seçenek seçimi). D seçilirse: genişletilmiş tanının (§6 adım 1) ön-kaydı, test
  setlerinin (rel-avito, rel-amazon, rel-hm) tanıdan önce ayrılması.

**Açık uçlar**
- Cheng & Luo tabloları özetten okundu. Baseline yapılmadan önce kod (`cy623/Structural_Optimizer_RDL`) ve
  sayılar doğrulanacak.
- Plan şemasındaki Faz 2 maddeleri (L0/VIB/şablon kapıları) karar sonrası yeniden etiketlenecek
  (katkı → baseline).

### Hafta 3 — 2026-11-26 · ER tanı deneyi: rel-stack sonucu + birleşik karar (§4)

**Yapılan**
- rel-stack koşuldu (Mac, 2026-11-25 15:42 → 11-26 03:52; kapak kapalıyken uyku nedeniyle ~4,5 sa durakladı,
  veri kaybı yok; büyük bileşende AMG-CG ~5,6 sn/çift). Rapor: `results/diagnostic/er/rel-stack/report.md`,
  birleşik tablo: `results/diagnostic/er/report.md`.
  - **M1:** ρ(R, 1/d_u+1/d_v) = 0,833 (k=2), 0,746 (k=3) → "R ≈ derece" **değil** (eşik 0,90). ΔR_tot için
    0,25 / 0,29 (dereceden büyük ölçüde bağımsız).
  - **M2:** 8 karşılaştırmanın 8'i "ayırt edilemez". Nokta tahminleri: k=2'de 4/4 pozitif (+0,08…+0,14),
    k=3'te 4/4 negatif (−0,05…−0,18); hiçbir GA sıfırı dışlamıyor. rel-f1'deki işaret örüntüsüyle aynı yön.
  - **M3:** d=2'de çiftlerin %96 (k=2) / %93 (k=3)'ü sınır içinde, ama göreli aralık ≤ 0,10 koşuluyla birlikte
    uygun oran 0,48 / 0,20 → S3 tek başına yeterli değil. Hibritte yedek yönteme düşecek çift oranı tahmini
    ~%52 (k=2) / ~%80 (k=3). Rayleigh sınırları her çiftte tuttu.

**Birleşik kural (§4) uygulaması**
- Kural 1 ("daha alakasız" tutarlı): sağlanmadı — yalnızca rel-f1 k=3 driver-dnf.
- Kural 2 ("ayırt edilemez" + M1 "≈ derece"): rel-f1 için sağlanıyor; rel-stack'te M1 "≈ derece" değil.
- Kural 3 ("daha alakalı" tutarlı): sağlanmadı — iki veri setinde hiçbir karşılaştırmada "daha alakalı" çıkmadı.
- → **Kural 4 (karışık): otomatik karar yok, sonuç kullanıcıyla yorumlanır.**

**Açık uçlar**
- K0 (ölçüt) ve K1 (çözücü) kararı kullanıcıyla. Hiçbir sonuç "yüksek ER'yi bağla"yı desteklemiyor; M3 yerel
  çözümün tek başına yetmediğini gösteriyor.
- K3: hocaya "localized subgraph" ve "FAISS ANN" kapsamı sorulacak.

### Hafta 3 — 2026-11-25 · ER tanı deneyi (M1–M3): protokol + rel-f1 sonucu

**Yapılan**
- `docs/er_diagnostic_protocol.md` (ön-kayıt, ölçümden önce commit `21c9d5c`). Kod: `solvers/er_local.py`
  (bileşen başına kesin ER, Rayleigh iki taraflı sınırlar), `eval/er_diagnostic.py`, `scripts/er_diagnostic.py`,
  `configs/diagnostic/er.yaml`. Testler: `tests/test_er_local.py`, `tests/test_er_diagnostic.py` (15/15).
- rel-f1 koşuldu (Mac, 1 dk 40 sn): `results/diagnostic/er/rel-f1/report.md`.
  - **M1:** ρ(R, 1/d_u+1/d_v) = 0,997 (k=2), 0,966 (k=3) → "R ≈ derece" (eşik 0,90). ΔR_tot için 0,94 / 0,93.
  - **M2:** 12 karşılaştırmanın 10'u "ayırt edilemez". k=3 driver-dnf'de iki ölçütte de "yüksek ER daha alakasız"
    (Δ ≈ −0,15, GA üst sınırı ≈ 0). k=3'te Δ 6 durumun 5'inde negatif, k=2'de 6'nın 5'inde pozitif.
    Tablo kırılımı: k=3'te ER dilimleri büyük ölçüde tablo türünü ayırıyor (düşük ER → results/qualifying,
    yüksek ER → standings/constructor_*). k=2 adaylarının neredeyse tamamı races.
  - **M3:** d=2'de göreli aralık medyanı 4,5 (k=2) / 0,13 (k=3); d=3 %1 sınırını (740 düğüm) hemen her
    çiftte aşıyor → S3 rel-f1'de tek başına yeterli değil. Rayleigh sınırları her çiftte tuttu.

**Açık uçlar**
- ~~Birleşik karar rel-stack ölçülmeden verilmez~~ → rel-stack 2026-11-26'da ölçüldü (üstteki kayıt).

### Hafta 3–4 hazırlık — 2026-11-25 · ER çözücü literatür taraması + kapsam kararı

**Karar (kullanıcı)**
- Bütün veri setleri kapsamda (rel-stack dahil). Yalnızca koşu sırası farklı: bazıları önce, bazıları sonra.
- LCC sorunu için yön B: yerel/ölçeklenebilir çözücü, LCC kavramını ortadan kaldıracak.

**Yapılan**
- `docs/er_solver_literature.md`: ER'nin tanımı ve bizdeki kullanımı (skor `ΔR_tot = n·B²/(1+R)`, Black vd.
  Teorem 4.1). Büyük graf yöntemleri (JL sketch, yerel/yürüyüş tabanlı, landmark, biharmonik, Rayleigh sınırları).
  Bağlantısız graflar: k-hop adayları hep aynı bileşende, `0.0` ataması gereksiz. Hocanın önerisinin
  değerlendirmesi ve seçenekler S1–S4 (öneri: S1, JL sketch).

**Açık uçlar**
- K1 seçenek, K2 `n` / `n_c`, K3 hocaya "localized subgraph" ve "FAISS ANN"in kapsamı, K4 rel-f1 ön ölçümleri
  (`docs/er_solver_literature.md` §6).

### Hafta 2 — 2026-11-25 · site-success zamanlama kararı (§12b)

**Yapılan**
- `docs/pilot_protocol.md` §12b: site-success pilotu şimdi lokalde koşulmuyor. Önce lokal görevlerle hattın her adımı
  uçtan uca doğrulanacak, sonra site-success kiralık donanımda rel-amazon ve rel-hm ile birlikte koşulacak.
  Protokol değerleri değişmedi.

**Açık uçlar**
- Kiralık donanım seçimi ve zamanı (lokal doğrulama bittikten sonra).
- Sıradaki iş: rel-stack LCC kararı (Hafta 3–4 çözücü tasarımına girdi).

### Hafta 2 — 2026-11-24 · rel-trial bellek kapısı (§12a) + pilot talimatı

**Yapılan**
- `docs/pilot_protocol.md` §12a (ön-kayıt, rel-trial pilotundan önce): 8 ağır-köşe adayının hepsi sığdı, aday kümeleri
  değişmiyor (bs=1024 dahil). study-adverse study-outcome ile aynı grafı kullanıyor; koşu başına prob yine geçerli.
- Süre tahmini (probe adım süreleri × 100 epoch / 20.000 adım üst sınırı, erken durdurma yok): seed başına
  study-outcome ~12 dk, site-success ~80–120 dk → site-success pilotu lokalde ~8–9 gün.
- `docs/windows_trial_pilot_runbook.md`: study-outcome → study-adverse zinciri, bağımsız pencerede.

**Açık uçlar**
- site-success pilotunun nasıl koşulacağı (lokal ~8–9 gün / kiralık donanım / ön-kayıtlı bütçe eki): karar
  koşudan önce §12a'ya ek olarak yazılacak.

### Hafta 2 — 2026-11-24 · Korelasyon skorlaması vektörleştirildi + profil sonucu

**Profil sonucu (rel-hm ikinci koşu, `docs/windows_week2b_report.md`)**
- Aday madenciliği ve embedding darboğaz değil (rel-hm: `khop_candidates` 2 sn, embedding 10,5 dk swap'lı, kosinüs
  24 sn). Darboğaz iki adımda: (1) `corr_score` çift başına ~0,24 sn, 10 anchor'da 438 bin aday için ~29 sa;
  sebebi uygulama hatası. (2) ER: `er_factorize` 3 sa'te kapanmadı, RSS 6,4–7,6 GB'ta sabit, swap yok (çıkarım:
  SuperLU sıralama aşamasında); rel-trial'da `er_score` çift başına ~1 sn. ER yeniden koşulmuyor → Hafta 3–4 çözücü.
- Bekçi: en uzun heartbeat boşluğu 30,5 sn; swap işaretleri doğru aşamalarda.

**Yapılan**
- `corr_score`: sütun ortalaması ve std'si (tablo, sütun) başına bir kez hesaplanıyor (eskiden her kenar için tüm
  sütun taranıyordu), değerler dizi indeksleme ile okunuyor. `compute_type_correlations`: k-hop taraması tablo
  başına değil bir kez yapılıyor, `df.iloc` yerine sütun dizileri. Legacy döngülerinin birebir kopyası referans
  alınarak bit düzeyinde eşitlik testi (rel-f1, 30 anchor, >10 bin aday); legacy hybrid eşdeğerlik testi de geçiyor.
  96/96.

### Hafta 2 — 2026-11-24 · rel-hm skorlama profili, ikinci koşu (Windows)

**Yapılan**
- `scoring_v2.yaml` ile rel-hm profili `77c54a4`'te koşuldu (94/94 test). Rapor: `docs/windows_week2b_report.md`,
  çıktılar `results/profile/scoring_v2/`. 5 kabul ölçütünün hepsi ✅.
- semantic_topm: OOM yok, embedding 10,5 dk; `corr_score` 10 anchor'da aşama bütçesini aştı
  (`stopped_at_10_anchors`, tahmini toplam 29 sa). er_topm: `er_factorize` 180 dk'da kapanmadı (`job_timeout`).
- Bekçi süreci: en uzun heartbeat boşluğu 30,5 sn (er_factorize'da 353 heartbeat). Birçok aşama ⚠️ swap işaretli.

**Açık uçlar**
- Kullanıcı penceresinden yarım kalan bir deneme `semantic_topm.{jsonl,watch.jsonl}.1` olarak saklandı.
- rel-hm'de `corr_score` ve `er_factorize` maliyeti; yorum/karar Mac tarafında.

### Hafta 2 — 2026-11-24 · Raporda swap işareti

**Yapılan**
- Bekçi, aşama kapanınca `stage_watch` özetini yazıyor (bekçinin gördüğü tepe ve en düşük boş fiziksel RAM).
  Heartbeat'lere de `min_phys_avail_gb` eklendi. Rapor, boş fiziksel RAM'in `runtime.swap_warn_phys_gb` altına
  indiği aşamaları `⚠️ swap` diye işaretliyor: bu aşamaların süresi diski de ölçüyor. Koşu durmuyor (kullanıcı
  kararı; RAM+swap bekçisi aynen kaldı). Eşik 0,5 GB (kullanıcı kararı), `scoring_v2.yaml` ve dumanda; anahtar
  isteğe bağlı, ilk koşunun config'i ve raporu değişmedi.
- 94/94; Mac dumanı temiz.

### Hafta 2 — 2026-11-24 · Windows talimatı: rel-hm profili, ikinci koşu + "bağımsız pencere" kuralı

**Yapılan**
- `configs/profile/scoring_v2.yaml`: yalnızca rel-hm (iki filtre), çıktı `results/profile/scoring_v2/`. Diğer değerler
  `scoring.yaml` ile aynı. rel-trial dışarıda: iki işi de ilk koşuda kapandı ve bu değişiklikler sonuçlarını
  değiştirmiyor. En kötü durumda ~6 sa.
- `docs/windows_week2b_runbook.md`: koşuyu kullanıcı kendi açtığı bağımsız PowerShell penceresinde başlatıyor, ajan
  yalnızca okuyarak izliyor; yeni kabul ölçütü: heartbeat boşluğu ≤ 60 sn.
- Kök `CLAUDE.md`'ye kalıcı kural: uzun koşular her zaman bağımsız pencerede başlatılır.

**Haftanın kalanı**
- Windows koşusu sürerken: ER çözücü ve korelasyon skorlama darboğazı (Hafta 3–4 tasarımına girdi).

### Hafta 2 — 2026-11-24 · Heartbeat + RAM bekçisi ayrı süreçte

**Yapılan**
- Windows profilinde `er_factorize` sırasında heartbeat yoktu: rel-trial'da aşamanın ilk ~73 dk'sı, rel-hm'de 3 saatin
  tamamı. Neden: süreç içi örnekleyici thread, GIL'i bırakmayan `splu` çağrısında koşamıyor; aynı anda RAM bekçisi de
  kördü (gece Claude Code'un bellek korumasının koşuyu tam bu aşamada öldürmesiyle örtüşüyor).
- Yeni `rewiring.training.watchdog`: `StageProfiler` her işte ayrı bir bekçi süreci başlatıyor. Bekçi JSONL'ı yalnızca
  okuyup açık aşamayı izliyor, RSS'i ve boş RAM'i dışarıdan örnekliyor; heartbeat ve `ram_guard_exit` kayıtlarını
  `<filtre>.watch.jsonl`'a yazıyor (yazma çakışması olmasın diye ayrı dosya). RAM eşiği aşılırsa izlenen süreci
  öldürüyor (Windows'ta çıkış kodu 86). Süreç içi thread yalnızca aşama tepesi ve `progress`'in `MemoryError`
  bayrağı için kaldı.
- Orkestra `job_ram_guard`'ı bekçi kaydından da tanıyor; yarım iş yeniden koşarken `.watch.jsonl` da `.N` olarak
  saklanıyor. Rapor bekçi kayıtlarını birleştiriyor: açık aşama süresi + kapalı aşamalarda iki tepenin büyüğü.
  Eski Windows verisiyle üretilen rapor birebir aynı.
- Testler: GIL tutan aşamada (`sum(range(N))`; süreç içi thread 1,5 sn'de 75 yerine 5 tık atıyor) bekçi heartbeat
  yazıyor; ebeveyn ölünce bekçi çıkıyor; RAM bekçisi GIL tutan aşamada da süreci öldürüyor. 92/92; Mac dumanı temiz,
  geride yetim süreç kalmıyor.

**Açık uçlar**
- RAM bekçisi eşiği RAM+swap toplamına bakıyor; Windows'ta fiziksel boş RAM 0'a düştüğünde (swap > 20 GB) tetiklenmedi.
  Karar: durdurma yok, yalnızca raporda işaret (bkz. "Raporda swap işareti").

### Hafta 2 — 2026-11-24 · Embedding'ler sabit parçalarla (rel-hm/semantic_topm OOM düzeltmesi)

**Yapılan**
- `compute_initial_embeddings` encoder'ı artık her tabloda `embeddings.batch_rows` satırlık sabit parçalarla,
  veri seti boyutundan bağımsız koşturuyor (eski hâl: tüm `tf_dict` tek çağrı → rel-hm `transactions` için ≈23,3 GB
  tek tensör). Değer config'ten: `configs/profile/scoring.yaml` 65.536, duman 4.096; `prepare_context` /
  `inject_shortcuts` semantik filtrelerde değeri zorunlu ister.
- Gömme tamponu float64 → float32 (encoder'ın kendi tipi; rel-hm'de ≈4,3 → 2,1 GB); kosinüs float64'e yükseltilerek
  hesaplanıyor. Legacy eşdeğerlik testi (parçalı yol, `batch_rows=1000`) bit düzeyinde geçiyor; yeni test parçalı =
  tek çağrı. Aşama artık `progress` bildiriyor: aşama bütçesi ve RAM bekçisi embedding'e de uygulanıyor.
- 89/89 test; Mac dumanı (rel-f1) temiz.

**Haftanın kalanı**
- Örnekleyiciyi ayrı sürece taşımak (`er_factorize` sırasında heartbeat/RAM bekçisi kör), runbook'a "bağımsız
  PowerShell" kuralı, ardından Windows'ta yeniden koşu; koşu sürerken ER/korelasyon çözücü darboğazı.

### Hafta 2 — 2026-11-24 · rel-trial bellek ölçümü (Windows)

**Yapılan**
- `docs/windows_week2_runbook.md` §5, commit `a46bf42`. study_outcome ve site_success çıkış kodu 0; en ağır köşenin
  (bs {512, 1024} × fanout {128, 256} × channels {128, 256}) 8 adayının tamamı her iki görevde `feasible=True`
  (tepe GPU 0,88–3,91 / 8,54 GB). Çıktı kopyası `docs/windows_memprobe_rel-trial/`; rapor `docs/windows_week2_report.md`.

**Açık uçlar**
- Kapı kararı verilmedi (rel-trial pilotunda §6/§10'a göre). rel-hm/semantic_topm çökmesi ve rel-hm/er_topm'da
  `er_factorize` sırasında heartbeat yazılmaması raporda.

### Hafta 2 — 2026-11-24 · Skorlama profili (Windows)

**Yapılan**
- `docs/windows_week2_runbook.md` §4, commit `a46bf42`. Dört iş: rel-trial/semantic_topm `stopped_at_1000_anchors`,
  rel-trial/er_topm `stopped_at_10_anchors`, rel-hm/semantic_topm **`job_crash`**, rel-hm/er_topm `job_timeout`
  (`er_factorize` kapanmadı). Sonuçlar `results/profile/scoring/` (`report.md` dört bölüm).
- Kesinti: ilk koşu Claude Code'un bellek baskısı koruması tarafından rel-trial/er_topm'un `er_factorize` aşamasında
  durduruldu (yarım JSONL `er_topm.jsonl.1`, ilk orkestra log'u `orchestra.log.1`); bağımsız PowerShell penceresinde
  aynı komutla bir kez yeniden başlatıldı.

**Açık uçlar**
- rel-hm/semantic_topm çökmesi: `compute_initial_embeddings` (`shortcut_injection.py:198`) tüm tabloları tek
  çağrıda encode ediyor; `transactions` (15.187.287 satır) için `torch.cat` ≈ 23,3 GB CPU belleği istedi, 16 GB
  makinede `DefaultCPUAllocator: not enough memory`. Düzeltilmedi (kapsam dışı); ayrıntı `docs/windows_week2_report.md`.

### Hafta 2 — 2026-11-23 · Testlerde Windows kodlama düzeltmesi

**Yapılan**
- Windows'ta (cp1252) `test_report_shows_open_stage_and_budget_estimate` düşüyordu: test, UTF-8 yazılan raporu
  kodlama belirtmeden `read_text()` ile okuyordu (`≥` → `â‰¥`). `test_profile_scoring.py` ve `test_profiling.py`'deki
  iki `read_text()` çağrısına `encoding="utf-8"` eklendi; üretim kodu değişmedi. Windows'ta `PYTHONUTF8` olmadan 87/87.
- Kullanıcı onayıyla runbook'un "tests/'e dokunma" kuralının dışında yapıldı; ilk başlatılan profil koşusu
  (~2 dk, `load_db` sonrası) durdurulup bu commit üzerinden yeniden başlatıldı.

### Hafta 2 — 2026-11-23 · Windows talimatı: skorlama profili + rel-trial bellek ölçümü

**Yapılan**
- `docs/windows_week2_runbook.md`: (A) `scripts/profile_scoring.py` ile dört profil işi (zaman aşımı/bütçe/RAM
  bekçisi durmaları sonuç sayılır, yeniden koşulmaz); (B) rel-trial study-outcome ve site-success için bellek ölçümü.
  Kapı kararını Windows ajanı vermiyor. İki ayrı commit; ajan push yapmıyor.
- `configs/pilot_memprobe_v2.yaml`: rel-f1 ölçümüyle aynı ızgara (bs {512, 1024} × fanout {128, 256} × channels
  {128, 256}, seed 1, 2 adım), veri seti rel-trial (text_dim 50, max_text_len 100 — pilot_v2 ile aynı).

**Açık uçlar**
- Bellek sonucu gelince rel-trial bs aday kararı (gerekirse protokol §12'ye ek, pilot sonucu görülmeden).
- Profil sonucu gelince Hafta 3–4 çözücü tasarımı.

### Hafta 2 — 2026-11-23 · Skorlama profili betiği (rel-trial / rel-hm)

**Yapılan**
- `scripts/profile_scoring.py` + `configs/profile/scoring.yaml`: legacy'nin 4 sa zaman aşımına takıldığı skor
  ısıtmasını (k=3, m=250, anchor seed 0) aşama aşama ölçer. İşler: {rel-trial/study-outcome, rel-hm/user-churn} ×
  {semantic_topm, er_topm}; her iş ayrı süreçte, 180 dk zaman aşımıyla. Anchor'dan bağımsız aşamalar bir kez,
  anchor'a bağlılar 10 → 100 → 1000 anchor ile (ölçekleme eğrisi); döngülü aşama 20 dk bütçeyi aşarsa tahmini toplam
  süre kaydedilip büyük anchor sayıları atlanır. Rapor: `results/profile/scoring/report.md`.
- RAM bekçisi döngüsüz aşamalarda da çalışıyor: eşik 10 sn aşılırsa örnekleyici kaydı yazıp süreci 86 koduyla
  sonlandırıyor (orkestra `job_ram_guard` olarak kaydeder, diğer işlere geçer).
- Mac duman testi (rel-f1, `configs/profile/scoring_smoke.yaml`): uçtan uca çalışıyor; zaman aşımı ve devam yolu
  denendi. Ölçüm değil, ama ilk ipucu: ER skoru aday başına ~1 ms (rel-f1'in 3,87 M k=3 adayı → ~1 sa), korelasyon
  skoru 100 bin adayda 14 sn (kenar başına sütun istatistiği).
- Testler: rapor (kapanmayan aşama, bütçe tahmini), config doğrulama, RAM bekçisi sert çıkışı. Suite 87/87.

**Açık uçlar**
- Windows talimatı (profil + rel-trial bellek ölçümü) — sonraki iş.

### Hafta 2 — 2026-11-23 · Skorlama hattı taşındı (legacy ile eşdeğer) + aşama profilleyici

**Yapılan**
- `rewiring/shortcut_injection.py` env değişkenlerinden ve legacy `run_baseline` importundan arındırıldı: `task`,
  `data`, `col_stats_dict` parametre; `inject_shortcuts` = `prepare_context` (anchor'dan bağımsız: tipli komşuluk,
  ER faktörizasyonu, gömme) + `score_candidates` (anchor'a bağlı: k-hop, ER skoru, tip korelasyonu, kosinüs,
  korelasyon skoru, top-m). Algoritma değişmedi; bilinen verimsizlikler profil ölçsün diye bilerek korundu.
- `data/anchors.py` (legacy `anchor_utils.select_anchors` birebir).
- `training/profiling.py`: `StageProfiler` — aşama başına süre ve RSS tepesi JSONL'a (süreç ölse de kalır);
  uzun döngülerde ilerleme + tahmini toplam süre, aşama bütçesi aşılınca `StageBudgetExceeded` (tahmin kayda
  geçer); kesilemeyen aşamalar için heartbeat; RAM bekçisi.
- Testler: legacy `test_injection.py` taşındı (Eq.7, k=3 metadata, top-m, sızıntı — artık davranışsal: train dışı
  split okunursa test patlar); legacy ile eşdeğerlik (rel-f1, k=3 hybrid, 3 anchor: (u, v), skor ve ER/kosinüs/
  korelasyon bileşenleri bit düzeyinde aynı); profilleyici ve anchor birim testleri. Suite 84/84.

**Açık uçlar**
- `solvers/effective_resistance.py` hâlâ modül düzeyinde `RDL_DATASET` okuyor (yalnızca `main()` kullanıyor);
  Hafta 3–4'te çözücü değişirken temizlenecek.
- Profil betiği + Windows talimatı (sonraki iş).

### Hafta 1 — 2026-11-23 · rel-f1 V0 ana koşusu (Windows)

**Yapılan**
- `docs/windows_v0_runbook.md` uygulandı, commit `4dd134f`, pytest 73/73. Üç görev × 5 seed (1–5), test
  değerlendirmesiyle; toplam ≈ 37,5 dk, kesinti/yeniden başlatma yok. Tüm kabul ölçütleri ✅.
- Sonuçlar `results/v0/rel-f1/`, tahminler `results/_preds/rel-f1/`; rapor `docs/windows_v0_report.md`.

**Açık uçlar**
- Push bekliyor. İzlenmeyen `results/pilot/summary.md` ayrı commit'lenecek.

### Hafta 1 — 2026-11-23 · Pilot v2: temporal_strategy ilk blokta (ön-kayıt, rel-f1 dışı)

**Yapılan**
- Protokol §12: rel-f1 dışındaki veri setlerinde blok sırası temporal → bs×lr (+epoch) → fanout → channels → aggr.
  Blok 1 tabanı RelBench varsayılanları (bs 512, lr 0,005, fanout 128, ch 128, sum), epoch = `max_epochs`.
  rel-f1'de hiçbir şey yeniden koşulmuyor. Hiçbir rel-f1 dışı pilot sonucu yokken yazıldı.
- `configs/pilot_v2.yaml` (rel-f1'in `pilot.yaml`'ı değişmedi, blok hash'leri korunuyor). bs adayları §4'teki
  {128, 256, 512, 1024}; her veri setinde bellek kapısına tabi.
- rel-trial/rel-avito/rel-amazon pilot betikleri varsayılan olarak `pilot_v2.yaml`'ı kullanıyor; rel-f1 betikleri
  `pilot.yaml`'da kaldı.
- `pilot_driver.load_config`: her blok koşarken tüm parametrelerin değeri olduğunu denetliyor (bs×lr'den önceki
  blok için defaults'ta bs/lr şart). Yeni testler: temporal-önce düzeni uçtan uca, eksik değer reddi. Suite 73/73.

**Açık uçlar**
- rel-trial pilotundan önce: bellek ölçümü (§6, §10) ve bs aday kararı (gerekirse §12'ye ek), Windows talimatı.

### Hafta 1 — 2026-11-23 · Gelecek çalışma: zaman-ağırlıklı komşu örnekleme

**Yapılan**
- `docs/future_work.md` açıldı; ilk madde zaman-ağırlıklı örnekleme (`p ∝ exp(−Δt/τ)` ya da tüm komşuluk +
  ağırlık). Ana deneyin dışında: maliyet (hub düğümler), pilotlanmamış yeni hiperparametre τ, Faz 2 filtrelemesiyle
  örtüşme. Faz 2'de öğrenilebilir zamansal filtreleme olarak profesörle konuşulacak.

### Hafta 1 — 2026-11-23 · V0 sürücüsünde seed başına ayrı süreç

**Yapılan**
- `run_baseline.py` her seed'i ayrı OS sürecinde koşuyor (`--seed` ile kendini çağırıyor; legacy dersi: bellek
  birikimi, çökme izolasyonu). Seed sonucu `<results_path gövdesi>/seed<N>.json` (atomik yazım), beş seed bitince
  özet. Kesilen koşu aynı komutla sürüyor, biten seed'ler atlanıyor. Python istisnası yeniden denenmiyor.
  Özet, seed JSON'larının aynı config'ten geldiğini denetliyor; farklı commit'ler `git.consistent=false` olarak işaretleniyor.
- Duman testi (Mac, driver-position, 2 seed × 2 epoch): çıkış kodu 0. seed2 silinip yeniden koşulunca seed1 atlandı,
  seed2 aynı skoru verdi (MPS'te 1e-7 fark).
- `docs/windows_v0_runbook.md` buna göre güncellendi (seed dosyaları, devam etme, kabul ölçütü 3).
- Kararlar (kullanıcı): sonraki pilot **rel-trial**; Hafta 2 profillemesi Windows'ta; duyarlılık analizi şimdilik yapılmayacak.

### Hafta 1 — 2026-11-23 · rel-f1 V0 ana koşusu için Windows talimatı

**Yapılan**
- `docs/windows_v0_runbook.md`: üç görev × seed 1–5, `configs/rel-f1/<görev>.yaml` ile; 7 kabul ölçütü, rapor
  `docs/windows_v0_report.md`. `run_baseline.py`'de `git.dirty` artık izlenmeyen dosyaları saymıyor (ayrı commit).

**Açık uçlar**
- Koşu Windows'ta başlatılacak (kullanıcı Windows ajanına verecek).

### Hafta 1 — 2026-11-23 · `last` stratejisi için sınır-zaman sızıntı testi (Mac)

**Yapılan**
- `tests/test_label_window_real.py`: rel-f1'in üç görevinin etiketleri ham tablolardan yeniden üretildi
  (top3: qualifying `position<=3`; dnf: results `statusId!=1`; position: results `positionOrder` ortalaması).
  Train ve val'da `(t, t+δ]` penceresi etiketleri **birebir** üretiyor; `[t, t+δ]` train'de üretemiyor.
  Train'de seed zamanına eşit olay var (aynı sürücü: top3 113, dnf 503 satır), yani test boş geçmiyor.
- `tests/test_sampler_last.py`: `last`'in tam seed zamanındaki olayı seçtiğini (`time <= t`) sabitleyen sentetik test.
- Sonuç: sampler `t` anındaki olayları görüyor ama bunlar etiketin parçası değil → `last` sızıntı getirmiyor.
  (Mevcut `test_leakage_real.py` zaten `last` ile hiçbir örneklenen satırın seed'den yeni olmadığını sınıyordu.)
  Suite 71/71. Val split'te sınır olayı yok; test split'e bakılmadı.

### Hafta 1 — 2026-11-23 · V0 sürücüsüne regresyon desteği (Mac)

**Yapılan**
- `scripts/run_baseline.py` artık REGRESSION görevlerini de koşuyor; mantık `pilot_worker.py` ile aynı: L1 kaybı,
  `nmae` (düşük iyi), tahminler train hedefinin %2–%98 yüzdelik aralığına kırpılıyor; best-val eşitliğinde ilk
  epoch kalıyor (eskiden `>=` ile son epoch kalıyordu; pilotla hizalandı).
- Çıktı genelleşti: `tune_metric`, seed başına `val_curve`/`best_epoch`, `temporal_strategy`, `git` durumu, config'in
  tamamı; `test_std_ddof1` (örneklem std). Yayınlanmış referans yalnızca doğrulanmış görevde (driver-top3) yazılıyor.
- MPS'te float64 tensörler cihaza taşınamıyordu (Mac'e özgü, eski hata); `pilot_worker.py::to_device` ile aynı
  düzeltme eklendi. ROCm/CUDA yolunu etkilemiyor.
- Duman testi (Mac, 2 seed × 2 epoch, `results/_smoke/v0/`): driver-position ve driver-top3 çıkış kodu 0;
  position'da clamp `[2, 31]` (pilotla aynı). Skorlar protokol sonucu değildir. Suite 71/71.

**Açık uçlar**
- ~~Seed'ler tek süreçte koşuyor~~ → 2026-11-23'te ayrı sürece alındı.

### Hafta 1 — 2026-11-21 · rel-f1 pilot kararları sabitlendi (Mac)

**Yapılan**
- Üç görevin pilot kararları `configs/rel-f1/{driver-top3,driver-dnf,driver-position}.yaml`'a aktarıldı
  (değerler `decision.json`'lardan betikle okundu). Ana deney seed'leri 1–5.

  | Görev | bs | lr | E | fanout | channels | aggr | temporal |
  |---|---|---|---|---|---|---|---|
  | driver-top3 | 128 | 1e-3 | 6 | 32 | 64 | sum | last |
  | driver-dnf | 256 | 5e-3 | 19 | 64 | 128 | sum | last |
  | driver-position | 256 | 5e-4 | 21 | 32 | 256 | sum | last |

- Epoch: protokol §11 eki (post-hoc, kullanıcı kararı). Ana deneyde E = Blok 1b `best_by_mean` (1-SE değil);
  pilot kararları değişmedi. Tetikleyici: driver-top3'te 1-SE E=3 = 33 optimizer adımı; Faz 2'nin yavaş
  yakınsayan varyantlarını cezalandırma riski.
- `configs/baseline.yaml`'a bunun legacy/duman config'i olduğu notu eklendi.

**Gözlemler**
- `temporal_strategy=last` üç görevde de pilotun en büyük etkisi: top3 0,778→0,862 AUROC, dnf 0,771→0,794,
  position 0,439→0,403 NMAE. Sampler'da iki strateji aynı `dst_time <= cutoff` filtresini kullanıyor; RelBench
  etiket penceresi `(t, t+δ]` olduğundan yeni sızıntı beklenmiyor (test ile doğrulanmadı).
- b1–b4 uniform altında seçildi; §4'teki sıra varsayımı rel-f1'de tutmadı (§11'de not edildi).
- Legacy sampler yalnızca uniform destekliyordu; legacy V0 bugünkünden zayıf bir temporal baseline'dı.
- Pek çok blokta 1-SE eşitliği geniş (ör. position'da 4 fanout adayının hepsi eşit); sağlam seçimler
  `aggr=sum` ve `temporal=last`.

**Açık uçlar**
- `scripts/run_baseline.py` yalnızca BINARY_CLASSIFICATION kabul ediyor; driver-position (regresyon) config'i
  hazır ama ana deney sürücüsü henüz koşturamaz.
- İsteğe bağlı, etiketli duyarlılık analizi: `last` sabitken b1+1b'nin yeniden koşulması.
- Diğer veri setlerinin pilot planında `temporal_strategy`'nin öne alınması (koşudan önce ön-kayıt olarak).
- ~~Eşit zamanlı sınır olayları için sampler testi~~ → 2026-11-23'te eklendi, sızıntı yok.

### Hafta 1 — 2026-11-19 · rel-f1/driver-position pilotu tamamlandı (Windows) — rel-f1 pilotu bitti

**Yapılan**
- driver-position: 2026-11-18 05:28 → 2026-11-19 03:02 (~21,6 sa), çıkış kodu 0, 5/5 blok `decided`, 115/115 koşu
  `done`, ıraksama ve `nonfinite` yok, yeniden deneme yok, tepe GPU belleği 2,79 GB. Seçilenler:
  `results/pilot/rel-f1/driver-position/report.md`; özet: `docs/windows_pilot_report.md` "Pilot".

**Sonuç:** rel-f1 pilotunun üç görevi (top3, dnf, position) bitti, sonuçlar donduruldu.

**Açık uçlar**
- Bütün koşular merge'ü bekleyen kod çalışma ağacındayken koştu (`env.git`: `bd4c1d6`, dirty). Pilot hattı bu
  modülleri import etmiyor; ayrıntı raporda. Merge `5d2f6ca`.
- Skorlar ve seçilen değerlerin sabitlenmesi MacBook oturumunda incelenecek (sabitleme ayrı iş).

### Hafta 1 — 2026-11-18 · rel-f1/driver-dnf pilotu tamamlandı (Windows)

**Yapılan**
- driver-dnf: 2026-11-16 19:53 → 2026-11-18 05:28 (~33,6 sa, içinde ~1,9 sa Windows Update kesintisi), çıkış
  kodu 0, 5/5 blok `decided`, 115/115 koşu `done`, ıraksama ve `nonfinite` yok, tepe GPU belleği 2,95 GB. Kesintide
  yarım kalan tek koşu arşivlendi ve baştan koşuldu. Seçilenler: `results/pilot/rel-f1/driver-dnf/report.md`;
  özet: `docs/windows_pilot_report.md` "Pilot".

**Sonuç:** driver-dnf bitti, sonuçlar donduruldu. driver-position 05:28'de başladı.

**Açık uçlar**
- Koşular dört git durumu altında koştu (`582362c`, `a9ee733`, `bd4c1d6`, `bd4c1d6`+merge bekleyen kod); kod hepsinde
  aynı. Tablo raporda.

### Hafta 1 — 2026-11-17 · driver-dnf pilotu Windows Update yeniden başlatmasıyla kesildi, devam ettirildi

**Yapılan**
- Makine 09:56'da kendiliğinden yeniden başladı. Neden: Windows Update planlı yeniden başlatması (Olay 1074,
  `MoUsoCoreWorker.exe`, ardından `TrustedInstaller.exe`). Çökme yok (Olay 41/6008 yok). Kesilen koşu
  `b1_bs_lr/bs256_lr0.0001/seed103` (epoch 97/100), sağlıklı durumdaydı. Ayrıntı: `docs/windows_pilot_report.md`.
- Zincir 11:51'de aynı komutla (dnf → position) yeniden başlatıldı; biten 28/60 koşu atlanıyor, yarım koşu
  arşivlenip baştan koşuluyor. Kod/config değişmedi.

**Açık uçlar**
- Windows Update pilot bitene kadar duraklatılmalı (kullanıcı kararı); duraklatılmazsa tekrar kesilebilir.
- driver-dnf (b1'de 32 koşu + b2–b5) ve driver-position sürüyor.

### Hafta 1 — 2026-11-16 (3) · rel-f1/driver-top3 pilotu tamamlandı (Windows)

**Yapılan**
- Pilot `582362c` üzerinde başlatıldı; `plan.json`'da `b1_bs_lr` adaylarının 12 olduğu doğrulandı. Zincir:
  top3 → dnf → position.
- driver-top3: 12:46 → 19:54 (~7,1 sa), çıkış kodu 0, 5/5 blok `decided`, 115/115 koşu `done`, ıraksama ve
  `nonfinite` yok, tepe GPU belleği 3,86 GB. Seçilenler: `results/pilot/rel-f1/driver-top3/report.md`; özet:
  `docs/windows_pilot_report.md` "Pilot".

**Sonuç:** driver-top3 bitti, sonuçlar donduruldu. driver-dnf 19:54'te başladı ve koşuyor.

**Açık uçlar**
- Bütün koşularda `env.git.dirty = true`. Tek kaynak izlenmeyen `results/pilot/` klasörü, kod değişmedi.
- driver-dnf ve driver-position sürüyor; skorlar MacBook oturumunda incelenecek.

### Hafta 1 — 2026-11-16 · driver-dnf ve driver-position duman testleri (Mac, M2)

**Yapılan**
- `configs/pilot_smoke.yaml` ile `scripts/pilot/rel-f1/driver_dnf.py` (6 dk) ve `driver_position.py` (6,5 dk)
  koşuldu, commit `4041f06` üzerinde. Çıktı `results/_smoke/rel-f1/` altında (git'e girmez).
- Kabul ölçütleri (`docs/windows_agent_runbook.md` §5.3) iki görevde de geçti:
  - çıkış kodu 0, iki blok da `decided`
  - 8/8 koşu `done`, ıraksama yok, `nonfinite_grads` yok
  - `device=mps`, `git.dirty=false`
  - parmak izi `9b56e5a226bb`, doldurma değerleri beklenenle aynı; `dropped`/`post_cutoff_only`/`uncovered` boş
- Gözlem: driver-position'da `lr=0.001` ile 1. epoch NMAE'si iki seed'de de birebir 1,2959. Model çıktısı henüz
  küçük olduğu için tahminler alt sınıra (`clamp=[2, 31]`) yapışıyor (çıkarım). 2. epoch'tan itibaren seed'ler ayrışıyor.
- Gözlem: `tempuniform`, b1'de seçilen ayarı tekrarlıyor. driver-position'da b1 skorlarıyla birebir aynı.
  driver-dnf'de ise 4. ondalıkta küçük farklar var (MPS'te deterministik olmayan işlemler; ölçülmedi).
- Skorlar protokol sonucu değildir (2 seed, 3 epoch, channels 32). Hiperparametre çıkarımı yapılmaz.

### Hafta 1 — 2026-11-16 · Nullable-FK düzeltildi (S1, flag yok)

**Yapılan**
- Karar: NULL FK'nin kenarı kurulmaz, satır kalır (RelBench ile aynı). Eksiklik flag'i eklenmedi. Gerekçe:
  rel-stack'teki büyük NULL'lar başka sütunların birebir fonksiyonu, silinmiş kullanıcının adı zaten
  `*DisplayName`'de duruyor ve flag döküm anı bilgisini sızdırabilir (`docs/nullable_fk_literature.md` §10).
- `data/fkeys.py::valid_fkey_pairs` eklendi. `build_homogeneous_graph` ve `build_typed_adjacency` bunu
  kullanıyor. NULL'ları dtype'tan bağımsız atlıyor, aralık dışı FK'de hata veriyor.
- `tests/test_fkeys.py` 12/12 (düzeltmeden önce 5'i başarısızdı). Tüm suite 61/61.
- Gerçek veri (anahtar sütunları, `get_db` adımları): kenar kümesi rel-f1, rel-stack (11,6M) ve rel-avito
  (86,1M) için RelBench `make_pkey_fkey_graph` ile birebir aynı.

**Açık uçlar**
- rel-stack'te 170 bin kullanıcı ve 87 bin rozet en büyük bağlı bileşenin dışında kalıyor (kullanıcı + rozet
  adacıkları). ER skorlamasına girmiyorlar. Hafta 3–4 çözücü tasarımında ele alınacak.
- Atomic route'ta (Hafta 7–8) tek uçlu köprü satırları için S1 mi S2 mi kullanılacağı hâlâ açık.

### Hafta 1 — 2026-11-16 · Nullable-FK: problem tanımı ve literatür taraması (düzeltme yok)

**Yapılan**
- Ayrıntılar `docs/nullable_fk_literature.md`'de. rel-f1 pilotu (Windows, ~2–3 gün) beklenmeden ele alındı.
- Ölçüm (HF footer'ları + rel-stack FK sütunları): NULL FK yalnızca **rel-stack** ve **rel-avito**'da var
  (avito %0–1,3). rel-avito yeni çalışmada kapsamda olduğu için mevcut ER/shortcut kodu orada da çökecek.
- FK'ler `Int64` yükleniyor, bu yüzden hata gürültülü bir `ValueError`. Sessiz `float64` yolu şu an tetiklenmiyor.
- NULL'ların dört türü var: yapısal (`posts.ParentId` ⇔ cevap değil), anonimleştirme (`votes.UserId` yalnızca
  VoteTypeId 8/5'te dolu), dökümde olmayan ebeveyn (reindex left-merge) ve zamansal dangling
  (`validate_and_correct_db`).
- RelBench sorunu yaşıyor ve çözüyor: `make_pkey_fkey_graph` NULL FK'nin kenarını atlıyor, satırı koruyor
  (v1'den beri). Bizdeki hata, legacy'nin bu maskeyi taşımayan paralel graf kurulumundan geliyor.
- Literatür/pratik: S1 kenarı atla (RelBench, ReDeLEx, W3C Direct Mapping, RDL küme formalizmi); S2 köprü
  satırını düşür (4DBInfer R2NE); S3 yer tutucu ebeveyn (4DBInfer KeyMapping); S4 eksiklik göstergesi
  (FK için RDL örneği yok). NULL FK'yi analiz eden bir makale bulunamadı.

**Açık uçlar / karar bekleyenler**
- Strateji seçimi (S1 vs diğerleri). ER ve GNN grafı aynı kenar kümesini kullanmalı (confound).
- S1 altında rel-stack'te 143.651 vote ve 1.267 postLink izole kalıyor. ER yalnızca en büyük bağlı bileşende çalışıyor.
- `get_db()` sonrası (zamansal dangling dahil) rel-stack/rel-avito NULL sayıları ölçülmedi.
- Atomic route (Hafta 7–8): `postLinks`'in %20,75'i tek uçlu. RelGNN (S1) ile 4DBInfer (S2) davranışı arasında seçim gerekecek.

### Hafta 1 — 2026-11-16 · Bellek ölçümü sonucu: bs=1024 rel-f1 pilotundan çıkarıldı

**Yapılan**
- Windows bellek ölçümü (`docs/windows_pilot_report.md`): bs1024 × ch256 sığmıyor (8,6/9,1 GB > 7,26 GB); sığan bs1024
  adayları bs512'den 7–20 kat yavaş. Kullanıcı onayıyla protokol §10a: rel-f1 Blok 1 bs ∈ {128, 256, 512}.
- `configs/pilot.yaml` güncellendi; `docs/windows_pilot_runbook.md`'ye doğrudan pilot başlatma notu eklendi.

**Açık uçlar**
- Yavaşlığın nedeni (bellek taşması) doğrulanmadı.
- Diğer veri setlerinin pilot aday kümeleri kiralık donanım öncesi ayrıca yazılacak.

### Hafta 1 — 2026-11-16 (2) · Windows 8 GB bellek ölçümü — kapı geçmedi, pilot başlatılmadı

**Yapılan**
- `docs/windows_pilot_runbook.md` uygulandı (commit `bbfef2d`). pytest 49/49 (`PYTHONUTF8` olmadan).
- Bellek ölçümü (`configs/pilot_memprobe.yaml`, 308 sn): çıkış kodu **3**, blok `deferred`. 8 adaydan 6'sı
  uygun. `bs1024_fan128_ch256` (8,64 GB) ve `bs1024_fan256_ch256` (9,07 GB), 0,85 × 8,54 GB = 7,26 GB eşiğini
  aşıyor. Rapor: `docs/windows_pilot_report.md`, çıktı: `docs/windows_memprobe/`.

**Sonuç:** kapı geçmedi; rel-f1 pilotu (top3/dnf/position) başlatılmadı.

**Açık uçlar**
- Aday kümesi kararı Mac oturumunda verilecek: bs1024 × ch256 bu makinede sığmıyor.
- İki adayda tepe bellek fiziksel VRAM'i aşıyor (paylaşılan belleğe taşma; 14,1 sn/adım).
  `bs1024_fan256_ch128` eşiğin 0,21 GB altında.

### Hafta 1 — 2026-11-16 · Windows raporunun incelemesi, 8 GB düzeltmesi, pilot talimatları

**Yapılan**
- Windows raporu incelendi: 7/7 kabul ölçütü geçti, öznitelikler Mac ile aynı (parmak izi `9b56e5a226bb`).
- Test dosyalarındaki kodlama vermeyen G/Ç düzeltildi (`tests/test_pilot_driver.py`, `scripts/run_baseline.py:345`);
  Windows'ta 47/49 → beklenen 49/49.
- Pilot GPU'su 8 GB: `docs/pilot_protocol.md` §10 eki (pilot öncesi, sonuç görülmeden). Duman testi küçük ayarlarla
  (fanout 16, ch 32; 1,1 GB) koştuğu için pilotun en ağır köşesi hakkında bilgi vermiyordu.
- `configs/pilot_memprobe.yaml`: bs {512,1024} × fanout {128,256} × channels {128,256} bellek ölçümü.
- `docs/windows_pilot_runbook.md`: ölçüm kapısı → geçerse rel-f1 pilotu (top3 → dnf → position), commit kuralları.

**Açık uçlar**
- Kapı geçmezse aday kümesi kararı (protokol §10'a ek olarak, pilot sonucu görülmeden).
- rel-avito / rel-trial / rel-amazon 8 GB'a muhtemelen sığmaz → kiralık donanım ihtiyacı artacak.
- `driver-dnf` ve `driver-position` pilot hattında hiç duman testinden geçmedi (yalnızca `driver-top3`).

### Hafta 1 — 2026-11-16 · Windows/ROCm ortam doğrulaması ve duman testi

**Yapılan**
- `docs/windows_agent_runbook.md` Windows makinesinde uygulandı (commit `2819b22`). Rapor: `docs/windows_env_report.md`,
  duman testi çıktısının kopyası: `docs/windows_smoke/`.
- Paketler beklenen sürümlerde (torch 2.9.1+rocm7.2.1, pytorch-frame 0.3.0, relbench 3.0.1, PyG 2.8.0.post1). Ayrı bir
  `torch_frame` paketi yok. Venv'de eksik olan `matplotlib` kuruldu (3.11.2; `requirements.txt`'te zaten vardı).
- Duman testi (rel-f1/driver-top3): çıkış kodu 0, 506 sn, 12/12 koşu `done`, `device=cuda`, `nonfinite_grads` yok,
  ıraksama yok. Parmak izi `9b56e5a226bb` ve doldurma değerleri Mac ile birebir aynı. 7/7 ölçüt geçti.
  Tepe GPU belleği 1,11 GB, tepe RSS 2,05 GB.

**Sonuç:** pilota hazır (aşağıdaki iki açık uç kullanıcı kararına bağlı).

**Açık uçlar**
- pytest Windows'ta 47/49: `tests/test_pilot_driver.py:125,144` `read_text()` kodlama vermiyor (cp1254). Bu, test
  koduna ait bir hata; `PYTHONUTF8=1` ile 49/49 geçiyor. Düzeltilmedi, Mac oturumunda yapılacak.
- GPU 16 GB değil **8 GB** (8,54 GB). Bütçe cihaz toplamına oranlı hesaplandığı için kodda değişiklik gerekmiyor;
  pilot planındaki bellek varsayımları gözden geçirilmeli.
- İlk prob soğuk ROCm çekirdek cache'iyle 48,5 sn/adım ölçtü (ısınmış adım ~0,21 sn). Bu yüzden ilk süre tahmini
  abartılı çıkıyor.

### Hafta 1 — 2026-11-04 · NaN-gradyan hatası düzeltildi (medyan/mod + eksiklik göstergesi)

**Yapılan**
- Danışman, mailde önerilen 2. çözümü onayladı. `data/missing.py` eklendi; `pilot_worker`, `pilot_driver`, `run_baseline` ve üç config buna bağlandı. `model.py` değişmedi. Kurallar: `docs/missing_values.md`. Pilot protokolüne §9 eklendi.
- Doğrulama: `pytest tests` 30/30. Gerçek rel-f1'in 3 görevinde 5 adım: tüm gradyan ve parametreler sonlu, `results`'ta sıfır üreten sütun yok.
- Pilot duman testi (driver-top3): 4 koşu tamamlandı (2 prob, 2 eğitim), `nonfinite_grads` yok, ıraksama yok. **Test tamamlanmadı:** makinede bellek uyarısı üzerine durduruldu; swap önceden ~5/6 GB doluydu, koşuların RSS'i ~1 GB idi.
- Bulgu: rel-f1 `fastestLap`/`rank` 2004 öncesi %100 boş (train %98, val/test %5,4 eksik).

- Ek: eksiği olmayanlar dahil tüm sayısal sütunların mean/std'si train döneminden hesaplanıyor; train'de sabit sayısal sütunlar çıkarılıyor.

- Duman testi yeni bir hata buldu: RelBench `get_stype_proposal` global RNG ile örnekliyor, sütun tipleri seed'e göre değişiyor (rel-f1'de 3 sütun); cache ilk tipi donduruyor, seed2 koşuları `KeyError: COUNT` ile düştü. Tipler artık sabit seed'le öneriliyor ve cache parmak izine giriyor. Aynı değişkenlik legacy ve RelBench koşularında cache'in arkasında gizli kalmış olabilir (doğrulanmadı).

- Duman testi `a059872` üzerinde tamamlandı (M2, rel-f1/driver-top3): 12/12 koşu bitti, `nonfinite_grads` yok, ıraksama yok, iki blok da karara bağlandı. Bu değerler protokol sonucu değildir (2 seed, 3 epoch, channels 32). Windows/ROCm'de henüz denenmedi.
- Sızıntı kontrolü: rel-f1'in 3 görevinde train/val × uniform/last için örneklenen satırlar seed zamanını geçmiyor; doldurma planı val/test dönemi değerlerinden etkilenmiyor.

**Sıradaki**
- Windows/ROCm ajanı `docs/windows_agent_runbook.md`'yi uygulayacak (ortam + duman testi, pilot yok). Sonuç MacBook'ta incelenecek.
- Ardından MacBook'ta rel-f1'in küçük bir görevi koşulup sonuç kontrol edilecek; rel-f1 pilotu ondan sonra.
- rel-stack nullable-FK düzeltmesi.

**Açık uçlar:** `docs/missing_values.md` "Bilinen sınırlar". RelBench köprü koşuları (R0/R1) sona bırakıldı; R1 için maskeli encoder alt sınıfı henüz yazılmadı.

### Hafta 1 — 2026-10-29 · NaN-gradyan hatası kök neden analizi (yalnızca tanı, düzeltme yok)

**Yapılan**
- Duman testindeki NaN-gradyan hatası incelendi; ayrıntılar `docs/bug_nan_gradient.md`'de.
- Kök neden kütüphane hatası (pytorch-frame `LinearEncoder`, `na_strategy=None`): NaN girdi önce ağırlıkla
  çarpılıyor, sonra `nan_to_num` ile 0'lanıyor; geri yayılımda `NaN·0` ağırlık satırını NaN yapıyor.
  RelBench varsayılanı bu hatayı `model.py`'ye (RelBench'in birebir kopyası) taşıyor. Deney düzeneği hatayı
  yaratmıyor; yalnızca hangi sütunun ne zaman öleceğini belirliyor.
- rel-f1'de doğrulandı: `results` tablosunun fastestLap, milliseconds, position ve rank sütunları
  (driver-dnf ve driver-position'da ayrıca number) ilk adımda kalıcı olarak ölüyor. Dolu satırlar dahil
  sütunun çıktısı tamamen 0; kayıp sonlu, uyarı yok. Senaryolar görev × L × fanout ile tarandı.
- Diğer veri setleri parquet footer'larından tarandı: rel-trial, rel-avito ve rel-hm'de tetiklenmesi
  bekleniyor; rel-amazon'da büyük olasılıkla tetiklenmiyor; rel-stack'teki NULL'lar FK sütunlarında
  (ayrı hata, `votes.UserId` %100 NULL).
- Sentetik testle doğrulandı: `clip_grad_norm_` eklenirse NaN tüm parametrelere yayılıyor.
- Not: 2026-10-28 (2) kaydındaki "duman testi yeniden koşulmadı" ifadesi kısmen yanlış. Düzeltilmiş
  ölçütle 12 koşudan 11'i tamamlandı (ıraksama yok); son koşu kesildi.

**Açık uçlar (birlikte planlanacak):** düzeltilip düzeltilmeyeceği ve RelBench'ten sapma (Karar D1);
nicel etki ölçümü; pilotun hangi encoder'la koşacağı; legacy notu; upstream issue
(`docs/bug_nan_gradient.md` §8).

### Hafta 1 — 2026-10-28 (2) · Pilot altyapısı yazıldı — DOĞRULANMADI, yarıda bırakıldı

**Yapılan**
- Pilot kodu: `training/pilot_driver.py` (ebeveyn: blok/aday/seed orkestrasyonu, bellek probu, yeniden deneme, askı/zaman aşımı algılama, devam etme, ön-kayıt hash koruması), `training/pilot_worker.py` (her (aday, seed) ayrı süreç; test split'i hiç yüklenmez; events.jsonl/fault.log/status.json/result.json), `training/runlog.py` (fsync'li olay günlüğü, atomik JSON, ortam/bellek anlık görüntüsü, çıkış kodu çözümleme), `eval/selection.py` (1-SE kuralı + epoch seçimi), `eval/pilot_report.py` (report.md + grafikler + summary.md).
- Görev başına script: `scripts/pilot/<dataset>/<task>.py` (9 entity görevi); `scripts/pilot/report_all.py`. Config: `configs/pilot.yaml`, duman testi `configs/pilot_smoke.yaml`.
- Sampler'a `temporal_strategy="last"` eklendi (Blok 5 için; uniform yolu değişmedi).
- Protokol §5a düzeltmesi: epoch seçimi best-so-far yerine epoch-E val üzerinden (best-so-far monoton → 1-SE hep en uzun eğitimi seçiyordu; testte yakalandı, hiçbir pilot sonucu görülmeden).
- Testler: 16/16 geçti (karar kuralı, sampler `last`, sürücü: Python hatası/yerel çökme/askı sınıflandırması, arşivleme, devam, karar+rapor, erteleme, ön-kayıt koruması — sahte worker ile).
- `.gitignore`'daki `data/` kuralı `src/rewiring/data/`'yı da dışlıyordu → `temporal_sampler.py`/`text_embedder.py` ilk commit'e girmemişti; düzeltildi, bu commit'le eklendi.

**Bırakıldığı yer / açık uçlar (kullanıcı isteğiyle durduruldu, sonra çalışılacak)**
- **Gerçek veriyle uçtan uca duman testi geçmedi** (M2, rel-f1/driver-top3): (1) MPS float64 hatası → worker'da MPS'e özgü dönüşüm eklendi; (2) tüm koşular yanlışlıkla "ıraksadı" sayıldı — kök neden RelBench encoder'ında NaN gradyan (`docs/week1_notes.md` §4a). Ölçüt yalnızca sonlu olmayan kayba çevrildi ama **düzeltilmiş hâliyle duman testi yeniden koşulmadı.**
- §4a NaN-gradyan bulgusu: legacy V0'ı da etkilemiş olabilir; düzeltilip düzeltilmeyeceği karar bekliyor.
- Link görevleri (rel-stack post-post-related, rel-hm user-item-purchase) için pilot hattı yok.
- rel-avito / rel-amazon `text_dim`/`max_text_len` değerleri legacy'den varsayıldı (açık soru).
- Windows/ROCm makinesinde hiç denenmedi.

### Hafta 1 — 2026-10-28 · Hiperparametre seçim protokolü (ön-kayıt)

**Yapılan**
- Literatür taraması (RelBench, RelGNN, RelGT, 4DBInfer): PDF'teki bs=256/1024 ve lr=1e-4'ün RelGT'den geldiği; RelBench SAGE'in lr=0.005, bs=512, 10 epoch kullandığı; küçük görevlerde (driver-top3 ≈ 30 adım) eksik-eğitim riski tespit edildi.
- Karar: sabitler doğrudan seçilmeyecek; V0 üzerinde, görev başına, 5 pilot seed (101–105), yalnızca val ile, blok blok (bs×lr → fanout → channels → aggr → temporal) pilot testle seçilecek. Karar kuralı: en iyiden ≤1 SE (seed-eşli) geride olanlar eşit, eşitlerden en ucuzu. `num_layers=2` ve backbone ailesi tasarım gereği ayarlanmıyor.
- Protokol ön-kayıt olarak yazıldı: `docs/pilot_protocol.md`.

**Hafta 1'in kalanı / sıradaki**
- Pilot altyapısı: epoch-başı val kaydı, test hesaplamayan pilot sürücü, bellek probu, karar kuralı (`eval/`) + testleri.
- rel-f1 pilotu (Windows/ROCm makinesinde).
- rel-stack nullable-FK düzeltmesi.

**Açık uçlar**
- Pilot eğitim üst sınırı (100 epoch / 20k adım) meta-parametredir; seçim sınıra denk gelirse genişletilecek.
- rel-amazon / rel-hm pilotlarının lokalde koşulup koşulamayacağı bellek probuyla belirlenecek.
- PDF'ten sapma (bs/lr'nin sabit değil aday olması) hocaya bildirilecek.

### Hafta 1 — 2026-10-16 · Codebase Setup (kısmen)

**Yapılan**
- Legacy çalışma `legacy/`'ye taşındı (git mv); yeni `rewiring/` iskeleti kuruldu (`src/rewiring/{data,solvers,filtering,rewiring,backbones,training,eval}`, `scripts`, `configs`, `tests`, `results`, `docs`, `paper`).
- Legacy'den kopyalandı: `temporal_sampler`, `text_embedder`, `model`, `device`, `effective_resistance`, `shortcut_injection`, `run_baseline` (ayrıntı ve değişiklikler: `docs/week1_notes.md` §1).
- `run_baseline.py` hiperparametreleri `configs/baseline.yaml`'dan okuyacak şekilde ayarlandı (env değişkeni/kod sabiti yok).
- rel-stack nullable-FK hatası **yalnızca tanımlandı**: `solvers/effective_resistance.py:77` ve `rewiring/shortcut_injection.py:95` (`docs/week1_notes.md` §3). Pandas ile mekanizma doğrulandı: `Int64`+NA → `ValueError`; `float64`+NaN → sessiz çöp id.

**Hafta 1'in kalanı / sıradaki**
- bs (256/1024) ve lr (1e-4) değerlerini `configs/baseline.yaml`'da sabitlemek + adım bütçesi eşitliğini doğrulayıp ön-kayıt yazmak.
- rel-stack nullable-FK düzeltmesi (NULL FK'lı satırlar için kenar atlama vs. alternatif — karar bekliyor) + test.
- `run_baseline.py`'yi taşıma sonrası rel-f1'de koşturup legacy sonucuyla (V0 ≈ 0.7994 ± 0.019, bs=512/lr=0.005 ayarında) tutarlılığını doğrulamak.

**Açık uçlar**
- `run_baseline.py` taşıma sonrası henüz koşturulmadı.
- Legacy kodu `.cache`'i artık `legacy/.cache`'te arıyor (kök `.cache` ortak, `rewiring` onu kullanır).
- rel-stack hatasının gerçek veriyle yeniden üretimi yapılmadı.

**Commit:** initial commit (bkz. `git log`).
