# Feasibility Deneyi — Görev Listesi

> ## ⛔ ÇALIŞMA SONLANDIRILDI — 2026-09-05
> Ana hipotez (H1) doğrulanmadı; plan.md §0'daki gate tetiklendi.
> **Kapanış raporu: [`kapanis.md`](./kapanis.md)** — bulgular, gerekçe ve açık uçlar orada.
> Aşağıdaki görev listesi yalnızca tarihsel kayıt olarak duruyor; yeni görev açılmayacak.

> Detaylar: [`plan.md`](./plan.md)
> **Karar noktası Faz 3 sonunda.** Faz 4 opsiyonel.
>
> **Koşu makinesi:** Ryzen 5 2600X · RX 9060 XT (gfx1200, ROCm) · 16 GB RAM · bol disk
> **Geliştirme:** M2 (kod + ≤500 düğümlü testler) — cihaz seçimi parametrik olmalı

---

## Faz 0: Ortam ve Veri (1 gün)

- [x] **0.1** Hedef makinede ROCm + PyG kur, `rel-f1` indir ✅ **TAMAMLANDI (hedef makine, 2026-08-30)**
  - ⚠️ Wheel yolu değişti: hedef makine **Windows** çıktı (Linux değil) → `Looong01/pyg-rocm-build` uygulanamaz. Yerine native Windows ROCm 7.2.1 (`repo.radeon.com`, torch 2.9.1) kullanıldı — ayrıntı `results/env_setup.md`
  - 🚩 **GPU sağlık kontrolü:** `python experiments/device.py` → `torch.cuda.is_available()=True`, `get_device_name()="AMD Radeon RX 9060 XT"`, GPU matmul CPU'dan **~420× hızlı** ✅ sessiz CPU düşüşü yok
  - ⏱️ ~30 dk sürdü (3 saat limitinin çok altında); tek blocker Windows Long Path (admin onayıyla çözüldü)
  - `rocm-smi` Windows'ta yok → yerine `Get-Counter '\GPU Engine(*)\Utilization Percentage'` doğrulandı, Task 1.1'de kullanılacak
  - `requirements.txt` gerçek kurulu sürümlerle güncellendi (torch>=2.13 → 2.9.1+rocm7.2.1, ROCm wheel URL'leri not düşüldü)
  - `experiments/setup.py` yazıldı (kurulum adımlarının belgesi)
- [x] **0.2** Şema grafını doğrula — `drivers`'tan min-hop tablosu, **`circuits` 3-hop'ta mı?**, k=1..4 aday sayıları ✅ **TAMAMLANDI (M2, 2026-08-28)**
  - Sonuç: `circuits` tam 3-hop'ta; k=3'te aday sayısı 816'ya patlıyor (k=2: 37.6) → sinyal güçlü, **devam**
  - `experiments/schema_analysis.py` + `results/hop_distribution.md`
  - ⚠️ relbench API değişti: `load_dataset("stanford-star/relbench-v1/rel-f1")` kullanılıyor (bkz. plan.md Task 0.1 notu)
  - 🚩 3-hop'ta bilgi yoksa **DUR** kuralı tetiklenmedi

### ✅ Checkpoint A
- [x] Veri yükleniyor, şema doğrulandı, 3-hop'ta gerçekten bilgi var
- [ ] **İnsan onayı alındı**

---

## Faz 1: Baseline (1 gün)

- [x] **1.1** RelBench resmi GNN baseline — `driver-top3`, 5 seed, AUROC ort±std ✅ **TAMAMLANDI (hedef makine, 2026-08-31)**
  - Test AUROC: **0.7853 ± 0.0233** (5 seed: 1-5), tek koşu ~26 sn (GPU)
  - 🚩→✅ **İlk karşılaştırma yanlış referansla yapılmıştı.** Canlı leaderboard'un tek-koşulu
    (0.6801) ile +0.105 sapma görüldü, ±0.05 eşiğini aşıyordu. Kullanıcı isteğiyle araştırıldı:
    leaderboard'un `driver-top3.csv`'si (726 satır) seed/config bilgisi olmayan **tek bir koşu**;
    orijinal RelBench makalesi (Robinson et al. 2024) RDL/GNN'i **0.7554±0.0063** (çoklu-seed)
    raporluyor, Wydmuch et al. 2024 bağımsız olarak teyit ediyor. **Doğru referansla sapma sadece
    +0.030** — eşiğin içinde. Zamansal sızıntı yok, split sayıları plan.md §11 ile birebir
    eşleşiyor, resmi model/eğitim kodu değiştirilmedi. Bu koşu sonraki fazlar için **kendi
    referansımız (V0)** — artık literatürle de doğrulanmış. Ayrıntı: `results/baseline.json` →
    `deviation_decision`.
  - ⚠️ **Plandan sapma — resmi `NeighborLoader` çalışmadı:** `pyg-lib`/`torch-sparse` ikisi de
    ROCm Windows torch derlemesiyle ABI uyumsuz (`c10::ValueError` linker/yükleme hatası, hem hazır
    wheel hem kaynaktan derleme). Yerine saf PyTorch ile vektörize bir zaman-farkındalıklı komşu
    örnekleyici yazıldı (`experiments/temporal_sampler.py`) — aynı semantik (disjoint alt-graf,
    seed-bazlı zaman kesimi, tekdüze rastgele fanout), model/eğitim kodu resmi kaldı (D1 korundu).
  - `experiments/run_baseline.py`, `experiments/model.py`, `experiments/text_embedder.py`,
    `experiments/temporal_sampler.py` yazıldı; `results/baseline.json` üretildi

---

## Faz 2: ER Skorlama ⚠️ EN YÜKSEK RİSK (1.5 gün)

- [x] **2.1** KESİN effective resistance — sparse LU çözücü (`Lx=b`, `L⁺` hiç dense materyalize edilmez) ✅ **TAMAMLANDI (hedef makine, 2026-08-31)**
  - Doğrulama: 500 düğümlü bağlı alt-grafta naif hesapla **tam eşleşme** (rtol<1e-6) — `tests/test_er.py`, 4/4 test geçti
  - Tam graf (73.989 düğümlük en büyük bağlı bileşen, 74 izole düğüm dışlandı): faktörizasyon **0.41 sn**, bellek 0.25 GB, sorgu başına **2.07 ms**
  - 🚩→✅ **Plan B tetiklendi, ucuz bir varyantla çözüldü:** SuperLU'nun varsayılan sıralaması hub düğümlerden (races/drivers/constructors) dolayı 460× fill-in üretti (317 sn faktörizasyon, 392 ms/sorgu — pratik değildi). Disk-memmap'e geçmeden `permc_spec="MMD_AT_PLUS_A"` denendi: fill-in 110× azaldı, 773× hızlanma. Plan C (JL) hiç gerekmedi.
  - ✅ **Foster teoremi doğrulaması** (kullanıcı isteğiyle, "çok hızlı/az kaynak, emin misin?" sorusuna karşılık): 169.421 kenarın effective resistance toplamı, beklenen `n-1`'e makine hassasiyetinde (1.38×10⁻¹⁵ bağıl hata) eşleşti.
  - `experiments/effective_resistance.py`, `tests/test_er.py`, `results/er_validation.md` yazıldı
- [x] **2.2** Biharmonik mesafe + shortcut skoru `ΔR_tot = n·B_uv²/(1+R_uv)` ✅ **TAMAMLANDI (hedef makine, 2026-08-31)**
  - 1107 aday (807 sürücü-merkezli BFS 2-4 hop + 300 rastgele), skorlar [243.7, 73580.6], hepsi pozitif/sonlu
  - 🚩→✅ **Plandaki "hub'lara giden shortcut yüksek skorlansın" sağlık kontrolü YANLIŞTI, düzeltildi:** gerçek korelasyon negatif (-0.31) çıktı ama bu hata değil — ΔR_tot teorik olarak zaten iyi-bağlı hub'ları değil, çevresel/yapısal-uzak bölgeler arası köprüleri önceliklendiriyor (oversquashing mitigasyonunun amacı). En yüksek 10 skorun 7'si aynı az-yarışmış 1950'ler sürücüsü etrafında kümelendi — anlamlı. Doğru kontrol (skor vs. hop-mesafesi, +0.17) eklendi.
  - `experiments/shortcut_scoring.py`, `results/shortcut_scores.md` yazıldı; `tests/test_er.py`'ye B_uv²/ΔR_tot testi eklendi

### ✅ Checkpoint B
- [x] ER (ve şimdi skorlama) doğrulandı, skorlar anlamlı, baseline hazır
- [x] **İnsan onayı: ana deneye (Faz 3) geç?** — onaylandı, 2026-08-31

---

## Faz 3: ANA DENEY (2 gün)

- [x] **3.1** Shortcut enjeksiyon fonksiyonu — k∈{2,3}, filtre∈{none, er_topm, semantic_topm, hybrid_topm} ✅ **TAMAMLANDI (hedef makine, 2026-08-31)**
  - Kenarda **yol çokluğu + ilişki-tipi kompozisyonu** metadata olarak kodlanıyor (§11.3 belgede yoktu, kullanıcıyla netleştirildi: GNN'e beslenmiyor, "ablasyon en son")
  - **Semantik skor (D7):** kosinüs (untrained HeteroEncoder çıktısı) + tip-seviyesi train-korelasyonu, kullanıcıyla netleştirilen tanımla uygulandı
  - 🚨 **Sızıntı testi geçti:** `test_no_leakage_correlation_uses_train_only` — korelasyon kodu yalnızca `get_table("train")` çağırıyor, val/test hiç yok
  - Birim test: `k=2, filtre=none` ≡ Cheng & Luo Denklem 7 (arXiv:2606.08491, kaynak bulundu) — **tam eşleşme**, geçti
  - 🚩 **Ölçek bulgusu:** k=2/none = 30.584 aday (V1), k=3/none = **3.867.463 aday** (V2) — R5 riski somutlaştı, Task 3.2'de dikkat gerekir
  - `experiments/shortcut_injection.py`, `tests/test_injection.py` yazıldı (7/7 test geçiyor)
- [x] **3.2** Varyant matrisi — 6 varyant × 5 seed = 30 koşu — **✅ TAMAMLANDI (gece, 2026-08-31→09-01, unattended, ~8.7 saat)**

  | # | Varyant | k | Filtre | Test AUROC (ort±std) | Amaç |
  |---|---|---|---|---|---|
  | V0 | Baseline | — | — | 0.7853 ± 0.0233 | Referans |
  | V1 | Cheng & Luo taklidi | 2 | none | **0.8034 ± 0.0203** ⭐ en yüksek | **Rakip** |
  | V2 | Naif derinleştirme | 3 | none | 0.7773 ± 0.0310 | **H2 kontrolü** |
  | V3 | ER-filtreli | 3 | er_topm (m=250) | 0.7899 ± 0.0278 | Topolojik katkı |
  | V4 | Semantik-filtreli | 3 | semantic_topm (m=250) | 0.7745 ± 0.0378 | Semantik katkı |
  | V5 | **Hibrit** | 3 | hybrid_topm (m=250) | 0.7763 ± 0.0282 | **Ana iddia** |

  - İstatistiksel kontrol: V5 vs V1 farkı **-0.0271** (havuzlanmış std 0.0347) — **anlamlı değil**
  - 🚩 **Sonuç plan.md'nin karar tablosunda "V5 < V1 → DUR" satırına düşüyor** — bkz. aşağıdaki
    ★ KARAR NOKTASI
  - 🚩 **V1 ve V2 varsayılan batch_size=512'de GPU OOM verdi** (shortcut'lar hub tiplerine
    bağlanınca disjoint örnekleme patlıyor — V1: 3.04M düğüm/batch, V2: 918K düğüm/batch).
    Ölçülüp düzeltildi: V1→bs=16, V2→bs=64. Kayıt için not: bu, D5'i ("her fazda tek değişken
    değişir") ihlal ediyor — kullanıcı bunun sonucu etkilemediğini düşünüyor, sonuçlar bu
    haliyle nihai kabul edildi (2026-09-01). Ayrıntı: `tasks/plan.md` Task 3.2 notu.
  - 🚩 **ER/semantik filtreleme tüm 3.87M adayı puanladı (~150-195 dk/varyant, V3+V5)** —
    D4'ün örnekleme kısayolu kullanıcı isteğiyle bilinçli olarak ATLANDI ("mutlak peak
    noktasını bir kez görelim"). Vektörize etme denendi, işe yaramadı (dense RHS matrisi
    daha yavaş çıktı).
  - 🚩 **Arka plan görev mekanizması ~10 dk'da sessizce süreci öldürdü** — `Start-Process` ile
    tamamen ayrık bir OS süreci olarak yeniden başlatılıp başarıyla tamamlandı.
  - Hataya dayanıklılık: OOM'da otomatik batch_size yarılama + yeniden deneme (3x), varyant
    başarısız olursa bir sonrakine geçme, her varyant sonrası ara-kayıt (`variants_partial.json`)
    — hiçbiri tetiklenmedi, 30/30 koşu ilk denemede başarılı oldu
  - `experiments/graph_with_shortcuts.py`, `experiments/run_variants.py` yazıldı;
    `results/variants.json`, `results/variants_table.md` üretildi
- [ ] **3.3** Ters-U eğrisi — `m ∈ {50,100,250,500,1000}`, V2 vs V5
  - Makalenin en güçlü figürü
  - ⚠️ Task 3.5'in bulgusu: m=250 zaten çok küçük (V1'in 30.584 kenarının yanında görünmez)
    → sweep aralığı üst uca genişletilmeli, 3.3 ve 3.5 tek koşuda birleştirilebilir

---

## ⚠️ Faz 3.5: CONFOUND DOĞRULAMA — Karar Noktası'ndan ÖNCE

> Bağımsız inceleme (2026-09-01), "DUR" hükmünün dayandığı karşılaştırmanın üç yapısal
> confound tarafından bozulmuş olabileceğini gösterdi. Detay: `plan.md` §Faz 3.5.
> **Bu koşular tamamlanmadan hiçbir hipotez kapatılmayacak.**

**Üç bulgu:**
1. 🚩 **Hiçbir fark anlamlı değil** — 6 varyant 0.7745–0.8034 arasında, std'ler 0.020–0.038.
   V5−V1 = −0.0271 < havuzlanmış std 0.0347. R3 (görev küçüklüğü) gerçekleşmiş.
2. 🚩 **batch_size confound'u** — V1 bs=16 → 850 gradyan güncellemesi; V0/V3/V4/V5 bs=512 →
   30 güncelleme. **28 kat fark**, ve V1 tam da karar tablosunun eşiği.
3. 🚩 **Kenar bütçesi eşitsiz** — V1: 30.584 kenar, V3–V5: 250 kenar. 74K düğümlü grafta 250
   kenar topolojik olarak görünmez. Ölçülen "filtreleme kötü" değil, **"bütçe çok küçük"**
   olabilir.

- [x] **3.4** batch_size confound'unu kapat — **V0 @ bs=16**, 5 seed ✅ **TAMAMLANDI (hedef makine, 2026-09-01)**
  - Sonuç: **`V0@16 = 0.7994 ± 0.0187`** — `V1(0.8034)`'e `V0@512(0.7853)`'ten 3.6× daha yakın
  - **Hüküm: `BATCH_SIZE_ACIKLIYOR`** — V1'in üstünlüğü shortcut'tan değil, batch_size'dan
    (28× daha fazla gradyan güncellemesi) geliyor. 🚩 "DUR" hükmü GEÇERSİZ, eşik V0@16 olmalı
  - ⚠️ 5 kez baştan başlatıldı: HF Hub ağ donması (`run_baseline.py`'a yerel `task.evaluate`
    geçişiyle çözüldü), yanlışlıkla committed script'in üzerine yazılıp geri getirilmesi,
    seed'ler arası bellek birikimi (kesin çözüm: her seed AYRI OS sürecinde —
    `run_single_seed.py`), Windows kod sayfası (cp1254) decode hatası. Ayrıntı: `progress.md`
- [x] **3.5** Kenar-bütçesi eşitlenmiş adil karşılaştırma — **V5 @ m=30.584** (V1 ile birebir), bs=16 ✅ **TAMAMLANDI (hedef makine, 2026-09-01)**
  - Sonuç: **`V5@30.584 = 0.7983 ± 0.0246`** vs `V1 = 0.8034 ± 0.0203` — fark **-0.0050**,
    havuzlanmış std **0.0319** → **istatistiksel olarak anlamlı DEĞİL**
  - H1 (V5>V0 ve V5>V1): ❌ (ama fark anlamsız) · H2 (V5>V2): ✅ (yönsel, anlamlılık testi yok)
  - **Skor cache'i yazıldı** (`results/_scores/scores_k3_hybrid_topm_*.npz`, 176 dk) — Task 3.3
    artık saniyeler içinde farklı `m` değerlerini deneyebilir

---

## ★ KARAR NOKTASI — ✅ Faz 3.5 tamamlandı, mekanik sonuç hazır

- [x] Karar tablosu, Task 3.2'nin ham (confound'lu) ölçümüyle uygulandı → ilk okuma "DUR"
- [x] Faz 3.5 (Task 3.4 + 3.5) tamamlandı → adil karşılaştırmayla **yeniden uygulandı**

| Gözlem | Karar |
|---|---|
| V5 > V1 **ve** V5 > V2, fark anlamlı | **TAM GAZ** → Faz 4 + makale |
| V5 > V1 ama V5 ≈ V2 | **PİVOT** → katkıyı "değişken derinlik"e kur |
| **→ V5 ≈ V1 ≈ V0** (ölçülen: V5@30584=0.7983, V0@16=0.7994, V1=0.8034 — hepsi std içinde) | **GENİŞLET** → 2. görev/veri seti; orada da düzse DUR |
| V5 < V1, fark anlamlı | **DUR** → skorlama kriteri yanlış olabilir |

**Adil karşılaştırma (Task 3.5, aynı kenar bütçesi 30.584 + aynı bs=16):**
`V5@30584 (0.7983±0.0246) vs V1 (0.8034±0.0203)` → fark **-0.0050**, havuzlanmış std
**0.0319** → **anlamlı değil**. Task 3.2'nin ham ölçümü ("DUR") confound'lardan
kaynaklanıyordu — adil ölçüm hiçbir varyantın diğerinden ayırt edilemediğini gösteriyor.

**Mekanik sonuç: "GENİŞLET" satırı.** Nihai karar insana bırakılmıştır — bkz. `plan.md`
★ KARAR NOKTASI ve `results/confound_check.md`.

**H2 güncellemesi:** V5@30584 (0.7983) > V2 (0.7773) — yönsel olarak sağlandı, ama bu da
istatistiksel anlamlılık testi değil (V2'nin std'si 0.031, örtüşme büyük).

---

## Faz 4: Flatten + Tek Katman (1.5 gün) — OPSİYONEL

- [ ] **4.1** Tam yıldız-graf indirgeme + tek katmanlı attention
  - AUROC **ve çıkarım süresi** karşılaştırması; O(b^k)→O(m) ölçülmüş rakamlarla
  - ⚠️ L boyutunda — başlarken 2 alt göreve böl (graf inşası / model)
  - Başarısız olursa makale yine yazılır, "tek katman" iddiası düşer

---

## Faz 5: Rapor (0.5 gün)

- [ ] **5.1** `results/FEASIBILITY_REPORT.md` — H1–H4 için ✅/❌/⚠️, tablolar, figürler
  - **Negatif bulgular ve sınırlamalar açıkça yazılmalı**
  - Hedef venue önerisi

### ✅ Checkpoint C
- [ ] Tüm hipotezler cevaplandı, karar gerekçelendirildi
- [ ] **İnsan onayı: makale yazımına geç?**

---

## Hipotezler (Takip Tablosu)

| # | Hipotez | Durum |
|---|---|---|
| H1 | Seçilmiş k=3 shortcut'lar hem baseline'ı hem filtresiz k=2'yi geçer | ❌ **SAĞLANMADI (adil testle)** — V5@30584,bs=16 (0.7983) V1'i (0.8034) geçemedi, ama fark istatistiksel olarak anlamsız (havuzlanmış std 0.0319 > fark 0.0050). "Geçemedi" değil, "ayırt edilemiyor" |
| H2 | Kazanç k'dan değil **seçim**den gelir (V5 > V2) | ⚠️ **YÖNSEL SAĞLANDI, anlamlılık testi yok** — V5@30584 (0.7983) > V2 (0.7773), ama fark std içinde olabilir |
| H3 | Filtreli versiyonda ters-U tepesi daha geç gelir | ⬜ Task 3.3 koşulmadı — skor cache'i hazır (Task 3.5), sweep artık ucuz |
| H4 | Tek katman + flatten ≈ veya > k-katmanlı GNN | ⬜ Faz 4 opsiyonel, Karar Noktası'na bağlı |

> ✅ **Faz 3.5 (Task 3.4 + 3.5) tamamlandı (2026-09-01)** — adil karşılaştırma (aynı kenar
> bütçesi + batch_size) yapıldı. Sonuç: V5, V1'den istatistiksel olarak ayırt edilemiyor —
> "filtreleme kötü" değil, "bu görevde/örneklem büyüklüğünde hiçbir varyant ayırt
> edilemiyor" (R3/R11). Mekanik karar tablosu **"GENİŞLET"** satırına işaret ediyor.
> Ayrıntı: `results/confound_check.md`, `tasks/plan.md` ★ KARAR NOKTASI.

---

## Açık Sorular (plan.md §8)

- [ ] Faz 4 bu turda mı, tam çalışmaya mı ertelensin?
- [ ] İkinci veri seti baştan mı planlansın, R4 tetiklenirse mi eklensin? (öneri: tetiklenirse)
- [ ] Hedef venue: KDD/CIKM vs TMLR (feasibility'yi değiştirmez, sonrasını belirler)

### ✅ Karara bağlandı
- **Semantik filtre:** kosinüs + korelasyon hibriti (feasibility); öğrenilebilir skorlayıcı → tam çalışma. Ağırlık ayarı sonraya.
- **Donanım:** Ryzen 5 2600X / RX 9060 XT / ROCm; kod M2'de yazılabilir.
