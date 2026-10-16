# Plan — Temporal-Güvenli Attribute Promotion (Reification) on RelBench

> **Durum:** TASLAK, koşulmadı. Oluşturma: 2026-09-10.
> Bu, `tasks/plan.md`'de kapanan ER-güdümlü shortcut çalışmasının **devamı değil**,
> yeni bir çalışmadır. Altyapı yeniden kullanılır (bkz. `kapanis.md` §6), sonuçlar değil.

---

## 0. Gate (koşudan önce sabitlendi)

**Birincil hipotez (R1):** RelBench'in temporal task'ında, auGraph-tarzı skorla seçilmiş
**tek bir kategorik kolonun** düğüme promote edilmesi, V0 baseline'ı istatistiksel olarak
anlamlı biçimde geçer.

**Karar kuralı — koşudan ÖNCE sabitlenmiştir, post-hoc değiştirilemez:**

| Öğe | Değer |
|---|---|
| Test | Paired (seed-eşleşmeli) tek-yönlü t-testi |
| Seed | 5 sabit seed, V0 ile **aynı** seed'ler (Karar D6) |
| α | 0.05, **düzeltmesiz** — yalnızca birincil kolon için |
| Birincil kolon | Skor sıralamasında **1. sıradaki** kolon; Görev 2 bitmeden ilan edilir |
| Diğer kolonlar | **Keşifsel** — p raporlanır, gate'i AÇMAZ |
| Metrik | Test AUROC, `driver-top3` |

**Gate kapanırsa:** çalışma negatif bulgu olarak kapatılır. m-sweep, ek veri seti,
confound avı **yoktur** — kapanan çalışmanın en pahalı dersi buydu.

---

## 1. Konum (literatür, 2026-09-10 taraması)

| Çalışma | Mekanizma verdi mi | RelBench | Temporal | Boşluk |
|---|---|---|---|---|
| auGraph (VLDB TaDA 2025) | **Evet** — attribute promotion + 4 skor | ✗ | ✗ | Kendi sonuç bölümü: "extend to temporal relational data" |
| RDB2G-Bench (NeurIPS 2025) | ✗ | ✓ | ✓ | Ek E.1: "dummy tables ... excluded ... promising direction for future work" |
| Cheng & Luo (arXiv 2606.08491) | ✗ (filtering + edge injection) | ✓ | ✓ | Reification ekseni yok |
| 4DBInfer (NeurIPS 2024) | "dummy table" adını verdi | ✗ | ✗ | Sistematik seçim kriteri yok |
| AutoG (ICLR 2025) | Evet (LLM ile) | ✗ | ✗ | Mekanizma analizi değil, otomasyon |

**İddia edilen boşluk:** RelBench'in *temporal* task'larında reification'ın kontrollü
ölçümü + **zaman-kısıtına saygılı** bir promotion skoru. auGraph'ın dört skorunun
hiçbiri temporal değildir (`s_MI` tam join üzerinden hesaplanır = RelBench'te sızıntı).

**Referans etki büyüklükleri (`driver-top3`, farklı setup'lar — doğrudan kıyaslanamaz,
yalnızca "bu alanda ne kadar hareket var" için):**
- RDB2G-Bench: AR2N 78.11 → Best 81.88 (FK seçimi + Row2Node/Edge ile)
- Cheng & Luo: Base 81.48 → FullFilter 84.66 (filtreleme ile)
- Bizim V0: 79.94 ± 1.87

---

## Görev 0 — Sızıntı denetimi ✅ KAPANDI (2026-09-10)

**Sonuç: örnekleme düzeyinde temporal sızıntı YOKTUR. `temporal_sampler.py`
DEĞİŞTİRİLMEZ.** Teslim: `tests/test_reification.py` (3 test, YEŞİL).

### Bulgular

**S1 — cutoff çok-hoplu örneklemede kaymıyor.** `seed_times` `_sample_batch`'te bir kez
hesaplanır (satır 196) ve her hopta değiştirilmeden geçirilir (satır 230). `frontier_seed`
yol boyunca **köken seed'in** batch indeksini taşır (satır 190, 277). Dolayısıyla
`cutoff = seed_times[flat_seed_idx]` her hopta orijinal seed'in zamanıdır — docstring'in
iddiası doğrulandı. *(Bu aynı zamanda kapanan shortcut çalışmasında bu yönde bir bug
olmadığını da doğrular.)*

**Şüphelenilen yolun gerçek anatomisi — ilk teşhisten farklı:** `attr:British → drivers`
hopunda filtre gerçekten atlanır, ama sebebi reify düğümü değil: rel-f1'de `drivers`,
`constructors`, `circuits` tablolarının `time_col`'u zaten `None`'dır. Ve bu sızıntı
değildir, çünkü `driver_B`'nin kendisinde zamana bağlı bilgi yoktur (isim, doğum
tarihi, milliyet). Gelecek bilgisi ancak **3. hopta** `results`/`standings`/`qualifying`'e
inildiğinde devreye girer — ve orada `dst_time` DOLUDUR, cutoff hâlâ orijinal seed'in
zamanıdır, filtre **uygulanır ve tutar**. Gerçek rel-f1 + gerçek `driver-top3` train
seed'leriyle davranışsal olarak doğrulandı: **sıfır ihlal**.

**⛔ Reify düğümüne `time` ATANMAZ.** (İlk taslaktaki `time = -inf` fikri iptal.)
Davranışı değiştirmez (`dst_time <= cutoff` zaten hep doğru olur) ama `batch[nt].time`
modele anlamsız bir feature olarak akar.

### Testin geçerliliği nasıl kanıtlandı

- **Mutasyon testi:** `temporal_sampler.py`'nin geçici kopyasında `cutoff` sonsuza
  sabitlendi → test anında KIRMIZI, batch başına binlerce ihlal (en büyük fark ~15.5 yıl).
  Dosya geri yüklendi, byte-identical.
- **3 hop kullanılır, 2 değil.** 2 hop'ta `driver_B`'ye ulaşılır ama zaman damgasız
  olduğu için ölçülebilir ihlal görünmez — test **vacuously** yeşil çıkardı.
- **Vacuity sigortası:** `test_reify_node_reaches_other_rows_of_same_table` — reify
  düğümüne gerçekten ulaşıldığını ve üzerinden seed olmayan `drivers` satırlarına
  inildiğini ayrıca iddia eder. Bu olmadan asıl testin yeşili hiçbir şey kanıtlamaz.

### ⚠️ Kalan risk: sızıntı DEĞİL, confound (Görev 3.5'e taşındı)

`attr:British` düğümü **857 sürücünün 42'ye 1 sıkıştırılmış toplama noktasıdır** ve her
batch'te çok daha fazla farklı seed'den gradyan alır. `drivers`/`circuits`'in zaten
taşıdığı transdüktif etkiyle **cinsi aynı, derecesi farklı**: "British sürücüler genelde
top-3 yapar mı" gibi **zaman-agnostik bir popülasyon istatistiğini** ezberleme kapasitesi
ciddi biçimde artar ve o istatistik test dönemini de içerir.

Düzeltme **önerilmez**: mesaj geçişini maskelemek `model.py`'yi değiştirmeyi gerektirir
(D1 ihlali); ayrıca yalnızca V_R1'de düzeltmek karşılaştırmayı asimetrik yapıp yeni bir
confound doğurur (D5). Doğru hamle düzeltme değil **ölçüm** → Görev 3.5.

### Ortam notu

Bu macOS makinesinde `.venv` eksikti. Kuruldu: `torch_geometric>=2.8.0`, `pytest>=9.0`
(saf Python; `pyg-lib` gerekmez — sampler onu bilinçli by-pass eder). **`pytorch-frame`
KURULMADI**; test onsuz kurgulandı (minimal `HeteroData` elle kurulur, `data[nt].tf`
yerine dummy tensor — sampler `tf`'ye yalnızca son montajda `n_id` ile indeksler).
relbench 3.0.1 API: `relbench.datasets` yok; `load_dataset("stanford-star/relbench-v1/rel-f1")`
+ `.load_task(...)`.

---

## Görev 1 — `attribute_promotion.py` (mekanizma) ✅ KAPANDI (2026-09-10)

**Teslim:** `experiments/attribute_promotion.py` (259 satır) + `tests/test_reification.py`
(12 test, YEŞİL; tüm depo 24 passed, mevcut testler bozulmadı).

### Q4 cevabı: `model.py` DEĞİŞTİRİLMEDİ, gerekmedi (Karar D1 korundu)

**Sorun:** `model.py:44-51` `HeteroEncoder`'ı `data.node_types`'ı gezip **HER** tip için
`torch_frame` ResNet kurar; `tf`'si olmayan bir tip `AttributeError` ile patlar.

**Çözüm — RelBench'in kendi konvansiyonu (kendi yolumuzu icat etmedik):**
`make_pkey_fkey_graph` feature'sız tablolara sabit `__const__` numerical kolonu verir
(`relbench/modeling/graph.py:100`, `drop_tensor_frame_columns:39-46`). Aynısı yapıldı:
tek `__const__` kolonu (hepsi 1.0) + eşleşen `col_stats`. Encoder kurulur, çıktısı tüm
reify düğümleri için **aynı sabit vektördür** → "feature yok" semantiği korunur.
Düğüm kimliği `model.py`'nin **zaten var olan** `shallow_list` parametresiyle
öğrenilebilir embedding'den gelir.

**Ampirik kanıt (tek forward + backward):**
```
encoder icinde reify var mi: True | shallow embedding: Embedding(42, 128)
temporal_encoder'da reify var mi (OLMAMALI): False
FORWARD OK. pred.shape = (16, 1) finite: True
loss = 0.773 | reify embedding grad nonzero satir: 8
```
Mesaj geçişi yolu ölü değil — reify embedding gerçekten gradyan alıyor.

### Graf istatistikleri (rel-f1, `drivers.nationality`)

| | Değer |
|---|---|
| Node type | `attr_drivers_nationality` |
| Düğüm | **42** (= nunique) |
| `value_of` / `rev_value_of` kenar | **857** / 857 (= satır sayısı) |
| `node_types` | 9 → 10 |
| `edge_types` | **26 → 28**, silinen ∅ |
| `data.validate()` | True |

### Metodolojik not: Görev 0'ın garantisi üretim koduna taşındı

`reified_data` fixture'ı artık `promote_attribute`'u çağırıyor — yani
`test_no_temporal_leakage` elle kurgu değil, **gerçek üretim kodu** üzerinde koşuyor.
Elle kurgu `manual_reified_data` olarak korundu ve
`test_production_code_matches_manual_construction` ikisinin kenar tensörlerinin
`torch.equal` olduğunu iddia ediyor.

### NaN politikası (karar, gerekçeli)

Varsayılan **`include_na=False`** — eksik değerli satır hiçbir düğüme bağlanmaz,
`__NA__` düğümü kurulmaz. Gerekçe: "eksik" bir kategori değildir; `__NA__` düğümü
"milliyeti bilinmeyen sürücüler" arası **yapay mesaj yolu** açar (Cheng & Luo'nun
"operational artifacts ... statistically active but causally irrelevant" uyarısı).
`include_na=True` keşifsel seçenek olarak mevcut. rel-f1 `drivers.nationality`'de eksik
değer yoktur; `test_na_policy_no_effect_on_relf1_nationality` bunu bekçilikle korur
(kolonda beklenmedik NaN çıkarsa kırmızıya döner).

### Ortam (sonradan onaylandı)

`.venv`'e kuruldu: `pytorch-frame==0.3.0` (**`torch_frame` DEĞİL** — ad çakışması tuzağına
düşülmedi) + `Pillow`, `sentence-transformers==6.0.1` + bağımlılıkları. İkisi de
`requirements.txt`'te **zaten deklare edilmişti** — eksik ortam onarımı, yeni bağımlılık
değil. `.cache/relbench_examples/rel-f1/materialized/` yazıldı (gitignore'lu).

---

## Görev 1 (orijinal tasarım notları)

auGraph §3.1'in birebir uyarlaması, RelBench `HeteroData` üzerinde:

Kolon `A`, tablo `T_i` için:
- `T_A := π_A(T_i)` — tekil değerler
- Her `a ∈ T_A` için bir düğüm; yeni node type `attr_{tablo}_{kolon}`
- Her satır `r ∈ T_i` için kenar `(v_a, v_r)` ve ters yönü
- Edge type: `('attr_{tablo}_{kolon}', 'value_of', '{tablo}')`

**Kısıtlar:**
- `model.py` ve `text_embedder.py` **değiştirilmez** (Karar D1). HeteroGraphSAGE
  `edge_types`'ı kurulumda dinamik okur — `graph_with_shortcuts.py` bunu zaten kanıtladı.
- Reify düğümlerinin **feature'ı yoktur**; öğrenilebilir embedding ile başlatılır
  (4DBInfer ve auGraph ikisi de böyle yapar).
- Orijinal kolon `T_i`'de **kalır** — promotion ekler, çıkarmaz (auGraph §3.1).
  Bu, "yeni bilgi mi yoksa yeniden düzenleme mi?" sorusunu ayırmak için gerekli.

---

## Görev 2 — `promotion_scoring.py` (temporal-güvenli skorlar)

auGraph §3.2'nin dört skoru, **zaman kısıtı altında** yeniden tanımlanmış.

| Skor | auGraph tanımı | Bizim uyarlama |
|---|---|---|
| `s_MI` | Tam join `T_1 ⋈ ... ⋈ T_train` üzerinde MI | **YALNIZCA `task.get_table("train")`** — tam join RelBench'te sızıntıdır |
| `s_ent` | Entropy gain, d-hop komşuluk | Aynı, ancak komşuluk `seed_time` kısıtlı |
| `s_dis` | Path disagreement | Aynı, train düğümleri arası |
| `s_GNN` | GNN gain (V0'da eğitilmiş model, sabit) | Aynı — en pahalı, en son |

**Not:** auGraph'ın kendi bulgusu, `s_ent`'in "hiçbir zaman performansı düşürmeyen",
en robust skor olduğu; `s_GNN` en yüksek performansı verdi ama en pahalı. `s_MI`
tabular'da en iyiydi. Sıralama farklı skorlarda farklı çıkarsa bu **raporlanır**,
gizlenmez — auGraph'ta da farklı çıktı.

**Sızıntı testi:** `tests/test_reification.py::test_score_uses_train_only`.

**Çıktı:** rel-f1'in tüm kategorik kolonları için skor tablosu →
`results/promotion_scores.md`. Aday kolonlar (2026-09-05 şema dökümünden):

| Kolon | Tablo | nunique | Satır |
|---|---|---|---|
| `drivers.nationality` | drivers | 42 | 857 |
| `constructors.nationality` | constructors | 24 | 211 |
| `circuits.country` | circuits | 35 | 77 |
| `results.statusId` | results | 125 | 20.323 |
| `races.name` | races | 38 | 820 |
| `races.year` | races | 60 | 820 |

⚠️ **Birincil kolon bu tablodan, skor sırasına göre seçilir — sezgiyle değil.**
Cheng & Luo'nun bulgusu gerekçedir: *"variance is not predictive signal in RDBs;
many high-variance attributes are operational artifacts that are statistically
active but causally irrelevant to the label."*

---

## Görev 3 — Birincil koşu (gate)

> ### ⚠️ ZORUNLU: `shallow_list` geçilmeli
> Koşu sürücüsü `Model(..., shallow_list=[attr_type])` geçmek **zorundadır**. Geçmezse
> reify düğümleri tüm koşu boyunca aynı sabit `__const__` vektörünü taşır — düğüm
> kimliği hiç öğrenilmez ve **mekanizma sessizce etkisizleşir**. Bu durumda gate
> "reification işe yaramadı" der, oysa reification hiç devreye girmemiştir.
> Görev 1'in `__const__` çözümünün doğal sonucudur; unutulması en olası hata budur.

- V0 (0 promotion) vs. V_R1 (birincil kolon promote edilmiş)
- 5 sabit seed, `batch_size=16` **eşit** (kapanan çalışmanın C1 confound'u)
- Her seed **ayrı OS sürecinde** (`run_single_seed.py` deseni — bozulmaz)
- Çıktı: `results/reification.json` + `results/reification_table.md`
- §0'daki karar kuralı uygulanır.

**Not:** V0 yeniden koşulur, `baseline.json`'daki değer kullanılmaz — bu farklı bir
graf kurulumudur ve eski JSON'lar dondurulmuş kayıttır (CLAUDE.md).

---

## Görev 3.5 — Dondurulmuş embedding ablation'ı (gate AÇILIRSA zorunlu)

**Neden:** Görev 0'ın kalan riski. Kazanç "daha iyi yapı"dan mı yoksa "daha yoğun
güncellenen bir global popülasyon prior'ı"ndan mı geliyor — bu ayrım yapılmadan
V_R1'in kazancı yorumlanamaz. Kapanan çalışmanın `batch_size` dersi (C1) birebir
tekrar ediyor: **mekanizma sanılan şey, aslında optimizasyon artefaktı olabilir.**

**Kurulum:** V_R1 ile aynı, tek fark — reify düğümlerinin embedding'i **dondurulmuş
rastgele** (öğrenilmez). `model.py` **değiştirilmez** (D1). Görev 1'in bulduğu
doğal kanca:

```python
model.embedding_dict[attr_type].weight.requires_grad_(False)
```

**Yorum tablosu (koşudan ÖNCE sabit):**

| Sonuç | Yorum |
|---|---|
| Kazanç hayatta kalır | Etki **yapısaldır** — mesaj geçişi yolu gerçek katkı sağlıyor |
| Kazanç kaybolur | Etki **popülasyon prior'ı ezberidir** — yapısal iddia düşer, bulgu negatif olarak raporlanır |
| Kısmen kalır | Her iki bileşen de var; oran raporlanır, abartılmaz |

Bu tablo `verify_confounds.py` desenini izler (kararlar koşudan önce yazılır,
post-hoc rasyonalizasyona karşı).

---

## Görev 4 — Keşifsel kolonlar (gate açıksa VEYA kapalıysa; her hâlükârda raporlanır)

Kalan adaylar tek tek, aynı protokol. Ardından **çok-kolonlu** koşu: auGraph'ın
iteratif greedy'si (§3.3) — en yüksek skorlu kolonu promote et, skorları yeniden
hesapla, tekrarla; budget `k` ve erken durdurma eşiği `τ` ile.

**auGraph'ın uyarısı kaydedilmiştir:** "All-promote" hem relational hem tabular
kurulumda baseline'ın **altında** kaldı (Tablo 1: REG 0.734 → All-promote 0.668).
Yani hepsini promote etmek beklenen sonuç değildir; iyiye/kötüye gidiş raporlanır.

---

## Kapsam dışı (bu çalışma)

- **Shortcut enjeksiyonu ile birleştirme** — sonraki faz. Kullanıcı 2026-09-10'da
  onayladı: sırayla. Tek değişken kuralı (D5).
- Diğer veri setleri (rel-stack/rel-trial/rel-hm) — 16 GB kısıtı ve kapanan
  çalışmanın profillenmemiş darboğazı hâlâ açık.
- Filtering (Cheng & Luo ekseni) — ayrı ve tamamlayıcı bir eksen, karıştırılmaz.
- Kapanmış fazların yeniden koşulması.

---

## Riskler

| Risk | Değerlendirme |
|---|---|
| **Alan hızlı doldurulacak** | Gerçek. RDB2G-Bench boşluğu ilan etti; Kumo.AI/KAIST kapatabilir. Karşı hamle: dar kapsam, hızlı gate, temporal açıya odaklan |
| **auGraph önceliği** | Mekanizma onlarındır ve öyle atıflanacak. Bizim iddiamız temporal uyarlama + RelBench ölçümü olmalı, "reification'ı biz bulduk" değil |
| **Sızıntı** | Görev 0 ile ele alınıyor. Kapanırsa çalışma yeniden şekillenir |
| **Etki gürültüde kaybolur** | 42 düğüm + 857 kenar küçük bir müdahale. Ama maliyet de düşük; gate hızlı kapanır |
