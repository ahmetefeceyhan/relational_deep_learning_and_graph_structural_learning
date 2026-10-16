# Kapanış Raporu — ER-Güdümlü Pre-Hoc k-Hop Shortcut Enjeksiyonu

> **Durum:** ÇALIŞMA SONLANDIRILDI (2026-09-05)
> **Karar:** Ana hipotez doğrulanmadı; plan.md §0'daki gate ("Bu doğrulanmazsa makale
> yazılmaz") tetiklendi. Feasibility deneyi amacını yerine getirdi — sonucu negatif.

---

## 1. Test edilen hipotez

**H1 (ana):** RelBench'te, effective-resistance + semantik skorla **seçilmiş** k=3
shortcut kenarları, hem (a) shortcut'sız baseline'ı hem de (b) filtresiz k=2
shortcut'ları (Cheng & Luo mekanizması) geçer.

**Alt hipotezler:** H2 (seçim > derinlik), H3 (ters-U, filtrelide daha geç düşüş),
H4 (tek katman + düzleştirme ≈ k-katmanlı GNN).

**Veri seti gerekçesi:** `rel-f1` bilinçli olarak *tez lehine* seçildi —
`drivers → results → races → circuits` 3-hop zinciri mevcut, yani Cheng & Luo'nun
sabit 2-hop mekanizmasının yapısal olarak erişemediği, bizim k=3 taramamızın
erişebildiği bir sinyal var. Bu, hipotez için **en elverişli saha**ydı.

---

## 2. Nihai sonuçlar

### 2.1 Adil karşılaştırma (Faz 3.5 — confound'lar kapatılmış)

Tüm koşular 5 seed, `driver-top3`, test AUROC:

| Konfigürasyon | Kenar | batch_size | Test AUROC |
|---|---|---|---|
| V0 baseline | 0 | 16 | **0.7994 ± 0.0187** |
| V1 filtresiz k=2 (Cheng & Luo) | 30,584 | 16 | **0.8034 ± 0.0203** |
| V5 hibrit filtreli k=3 | 30,584 | 16 | **0.7983 ± 0.0246** |

Üç değerin tamamı **0.005 aralığında**, seed-içi std ise ~0.02. V5−V1 farkı −0.0050,
havuzlanmış std 0.0319 — farkın büyüklüğü gürültünün altıda biri.

**Hüküm: H1 SAĞLANMADI.** Bu bir "az farkla kaybetme" değil; shortcut enjeksiyonu
(filtreli veya filtresiz) ölçülebilir bir etki üretmiyor.

### 2.2 Ham varyant matrisi (Faz 3.2 — confound'lu, yalnızca kayıt için)

| Varyant | k | Filtre | m | Kenar | Test AUROC |
|---|---|---|---|---|---|
| V0_baseline | — | — | — | 0 | 0.7853 ± 0.0233 |
| V1_cheng_luo | 2 | none | — | 30,584 | 0.8034 ± 0.0203 |
| V2_naive_k3 | 3 | none | — | 3,867,463 | 0.7773 ± 0.0310 |
| V3_er_filtered | 3 | er_topm | 250 | 250 | 0.7899 ± 0.0278 |
| V4_semantic_filtered | 3 | semantic_topm | 250 | 250 | 0.7745 ± 0.0378 |
| V5_hybrid | 3 | hybrid_topm | 250 | 250 | 0.7763 ± 0.0282 |

⚠️ Bu tablo **doğrudan yorumlanamaz** — bkz. §3.

### 2.3 Alt hipotezlerin durumu

| Hipotez | Durum | Gerekçe |
|---|---|---|
| H1 | ❌ SAĞLANMADI | §2.1 |
| H2 | ⚠️ Teknik olarak sağlandı, içi boş | V5 (0.7983) > V2 (0.7773), ancak V2 3.87M kenar enjekte edip grafı boğan bir straw-man. "Grafı mahvetmemek, mahvetmekten iyidir" bir bulgu değil. |
| H3 | ⛔ TEST EDİLMEDİ | m-sweep (Task 3.3) askıda kaldı. Ayrıca m=250 ile m=30,584 arasında monoton eğilim bile yok — ters-U'nun tepesini aramak için önce bir eğri gerekir, elde düz gürültü var. |
| H4 | ⛔ TEST EDİLMEDİ | Plan gereği H1'den sonraya konmuştu; kapı açılmadı. |

---

## 3. Metodolojik ana bulgu — confound temizliği sonucu tersine çevirdi

**Bu, çalışmanın en aktarılabilir çıktısıdır.**

Faz 3.2'nin ham tablosu (§2.2) yüzeysel bakışta V1'in V0'ı **+0.018 AUROC** geçtiğini
gösteriyordu. Faz 3.5 doğrulaması bu kazancın **sahte** olduğunu ortaya çıkardı:

1. **C1 — batch_size confound'u:** V1 `bs=16` ile koşmuştu (~850 gradyan güncellemesi),
   diğer tüm varyantlar `bs=512` ile (~30 güncelleme) — **28× eşitsizlik**.
   V0 aynı `bs=16` ile yeniden koşulunca 0.7853 → **0.7994**'e çıktı. Yani V1'in
   üstünlüğünün neredeyse tamamı optimizasyon bütçesinden geliyordu, mekanizmadan değil.
2. **C2 — kenar bütçesi confound'u:** V1 30,584 kenar enjekte ederken V3/V4/V5 yalnızca
   250 kenar enjekte ediyordu. Karşılaştırma yapısal olarak adaletsizdi.
3. **C3 — istatistiksel güç:** 6 varyant arasındaki hiçbir AUROC farkı havuzlanmış
   std'yi (0.0347) aşmıyordu.

Her iki confound aynı anda kapatıldığında (V5 @ m=30,584, bs=16) sonuç düzleşti.
Kritik nokta şu: **Faz 3.5, Faz 3.2'nin "V5 < V1 → DUR" hükmünü geçersiz kıldı —
ama yerine "H1 doğruydu" değil, "ortada ölçülecek sinyal yok" sonucunu koydu.**
DUR kararının *sebebi* değişti, sonucu değişmedi.

Yorum tabloları koşudan **önce** plan.md'de sabitlenmişti (post-hoc rasyonalizasyona
karşı önlem) — `experiments/verify_confounds.py`.

---

## 4. Ölçek duvarı (Faz 6)

Kapsam genişletmesi hipotez hakkında **sıfır** bilgi üretti; yalnızca yöntemin gerçek
ölçekte pratik olmadığını gösterdi.

| Veri seti | Satır | V0 baseline | V4_semantic_filtered |
|---|---|---|---|
| rel-f1 | 74,063 | 0.7853 ± 0.0233 | 0.7745 ± 0.0378 (tam matris mevcut) |
| rel-stack | 4,247,264 | **0.9061 ± 0.0006** | ❌ `ValueError: cannot convert to 'int64'-dtype NumPy array with missing values` |
| rel-trial | 5,434,924 | **0.6573 ± 0.0039** | ❌ 14,400 sn (4 sa) zaman aşımı |
| rel-hm | 16,664,809 | **0.6838 ± 0.0027** | ❌ 14,400 sn (4 sa) zaman aşımı |

- **rel-stack:** muhtemelen küçük bir bug — nullable fkey sütununda `NaN`
  (`shortcut_injection.build_typed_adjacency` içindeki `to_numpy(dtype=np.int64)`).
  rel-f1'in tüm fkey'leri dolu olduğu için hiç tetiklenmemişti. **Doğrulanmadı.**
- **rel-trial / rel-hm:** bug değil, **mimari sonuç**. `MAX_ANCHORS=1000`'e indirilmiş
  olmasına rağmen k=3 aday taraması + çift-yönlü skorlama hattı 4 saatte bitmiyor.
  Darboğazın hangi alt adımda olduğu profillenmedi.
- **Not:** En büyük 3 veri seti (rel-avito / rel-amazon / rel-event) kaynak kısıtı
  nedeniyle zaten baştan kapsam dışı bırakılmıştı.

---

## 5. Sonlandırma gerekçesi

Üç bağımsız sebep — her biri tek başına yeterli:

1. **Ana hipotez en elverişli sahada düz çıktı.** rel-f1 tam da tezin ön koşulunu
   (3-hop zincir) sağladığı için seçilmişti. Confound'lar kapatılmış, kenar bütçesi
   eşitlenmiş, 5 seed'lik koşuda üç varyant 0.005 içinde. Elverişli sahada çıkmayan
   sinyalin başka sahada çıkmasını beklemek için gerekçe yok.
2. **Mekanizma ölçekte çalışmıyor.** 4M+ satırda skor ısıtma hattı bitmiyor. Timeout'u
   artırmak rel-hm için muhtemelen yetmez; yetse bile "yöntem gerçek ölçekli veride
   pratik değil" hakemin ilk itirazı olur.
3. **16 GB RAM kısıtı bağlayıcı ve aşılamadı.** Pagefile genişletme, RAM bekçileri,
   pause/resume, metin kırpma — bunların tamamı deneyi *koşturabilmek* için harcanan
   mühendislik; bilimsel soruya katkısı sıfır.

**Değerlendirilip reddedilen tek açık kapı:** m-sweep (H3'ün ters-U tepesi m=250 ile
m=30,584 arasında olabilir). Reddedilme sebebi: mevcut noktalar arasında monoton eğilim
yok, hepsi gürültü içinde savruluyor; ayrıca çıksa bile §4 nedeniyle ikinci bir veri
setinde teyit edilemez.

---

## 6. Elde kalan varlıklar

**Aktarılabilir bilimsel çıktı:**
- **Negatif bulgu:** "ER + semantik skorlu k=3 shortcut enjeksiyonu RelBench'te
  ölçülebilir kazanç vermiyor" — 5 seed, confound-kontrollü.
- **Metodolojik bulgu (§3):** confound kontrolü olmadan aynı deney sahte bir +0.018
  kazanç gösteriyordu. Bu, shortcut/graf-augmentasyon literatüründeki karşılaştırmalar
  için genellenebilir bir uyarı.
- 3 yeni veri setinde doğrulanmış V0 baseline'ları (rel-stack/rel-trial/rel-hm).

**Yeniden kullanılabilir kod/altyapı:**
- `experiments/verify_confounds.py` — pre-registered yorum tablolarıyla confound
  doğrulama deseni (487 satır).
- `TemporalHeteroLoader` — ROCm/Windows için saf-Python PyG `NeighborLoader` ikamesi.
- RAM bekçisi (fiziksel+swap), pause/resume, partial-results resume mekanizmaları.
- ER için sparse Cholesky çözücü (dense L⁺ materyalize etmeden kesin hesap).

**Uygun yayın formatı:** Tek başına ana konferans makalesi değil. Workshop notu, ya da
başka bir çalışmanın "neden bu yolu seçmedik" bölümü.

---

## 7. Çalışma yeniden açılırsa — bilinen açık uçlar

Bu bir devam planı **değildir**; yalnızca bilginin kaybolmaması içindir.

1. rel-stack `int64`/NaN hipotezi doğrulanmadı (muhtemelen 1-2 saatlik düzeltme).
2. rel-trial/rel-hm darboğazı profillenmedi — semantic embedding hesabı mı,
   `find_k_hop_candidates` k=3 taraması mı, `compute_type_correlations` mı?
3. Task 3.3 m-sweep hiç koşulmadı.
4. H4 (tek katman + düzleştirme) hiç test edilmedi — H1'den bağımsız olarak da
   sorulabilecek ayrı bir sorudur.

---

*Kaynak veriler: `results/confound_check.md`, `results/variants_table.md`,
`results/multi_dataset_table.md`, `results/baseline.json`. Ayrıntılı seyir defteri:
`tasks/progress.md`.*
