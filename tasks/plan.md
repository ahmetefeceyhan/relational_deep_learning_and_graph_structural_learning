# Feasibility Deney Planı — ER-Güdümlü Pre-Hoc k-Hop Ego-Graph Flattening

> **Amaç:** Makaleyi yazmadan önce, tezin kalbini **ucuza ve hızlıca** test etmek.
> **Süre hedefi:** ~1 hafta (5–7 çalışma günü)
> **Karar noktası:** Bu deney "devam / dur / pivot" kararını verecek. Makale yazımı bu deneyin sonucuna bağlıdır.

---

## 0. Bu Deneyin Cevaplayacağı Tek Soru

> **H1 (ana hipotez):** RelBench'te, effective-resistance + semantik skorla **seçilmiş** k=3 shortcut'lar, hem (a) shortcut'sız baseline'ı hem de (b) filtresiz k=2 shortcut'ları (Cheng & Luo'nun mekanizması) geçer.

Bu doğrulanmazsa makale yazılmaz. Doğrulanırsa tam ölçekli çalışmaya geçilir.

**Alt hipotezler:**
- **H2 (seçim > derinlik):** Kazancın kaynağı k'yı büyütmek değil, *seçim*tir. Yani `k=3 filtreli > k=3 filtresiz`. Bu, hakemin "3-hop sadece daha fazla gürültü getirmez mi?" itirazının cevabıdır.
- **H3 (ters-U):** Filtresiz shortcut sayısı arttıkça performans önce artıp sonra düşer (Cheng & Luo'nun gözlemi). Filtreli versiyonda bu düşüş **daha geç** başlar.
- **H4 (düzleştirme):** Tek katmanlı attention + flatten graf, k-katmanlı GNN'e yakın veya daha iyi sonuç verir.

> ⚠️ **H4 en cesur iddiadır ve en kırılgan olanıdır.** Bu yüzden plana Faz 4'te, *ana hipotez doğrulandıktan sonra* konuldu. H4 başarısız olursa makale hâlâ yazılabilir (shortcut enjeksiyonu olarak), sadece "tek katman" iddiası düşer.

---

## 1. Neden `rel-f1` — Doğrulanmış Gerekçe

| Kriter | Durum | Kanıt |
|---|---|---|
| Boyut | **74.063 satır, 9 tablo, 67 kolon** | RelBench resmi dokümantasyonu |
| Donanım uyumu | 16GB RAM / M2 / CUDA yok için tek gerçekçi seçenek | Bkz. §2 donanım kısıtı |
| **3+ hop zincir var mı?** | ✅ **EVET — tezin ön koşulu sağlanıyor** | Aşağıdaki FK grafı |
| Hub düğüm var mı? | ✅ `races` ve `drivers` çoklu tablodan FK topluyor | Aşağıdaki FK grafı |
| Görev çeşitliliği | 2 sınıflandırma + 1 regresyon | `driver-top3`, `driver-dnf`, `driver-position` |

### rel-f1 FK Grafı (GitHub `provenance/f1.py`'den doğrudan doğrulandı)

```
circuits ──PK◄── races.circuitId
                   ▲  ▲  ▲  ▲
                   │  │  │  └── qualifying.raceId
                   │  │  └───── constructor_standings.raceId
                   │  └──────── constructor_results.raceId
                   └─────────── results.raceId, standings.raceId

drivers ──PK◄── results.driverId, standings.driverId, qualifying.driverId
constructors ──PK◄── results.constructorId, constructor_results.constructorId,
                     constructor_standings.constructorId, qualifying.constructorId
```

**Kritik gözlem — tezimizi doğrudan destekliyor:**

| Zincir | Derinlik | Neden önemli |
|---|---|---|
| `drivers → results → races → circuits` | **3-hop** | Pist özellikleri sürücü performansını etkiler ama 3 adım uzakta |
| `drivers → results → constructors → constructor_results → races` | **4-hop** | Takım performansı sinyali |
| `drivers → results → races ← qualifying → drivers` | 4-hop | Rakip sürücü etkileşimi |

> `driver-top3` görevinde hedef düğüm `drivers`. Pist bilgisi (`circuits`) **3-hop** uzakta. Cheng & Luo'nun sabit 2-hop mekanizması bu bilgiye **yapısal olarak erişemez**. Bizim k=3 taramamız erişir. Feasibility deneyi tam olarak bunu ölçüyor.

**Birincil görev:** `driver-top3` (binary classification, AUROC)
**İkincil görev (zaman kalırsa):** `driver-position` (regression, MAE) — sonucun görev tipine bağlı olup olmadığını görmek için

---

## 2. Donanım Kısıtı ve Sonuçları (Doğrulanmış)

### Hedef makine (deneyler burada koşacak)

```
AMD Ryzen 5 2600X (6C/12T) · Radeon RX 9060 XT (RDNA4, gfx1200) · 16 GB RAM · yüzlerce GB disk
```

**Doğrulanmış GPU durumu:**
- RX 9060 XT (**gfx1200**) **ROCm 7.0.2'den itibaren resmî olarak destekleniyor**; ROCm 7.2 ile AMD'nin CI test listesinde (day-0 destek, env-var override gerekmiyor).
- PyG için hazır ROCm wheel'leri mevcut: `Looong01/pyg-rocm-build` (en güncel sürüm: torch 2.13 / ROCm 7.14, py310–py314). `torch_scatter`/`torch_sparse` dahil.
- ⚠️ Bilinen sorun: `torch-sparse`'ın ROCm derlemesi bazı sürümlerde sorunlu. Wheel çalışmazsa kaynaktan derleme gerekebilir.

### Geliştirme makinesi (kod yazımı, hafif testler)

```
Apple M2 · 16 GB RAM · MPS var, CUDA yok · ~20 GB boş disk
torch 2.6.0 ✅ | numpy 2.5.2 ✅ | scipy 1.15.1 ✅
```

> **İş bölümü:** Kod bu makinede yazılıp küçük alt-graflarda (≤500 düğüm) test edilebilir; **tüm eğitim koşuları ve tam-graf hesapları hedef makinede** yapılır. Kod her iki ortamda da çalışmalı → cihaz seçimi (`cuda`/`rocm`/`mps`/`cpu`) parametrik olmalı, sabit kodlanmamalı.

**Planı şekillendiren üç sonuç:**

1. **Disk artık kısıt değil** (yüzlerce GB). Bu, R4 riskine karşı **ikinci bir veri seti eklemeyi mümkün kılıyor** — `rel-f1` düz sonuç verirse `rel-event`/`rel-trial` ile teyit edilebilir. Faz 0'daki disk kontrolü gevşetildi.
2. **GPU var ama ROCm** → CUDA-özel kod yazılmamalı. Eğitim süreleri M2'ye göre çok daha iyi olacağından **5 seed × 6 varyant bütçesi rahat**; gerekirse seed sayısı artırılabilir.
3. **16 GB RAM hâlâ bağlayıcı kısıt, ama çözümü var** → Effective resistance'ın naif hesabı O(n³) ve dense `L⁺` gerektirir; **74K düğümde imkansız** (74K² float64 ≈ 44 GB), GPU RAM'i de (RX 9060 XT: 8/16 GB) bunu kurtarmaz. Ancak `L⁺`'nin tamamı hiç gerekmiyor — `R_uv` bir `Lx=b` **sparse lineer sistem çözümü** olarak kesin (yaklaşıksız) hesaplanabilir (bkz. D3, §2.3). Bu, RAM'e tüm matrisi yüklemek yerine **sparse veri yapısı + tek seferlik faktörizasyon** kullanır — arama/skorlama sonucunu bozmaz, sadece bellek verimli hâle getirir. Faz 2 hâlâ planın en yüksek riskli bölümü (yeni yaklaşımın 74K düğümde pratikte ne kadar sürdüğü henüz ölçülmedi), donanım değişikliğinden **etkilenmeyen** tek risktir.

---

## 3. Mimari Kararlar

| # | Karar | Gerekçe |
|---|---|---|
| D1 | **Baseline'ı sıfırdan yazma, RelBench'in resmi GNN örneğini kullan** | Karşılaştırmanın adil ve tekrarlanabilir olması için. Kendi baseline'ımız zayıf olursa kazanç sahte çıkar. |
| D2 | **Shortcut'lar ön-işlemede (offline) üretilir, eğitimde değil** | Feasibility için yeterli; öğrenilebilir hale getirmek tam çalışmanın işi. Bu, deneyi 1 haftaya sığdırıyor. |
| D3 | **ER, sparse Cholesky çözücüyle KESİN hesaplanır; L⁺ hiçbir zaman dense materyalize edilmez** | 16 GB RAM'de dense L⁺ imkansız (74K² ≈ 44 GB), ama buna gerek yok: `R_uv = bᵀx` burada `x = L⁺b` bir `Lx=b` lineer sistem çözümüdür (`b=e_u-e_v` sparse vektör). `L` sparse (kenar sayısı kadar non-zero) → tek seferlik sparse Cholesky faktörizasyonu + sorgu başına ucuz çözüm. Yaklaşıklaştırma yok, arama sonucu bozulmaz. JL, Plan B'ye (hız gerekirse) indirildi. Bkz. §2.3 |
| D4 | **Şema-seviyesi meta-path taraması, tam örnek-seviyesi tarama değil** | Örnek-seviyesi (instance-level) tam vizyon; feasibility'de şema kalıplarıyla aday üretip *skorlamayı* örnek-seviyesinde yapmak yeterli. Maliyeti 10 kat düşürüyor. |
| D5 | **Her fazda tek bir değişken değişir** | Kazancın kaynağını izole edebilmek için. Aksi halde "neden kazandı?" sorusu cevapsız kalır. |
| D6 | **Sabit seed × 5 tekrar, ortalama ± std raporlanır** | `driver-top3` küçük bir görev (231 pozitif / 1.122 negatif örnek). Tek koşu gürültüsü yanıltır. **Bu görevde varyans yüksektir — tek seed'e asla güvenme.** |
| D7 | **Semantik filtre: feasibility'de kosinüs + korelasyon hibriti; öğrenilebilir skorlayıcı tam çalışmaya** | Nihai hedef öğrenilebilir bir skorlayıcı (uçtan uca eğitilen). Ancak feasibility'nin sorusu "skorlama işe yarıyor mu?" — "en iyi skorlayıcı hangisi?" değil. Sabit/parametresiz bir hibrit, sonucu yorumlamayı kolaylaştırır: kazanç varsa **skorlama fikrinden** gelir, skorlayıcının eğitiminden değil. Ayrıca ucuz ve hızlı. Bkz. §5 Task 3.1 ve §9. |
| D8 | **Cihaz seçimi parametrik** | Kod hem ROCm (hedef makine) hem MPS/CPU (geliştirme) üzerinde koşabilmeli. CUDA-özel çağrı yazılmayacak. |

---

## 4. Bağımlılık Grafı

```
Faz 0: Ortam + veri
   │
   ├── Faz 1: Baseline (shortcut YOK)          ◄── referans noktası
   │       │
   │       ├── Faz 2: ER skorlama altyapısı    ◄── EN YÜKSEK RİSK
   │       │       │
   │       └───────┼── Faz 3: Shortcut varyantları (ANA DENEY)
   │               │        │
   │               │        └── KARAR NOKTASI ★
   │               │                │
   │               │                └── Faz 4: Flatten + tek katman (opsiyonel)
   │               │
   │               └── Faz 5: Raporlama
```

**Sıralama mantığı:** En riskli iş (Faz 2, ER hesabı) mümkün olduğunca öne alındı — çünkü orada takılırsak plan B'ye geçmemiz gerekir ve bunu 5. günde değil 2. günde öğrenmek isteriz.

---

## 5. Görevler

### Faz 0: Ortam ve Veri Doğrulama

---

#### Task 0.1: Hedef makinede ROCm + PyG ortamını kur ve GPU'yu doğrula

**Açıklama:** Ryzen 5 2600X / RX 9060 XT makinesinde ROCm'li PyTorch, PyG ve RelBench kurulacak. **GPU'nun gerçekten kullanıldığı** teyit edilecek — sessizce CPU'ya düşmek bu deneyin en sinsi tuzağıdır.

**Kabul kriterleri:**
- [ ] `torch.cuda.is_available()` → `True` (ROCm'de de bu API kullanılır) ve `torch.cuda.get_device_name()` RX 9060 XT gösteriyor
- [ ] `import relbench, torch_geometric, torch_frame` hatasız
- [ ] **Küçük bir tensör çarpımı GPU'da koşuyor** ve CPU'dan hızlı (sağlık kontrolü)
- [ ] `rel-f1` indirildi, 9 tablonun tümü yükleniyor

**Doğrulama:**
- [ ] `rocm-smi` GPU'yu listeliyor
- [ ] `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` — veya `python experiments/device.py`
- [ ] `python -c "from relbench import load_dataset; d=load_dataset('stanford-star/relbench-v1/rel-f1'); print(d.get_db().table_dict.keys())"` → 9 tablo
  - ⚠️ **API DEĞİŞTİ (relbench 3.0.1):** Plan yazıldığında varsayılan `relbench.datasets.get_dataset('rel-f1')` artık **mevcut değil**. Yeni API HuggingFace tabanlı: `relbench.load_dataset("stanford-star/relbench-v1/rel-f1")`. `pip install relbench` en güncel sürümü çeker; requirements.txt buna göre güncellendi.
- [ ] Eğitim sırasında `rocm-smi` ile GPU kullanımı gözlendi (>%0)

**Bağımlılık:** Yok
**Dosyalar:** `experiments/setup.py`, `requirements.txt`, `experiments/device.py`
**Boyut:** S–M

> **Kurulum yolu (doğrulanmış):** RX 9060 XT = **gfx1200**, ROCm **7.0.2+** ile resmî destekli. PyG için hazır wheel: [`Looong01/pyg-rocm-build`](https://github.com/Looong01/pyg-rocm-build) (torch 2.13 / ROCm 7.14, py310–314) — `torch_scatter`/`torch_sparse` dahil.
>
> ⚠️ **Bilinen risk:** `torch-sparse`'ın ROCm derlemesi bazı sürümlerde sorunlu. Wheel çalışmazsa kaynaktan derle. **3 saatten fazla sürerse dur:** RelBench örneği `torch_sparse` olmadan da çalışabilir; onsuz devam etmeyi dene.
>
> 🚩 **Sessiz CPU düşüşü tuzağı:** ROCm kurulumu yarım kalırsa PyTorch hata vermeden CPU'ya düşer ve deney 10 kat yavaş koşar. Yukarıdaki GPU sağlık kontrolünü **atlamayın**.

---

#### Task 0.2: Şema grafını doğrula ve hop dağılımını ölç — ✅ TAMAMLANDI (2026-08-28, M2)

**Açıklama:** Planın §1'deki FK grafı iddiasını **kodla teyit et**. `driver-top3` hedef düğümünden (`drivers`) her tabloya olan minimum hop mesafesini ölç.

**Kabul kriterleri:**
- [x] `drivers`'tan tüm tablolara min-hop mesafe tablosu üretildi
- [x] **`circuits`'in 3-hop mesafede olduğu teyit edildi** (tezin ön koşulu) → ✅ doğrulandı
- [x] Her hop seviyesindeki (k=1,2,3,4) ortalama aday düğüm sayısı ölçüldü → `b^k` büyümesinin gerçek rakamı

**Doğrulama:**
- [x] Üretilen tablo `results/hop_distribution.md`'ye yazıldı
- [x] Manuel kontrol: 3-hop'ta `circuits` görünüyor mu? → **Evet, tam olarak 3-hop'ta.**

**Bağımlılık:** 0.1
**Dosyalar:** `experiments/schema_analysis.py`, `results/hop_distribution.md`
**Boyut:** S

**Sonuç (M2 üzerinde çalıştırıldı, GPU gerektirmiyor):**
- `drivers` → `qualifying`/`results`/`standings` = 1-hop
- `drivers` → `constructors`/`races` = 2-hop
- `drivers` → **`circuits`**/`constructor_results`/`constructor_standings` = **3-hop** ✅
- Örnek-seviyesi kümülatif fan-out tahmini: k=1 → 61.3, k=2 → 37.6, k=3 → **816.1** — 3-hop'ta aday sayısı gerçekten patlıyor, tezin öngördüğü davranış doğrulandı.
- Toplam satır sayısı 74.063 olarak teyit edildi (plan.md §1 rakamıyla birebir eşleşiyor).

> 🚩 **KRİTİK ERKEN SİNYAL:** Eğer 3-hop'ta anlamlı bilgi yoksa veya aday sayısı patlamıyorsa (b³ küçükse), problem tanımı bu veri setinde zayıf demektir. **Bu durumda dur ve veri setini yeniden değerlendir** — `rel-event` veya `rel-trial` daha derin şemalara sahip olabilir. Disk artık kısıt olmadığı için bu geçiş ucuzdur.
> **Sonuç: sinyal güçlü, durma gerekçesi yok — devam.**

---

### ✅ Checkpoint A: Ortam Hazır
- [ ] Veri yükleniyor, şema grafı doğrulandı
- [ ] 3-hop'ta gerçekten bilgi var (yoksa **DUR**)
- [ ] **İnsan onayı: devam?**

---

### Faz 1: Baseline

---

#### Task 1.1: RelBench resmi GNN baseline'ını çalıştır

**Açıklama:** `driver-top3` üzerinde RelBench'in resmi örnek GNN'ini (shortcut YOK) çalıştır. Bu, tüm karşılaştırmaların referans noktası. **Kendi kodumuzu yazmıyoruz** — resmi örneği kullanıyoruz (Karar D1).

**Kabul kriterleri:**
- [ ] 5 farklı seed ile çalıştı, her koşu tamamlandı
- [ ] Test AUROC ortalama ± std raporlandı
- [ ] Sonuç RelBench'in yayınlanmış `driver-top3` skoruna **makul yakın** (±0.05 AUROC)

**Doğrulama:**
- [ ] `results/baseline.json` içinde 5 seed'in skorları var
- [ ] Ortalama, yayınlanmış değerle karşılaştırıldı ve sapma not edildi
- [ ] Tek koşu süresi kaydedildi (sonraki fazların bütçesi için)

**Bağımlılık:** 0.2
**Dosyalar:** `experiments/run_baseline.py`, `results/baseline.json`
**Boyut:** M

> 🚩 Yayınlanmış skordan çok saparsa **durup nedenini bul**. Bozuk bir baseline üzerine kurulan tüm kazanç iddiaları geçersizdir.

---

### Faz 2: ER Skorlama Altyapısı ⚠️ EN YÜKSEK RİSK

---

#### Task 2.1: Effective resistance'ı sparse çözücüyle KESİN hesapla

**Açıklama:** Black et al. (ICML 2023) Theorem 4.1'in skorunu hesaplayabilmek için `R_uv` gerekli. **Naif O(n³) hesap 16 GB'da imkansız** (74K² dense matris ≈ 44 GB) — ama buna gerek yok.

**Yöntem (RAM'e dense L⁺ yüklemeden, disk/sparse ile kesin çözüm):**
`R_uv = (e_u - e_v)ᵀ L⁺ (e_u - e_v) = bᵀx`, burada `x = L⁺b` şu lineer sistemin çözümüdür: `L x = b` (`b = e_u - e_v`, iki-girdili sparse vektör). `L` (graph Laplacian) sparse'tır — non-zero eleman sayısı kenar sayısı kadardır, 74K² değil. Bu yüzden:
1. `L`'yi `scipy.sparse` ile kur (asla dense'e çevirme).
2. `L + εI`'yi **bir kez** sparse Cholesky ile faktörize et (`scikit-sparse.cholmod` veya `scipy.sparse.linalg.splu`).
3. Her aday `(u,v)` çifti için faktörü kullanarak `Lx=b`'yi çöz (tek çözüm çok ucuz, O(nnz) mertebesinde).
4. `R_uv = bᵀx`.

Bu, **yaklaşıklaştırma değildir** — kesin sonuç verir (float hassasiyeti dışında hata yok), dolayısıyla en-iyi shortcut adayını yanlışlıkla eleme riski taşımaz. Bellek ayak izi `O(n + nnz)` mertebesindedir, `O(n²)` değil.

**Kabul kriterleri:**
- [ ] `R_uv` hesaplayan fonksiyon çalışıyor, **bellek 8 GB altında kalıyor**, `L⁺` hiçbir noktada dense olarak materyalize edilmiyor
- [ ] Küçük bir alt-graf (≤500 düğüm) üzerinde **naif O(n³) hesapla karşılaştırılıp doğrulandı** (fark, float hassasiyeti dışında sıfıra yakın — bu bir yaklaşıklık testi değil, doğruluk testidir)
- [ ] Tam `rel-f1` grafında makul sürede (< 30 dk) tamamlanıyor — faktörizasyon bir kez, sorgular tekrar tekrar

**Doğrulama:**
- [ ] Birim test: 500-düğümlü alt-grafta sparse-çözücü vs naif kesin ER **tam eşleşiyor** (rtol < 1e-6)
- [ ] `results/er_validation.md` içinde doğruluk + zamanlama analizi
- [ ] Bellek profili ölçüldü ve kaydedildi

**Bağımlılık:** 0.2
**Dosyalar:** `experiments/effective_resistance.py`, `tests/test_er.py`
**Boyut:** M

> ⚠️ **PLAN B — disk tabanlı blok hesap (RAM yerine, hız gerekirse):** Sparse çözücü 74K düğümde faktörizasyon aşamasında hâlâ çok yavaş/bellek-yoğun çıkarsa (ör. graf çok yoğunsa fill-in patlar), `L⁺`'yi **numpy.memmap** ile disk üzerinde blok blok hesapla — RAM'e hiç tam matris yüklenmez, disk I/O pahasına RAM darboğazı aşılır. Bu da kesin sonuç verir, sadece daha yavaştır.
>
> ⚠️ **PLAN C — Johnson–Lindenstrauss (son çare, hız için yaklaşıklaştırma kabul edilirse):** Sparse çözücü + memmap ikisi de pratikte çok yavaş çıkarsa, JL rastgele projeksiyonuyla yaklaşık `R_uv` hesabına geç. **Bu durumda arama sonuçlarının yanıltıcı şekilde bozulma riskini azaltmak için**: (a) yaklaşık skorla önce geniş bir aday havuzu (ör. top-200) çıkar, (b) bu küçük alt-kümeyi sparse çözücüyle **kesinleştir**, (c) nihai sıralama kesin değerlerle yapılsın — sadece ön-eleme yaklaşık olsun.
> Ayrıca ER yerine daha ucuz bir topolojik proxy (PPR skoru veya yol çokluğu) de düşünülebilir — literatürde PPRGo (KDD 2020) emsal.
> **Plan B/C'ye geçme kararı en geç 3. günde verilmeli.** ER'de takılıp haftayı yakmak, deneyin tamamını riske atar.

---

#### Task 2.2: Biharmonik mesafeyi ve shortcut skorunu üret

**Açıklama:** Theorem 4.1'in tam skorunu hesapla: `ΔR_tot = n · B_uv² / (1 + R_uv)`. Her aday shortcut için bu skoru üret.

**Kabul kriterleri:**
- [ ] Aday (u,v) çiftleri için skor hesaplanıyor
- [ ] Skorlar makul dağılımda (hepsi sıfır/sonsuz değil), histogram çıkarıldı
- [ ] En yüksek skorlu 10 shortcut **manuel incelendi** ve semantik olarak anlamlı mı diye bakıldı

**Doğrulama:**
- [ ] `results/shortcut_scores.md` — skor dağılımı + en iyi 10 örnek yorumu
- [ ] Sağlık kontrolü: hub düğümlere giden shortcut'lar yüksek skor alıyor mu? (beklenen davranış)

**Bağımlılık:** 2.1
**Dosyalar:** `experiments/shortcut_scoring.py`, `results/shortcut_scores.md`
**Boyut:** M

---

### ✅ Checkpoint B: Skorlama Çalışıyor
- [ ] ER (veya plan B proxy'si) hesaplanıyor ve doğrulandı
- [ ] Skorlar anlamlı görünüyor
- [ ] Baseline referansı hazır
- [ ] **İnsan onayı: ana deneye geç?**

---

### Faz 3: ANA DENEY — Shortcut Varyantları

> Bu fazın tamamı **tek bir tabloyu doldurmak** içindir. Her satır bir varyant, tüm koşullar sabit (Karar D5).

---

#### Task 3.1: Shortcut enjeksiyon mekanizmasını yaz

**Açıklama:** Verilen bir (k, filtreleme stratejisi, m) üçlüsü için grafa shortcut kenarları ekleyen tek bir fonksiyon. Tüm varyantlar bu fonksiyonun parametreleriyle üretilir.

**Kabul kriterleri:**
- [ ] `k ∈ {2,3}` için k-hop aday yolları buluyor
- [ ] `filtre ∈ {none, er_topm, semantic_topm, hybrid_topm}` destekliyor
- [ ] Eklenen kenarda **yol çokluğu + ilişki-tipi kompozisyonu** kodlanıyor (bilgi-koruyuculuk koşulu, §11.3)
- [ ] Eklenen kenar sayısı loglanıyor

**Semantik skorun tanımı (Karar D7 — feasibility sürümü):**

İki sabit, parametresiz sinyalin birleşimi:

| Bileşen | Tanım | Ne yakalar |
|---|---|---|
| **Kosinüs** | Aday çiftin (u,v) başlangıç öznitelik vektörleri arasındaki kosinüs benzerliği | Homofili — "benzer düğümler bağlanmalı" |
| **Korelasyon** | Aday kaynak düğümün özniteliklerinin hedef değişkenle (görev etiketi) **eğitim kümesindeki** korelasyonu | Göreve-özgülük — "tahmine yarayan bilgi" |

- Her ikisi de [0,1]'e normalize edilir, ardından `semantic = λ·cos + (1−λ)·corr` ile birleştirilir.
- `hybrid_topm` = `semantic` skoru ile ER skoru (`ΔR_tot`) birleştirilip top-m seçimi.
- **Ağırlıkların (λ ve semantik/ER dengesi) ayarlanması bilinçli olarak sonraya bırakıldı.** Feasibility'de makul bir sabit (örn. eşit ağırlık) yeterli; hassas ayar tam çalışmanın işi.

> 🚨 **Veri sızıntısı uyarısı — atlanırsa tüm sonuçlar geçersiz olur:** Korelasyon bileşeni hedef etiketi kullanır. **Yalnızca eğitim kümesinden ve yalnızca eğitim zaman penceresinden** hesaplanmalıdır. RelBench görevleri zamansal bölünmüştür; validation/test dönemindeki etiketlerin skorlamaya sızması sahte kazanç üretir ve hakem bunu ilk fark eden şey olur.

**Doğrulama:**
- [ ] Birim test: `k=2, filtre=none` çıktısı Cheng & Luo Denklem 7'ye **eşdeğer** (aynı kenar kümesi)
- [ ] Birim test: `filtre=er_topm, m=100` tam olarak 100 kenar ekliyor
- [ ] **Sızıntı testi:** korelasyon hesabına test/val etiketleri girmiyor — kod incelemesi + eğitim penceresi dışındaki verinin maskelendiğinin testi

**Bağımlılık:** 2.2
**Dosyalar:** `experiments/shortcut_injection.py`, `tests/test_injection.py`
**Boyut:** M

> Bu görevdeki `k=2, filtre=none` varyantı **Cheng & Luo'nun mekanizmasının yeniden üretimidir** — rakibi kendi deneyimizde adil şekilde temsil etmenin yolu budur.

---

#### Task 3.2: Varyant matrisini çalıştır

**Açıklama:** Aşağıdaki tabloyu doldur. Her hücre = 5 seed ortalaması ± std.

| # | Varyant | k | Filtre | Amaç |
|---|---|---|---|---|
| V0 | Baseline | — | — | Referans (Faz 1) |
| V1 | Cheng & Luo taklidi | 2 | none | **Rakip** |
| V2 | Naif derinleştirme | 3 | none | **H2'nin kontrolü** — sadece k büyütmek yeter mi? |
| V3 | ER-filtreli | 3 | er_topm | Topolojik skorun katkısı |
| V4 | Semantik-filtreli | 3 | semantic_topm | Semantik skorun katkısı |
| V5 | **Hibrit** | 3 | hybrid_topm | **Ana iddia** |

**Kabul kriterleri:**
- [ ] 6 varyant × 5 seed = 30 koşu tamamlandı
- [ ] Her varyantın eklenen kenar sayısı kaydedildi
- [ ] Her varyantın eğitim süresi kaydedildi

**Doğrulama:**
- [ ] `results/variants.json` — tüm skorlar
- [ ] `results/variants_table.md` — okunabilir karşılaştırma tablosu
- [ ] **İstatistiksel kontrol:** V5 vs V1 farkı, std'lere göre anlamlı mı? (küçük veri setinde bu kritik)

**Bağımlılık:** 3.1
**Dosyalar:** `experiments/run_variants.py`, `results/variants_table.md`
**Boyut:** M

---

#### Task 3.3: Ters-U eğrisini ölç (H3)

**Açıklama:** `m` (eklenen shortcut sayısı) değerini süpürerek, filtreli ve filtresiz versiyonlarda performans eğrisini çıkar.

**Kabul kriterleri:**
- [ ] `m ∈ {50, 100, 250, 500, 1000}` için V2 (filtresiz) ve V5 (hibrit) koşuldu
- [ ] Eğri grafiği üretildi

**Doğrulama:**
- [ ] `results/inverted_u.md` — eğri + yorum
- [ ] Filtreli versiyonda tepe noktası daha geç mi geliyor? (H3'ün testi)

**Bağımlılık:** 3.2
**Dosyalar:** `experiments/sweep_m.py`, `results/inverted_u.md`
**Boyut:** S

> Bu görev **makalenin en güçlü figürünü** üretir: "filtreleme, shortcut bütçesini daha verimli kullanır" iddiasının görsel kanıtı.

---

### ★ KARAR NOKTASI — Gitmek ya da Gitmemek

**Bu noktada elimizde H1, H2, H3'ün cevapları var. Karar tablosu:**

| Gözlem | Anlamı | Karar |
|---|---|---|
| **V5 > V1 ve V5 > V2**, fark anlamlı | H1 ✅ H2 ✅ — tezin kalbi doğru | **TAM GAZ.** Faz 4'e geç, sonra tam ölçekli çalışma + makale |
| V5 > V1 ama V5 ≈ V2 | Kazanç k'dan geliyor, seçimden değil | **PİVOT.** Katkıyı "değişken derinlik" üzerine kur; seçim iddiasını düşür. Daha zayıf ama hâlâ yayınlanabilir |
| V5 ≈ V1 ≈ V0 | Shortcut bu görevde işe yaramıyor | **GENİŞLET.** Tek görevde karar verme — `driver-position` ve 2. bir veri setinde tekrarla. Orada da düzse **DUR** |
| V5 < V1 | Filtreleme zarar veriyor | **DUR ve yeniden düşün.** Skorlama kriteri yanlış olabilir |

> **Bu tabloyu şimdi yazmanın sebebi:** Sonuçlar geldiğinde duygusal karar vermemek. Kriter önceden sabitlenir.

---

### Faz 4: Flatten + Tek Katman (H4) — Opsiyonel, Karar Noktasına Bağlı

---

#### Task 4.1: Tam düzleştirme + tek katmanlı attention

**Açıklama:** Shortcut'ları *ek kenar* olarak eklemek yerine, hedef-merkezli **yıldız grafına tam indirgeme** yap ve tek katmanlı attention ile tahmin et.

**Kabul kriterleri:**
- [ ] Ego-graph tam yıldıza indirgeniyor
- [ ] Tek katmanlı attention modeli eğitiliyor
- [ ] k-katmanlı baseline ile karşılaştırıldı (hem doğruluk hem **çıkarım süresi**)

**Doğrulama:**
- [ ] `results/flattening.md` — AUROC + çıkarım süresi karşılaştırması
- [ ] O(b^k) → O(m) kazancı **ölçülmüş rakamlarla** gösterildi

**Bağımlılık:** Karar Noktası (olumlu)
**Dosyalar:** `experiments/flatten_model.py`, `results/flattening.md`
**Boyut:** L → başlarken 2 alt göreve böl (graf inşası / model)

> H4 başarısız olursa panik yok: makale "shortcut enjeksiyonu" çerçevesiyle yazılır, "tek katman" iddiası gelecek çalışmaya bırakılır.

---

### Faz 5: Raporlama

---

#### Task 5.1: Feasibility raporunu yaz

**Açıklama:** Profesöre sunulacak 2–3 sayfalık rapor. Tüm hipotezlerin durumu, tablolar, figürler ve dürüst bir "devam edilmeli mi" değerlendirmesi.

**Kabul kriterleri:**
- [ ] H1–H4'ün her biri için açık ✅/❌/⚠️ hükmü
- [ ] Ana karşılaştırma tablosu + ters-U figürü
- [ ] **Negatif bulgular ve sınırlamalar açıkça yazıldı**
- [ ] Makale için hedef venue önerisi

**Doğrulama:**
- [ ] `results/FEASIBILITY_REPORT.md` tamamlandı
- [ ] İnsan okudu ve onayladı

**Bağımlılık:** 3.3 (ve varsa 4.1)
**Dosyalar:** `results/FEASIBILITY_REPORT.md`
**Boyut:** S

---

### ✅ Checkpoint C: Feasibility Tamamlandı
- [ ] Tüm hipotezler cevaplandı
- [ ] Karar verildi ve gerekçelendirildi
- [ ] **İnsan onayı: makale yazımına geç?**

---

## 6. Riskler ve Azaltma

| # | Risk | Etki | Azaltma |
|---|---|---|---|
| R1 | **ER hesabı 16 GB'a sığmaz** | 🟡 Orta | Sparse Cholesky çözücü, `L⁺` hiç materyalize edilmez (Task 2.1, D3) — **kesin sonuç, arama bozulmaz**; yavaşsa disk-memmap (Plan B) veya JL+kesinleştirme hibriti (Plan C). **Karar en geç 3. gün.** *Donanım değişikliğinden etkilenmeyen tek risk — GPU bunu kurtarmaz.* |
| R2 | **ROCm/PyG kurulumu takılır** (özellikle `torch-sparse`) | 🟡 Orta | Hazır wheel'ler (`pyg-rocm-build`) ile başla; 3 saat limiti; `torch_sparse`'sız devam etmeyi dene (Task 0.1) |
| R2b | **Sessiz CPU düşüşü** — ROCm yarım kurulur, PyTorch hata vermeden CPU'ya düşer | 🔴 Yüksek | Task 0.1'de zorunlu GPU sağlık kontrolü; eğitim sırasında `rocm-smi` ile doğrula |
| R3 | **`driver-top3` çok küçük → yüksek varyans** | 🔴 Yüksek | 5 seed zorunlu (D6); std raporla; farkı std'ye göre yorumla; **GPU hızlı olduğu için gerekirse 10 seed'e çık** |
| R4 | Sonuç düz çıkar (V5 ≈ V1) | 🟡 Orta | Karar tablosu önceden sabitlendi; tek görevde karar verme. **Disk bol olduğu için ikinci veri seti artık ucuz bir yedek** |
| R5 | k=3 aday sayısı patlar, tarama yavaşlar | 🟡 Orta | Şema-seviyesi meta-path (D4); aday havuzuna üst sınır koy |
| R6 | **Baseline yayınlanmış skordan sapar** | 🔴 Yüksek | Task 1.1'de açık kontrol; saparsa devam etme |
| R7 | Sonuçlar seed'e aşırı duyarlı | 🟡 Orta | Aynı seed setini tüm varyantlarda kullan (eşleştirilmiş karşılaştırma) |
| R8 | **Korelasyon skorundan veri sızıntısı** | 🔴 Yüksek | Yalnızca eğitim penceresi; Task 3.1'de zorunlu sızıntı testi. *Fark edilmezse tüm kazanç sahte çıkar* |
| R9 | Kod M2'de yazılıp hedef makinede kırılır | 🟢 Düşük | Cihaz seçimi parametrik (D8); CUDA-özel çağrı yok |

---

## 7. Zaman Tahmini

| Faz | Görev | Tahmin |
|---|---|---|
| 0 | Ortam + şema | **1 gün** (ROCm kurulumu M2'ye göre daha riskli) |
| 1 | Baseline | 1 gün |
| 2 | ER altyapısı ⚠️ | **1.5 gün** (en riskli) |
| 3 | Ana deney | 2 gün |
| ★ | Karar | 0.5 gün |
| 4 | Flatten (ops.) | 1.5 gün |
| 5 | Rapor | 0.5 gün |
| | **Toplam** | **~7.5 gün** (Faz 4 hariç 6 gün) |

> GPU sayesinde eğitim koşuları hızlanacak, ama bu kazanç ROCm kurulum riskiyle dengeleniyor. Net tahmin aynı mertebede kaldı.

---

## 8. Açık Sorular (İnsan Kararı Gerekiyor)

1. **Hedef venue şimdi netleşmeli mi?** KDD/CIKM (uygulamalı, daha çok deney ister) vs TMLR (teorik netlik, daha az deney). Bu seçim, feasibility sonrası tam çalışmanın kapsamını belirler — ama feasibility planını değiştirmez.
2. **Faz 4 (tek katman) bu turda yapılsın mı?** Zaman baskısı varsa tam çalışmaya ertelenebilir; makale onsuz da yazılabilir.
3. **İkinci bir veri seti eklensin mi?** Disk artık kısıt olmadığı için ucuz. Öneri: **baştan planlama, R4 tetiklenirse ekle** (karar noktasındaki "GENİŞLET" dalı).

**✅ Karara bağlandı:**
- ~~Semantik filtre kriteri~~ → **Karar D7:** feasibility'de kosinüs + korelasyon hibriti; öğrenilebilir skorlayıcı nihai hedef ama tam çalışmaya bırakıldı. Ağırlık ayarı da sonraya.
- ~~Hangi makinede koşacak~~ → **Ryzen 5 2600X / RX 9060 XT / ROCm.** Kod M2'de yazılabilir, koşular hedef makinede.

---

## 9. Bu Planın Kapsamı Dışında (Bilinçli Olarak)

Bunlar **tam çalışmanın** işi, feasibility'nin değil:

- **Öğrenilebilir semantik skorlayıcı** (Karar D7) — nihai hedef, ama feasibility'de kosinüs+korelasyon hibriti kullanılıyor
- **Hibrit ağırlıkların (λ, semantik/ER dengesi) hassas ayarı** — feasibility'de makul sabit değerler
- Öğrenilebilir/uçtan-uca shortcut seçimi (burada offline)
- Tam örnek-seviyesi (instance-level) dinamik ego-graph
- Çoklu veri seti / 26+ görev kapsamı
- Teorem 1'in formel ispatı ve yazımı
- Diğer baseline'larla (RelGNN, RelGT) karşılaştırma
- Ön-işleme maliyetinin PPRGo/k-MIP ile optimizasyonu

> Bu ayrımı korumak planın 1 haftada bitmesinin **tek yolu**. Kapsam kayması olursa deney değil, proje olur.
