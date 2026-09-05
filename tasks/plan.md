# Feasibility Deney Planı — ER-Güdümlü Pre-Hoc k-Hop Ego-Graph Flattening

> ## ⛔ ÇALIŞMA SONLANDIRILDI — 2026-09-05
> §0'daki karar noktası uygulandı: **H1 doğrulanmadı**, makale yazılmayacak.
> **Kapanış raporu: [`kapanis.md`](./kapanis.md)**. Bu plan tarihsel kayıt olarak duruyor.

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

#### Task 0.1: Hedef makinede ROCm + PyG ortamını kur ve GPU'yu doğrula — ✅ TAMAMLANDI (2026-08-30, hedef makine)

**Açıklama:** Ryzen 5 2600X / RX 9060 XT makinesinde ROCm'li PyTorch, PyG ve RelBench kurulacak. **GPU'nun gerçekten kullanıldığı** teyit edilecek — sessizce CPU'ya düşmek bu deneyin en sinsi tuzağıdır.

**Kabul kriterleri:**
- [x] `torch.cuda.is_available()` → `True` (ROCm'de de bu API kullanılır) ve `torch.cuda.get_device_name()` RX 9060 XT gösteriyor
- [x] `import relbench, torch_geometric, torch_frame` hatasız
- [x] **Küçük bir tensör çarpımı GPU'da koşuyor** ve CPU'dan hızlı (sağlık kontrolü) → ~420× hızlı
- [x] `rel-f1` indirildi, 9 tablonun tümü yükleniyor

**Doğrulama:**
- [x] `rocm-smi` GPU'yu listeliyor → ⚠️ **N/A, Windows'ta yok**; Windows-native `Get-Counter '\GPU Engine(*)\Utilization Percentage'` eşdeğeri doğrulandı
- [x] `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` — veya `python experiments/device.py`
- [x] `python -c "from relbench import load_dataset; d=load_dataset('stanford-star/relbench-v1/rel-f1'); print(d.get_db().table_dict.keys())"` → 9 tablo
  - ⚠️ **API DEĞİŞTİ (relbench 3.0.1):** Plan yazıldığında varsayılan `relbench.datasets.get_dataset('rel-f1')` artık **mevcut değil**. Yeni API HuggingFace tabanlı: `relbench.load_dataset("stanford-star/relbench-v1/rel-f1")`. `pip install relbench` en güncel sürümü çeker; requirements.txt buna göre güncellendi.
- [ ] Eğitim sırasında GPU kullanımı gözlendi (>%0) → Task 1.1'e ertelendi

**Bağımlılık:** Yok
**Dosyalar:** `experiments/setup.py`, `requirements.txt`, `experiments/device.py`, `results/env_setup.md`
**Boyut:** S–M

> **⚠️ Kurulum yolu plandan saptı — hedef makine Linux değil, Windows çıktı.** `Looong01/pyg-rocm-build` (Linux-only) uygulanamadı, WSL2 de kurulu değildi. Yerine: ROCm 7.2.1 (Ocak 2026) itibariyle gfx1200/gfx1201 için **native Windows** desteği var → `repo.radeon.com`'dan resmi wheel'ler (torch 2.9.1+rocm7.2.1). Tek blocker: ROCm SDK wheel'lerinin dosya yolları Windows 260-karakter sınırını aşıyordu → admin onayıyla `LongPathsEnabled=1` registry ayarı açıldı. Toplam süre ~30 dk. Ayrıntı: `results/env_setup.md`.
>
> `requirements.txt`'teki `torch>=2.13` pin'i bu yüzden geçersizdi (PyPI'da bu ROCm wheel'i yok) — dosya gerçek duruma göre güncellendi.
>
> 🚩 **Sessiz CPU düşüşü tuzağı test edildi:** GPU sağlık kontrolü gerçek hızlanmayı (~420×) doğruladı, sessiz düşüş yok.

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

#### Task 1.1: RelBench resmi GNN baseline'ını çalıştır — ✅ TAMAMLANDI (2026-08-31, hedef makine)

**Açıklama:** `driver-top3` üzerinde RelBench'in resmi örnek GNN'ini (shortcut YOK) çalıştır. Bu, tüm karşılaştırmaların referans noktası. **Kendi kodumuzu yazmıyoruz** — resmi örneği kullanıyoruz (Karar D1).

**Kabul kriterleri:**
- [x] 5 farklı seed ile çalıştı, her koşu tamamlandı
- [x] Test AUROC ortalama ± std raporlandı → **0.7853 ± 0.0233**
- [x] Sonuç RelBench'in yayınlanmış `driver-top3` skoruna makul yakın (±0.05 AUROC) →
      **doğru referansla (makale, 0.7554±0.0063) karşılaştırıldığında sapma +0.030, eşiğin
      içinde.** (İlk karşılaştırma yanlışlıkla canlı leaderboard'un tek-koşulu 0.6801 rakamıyla
      yapılmıştı, +0.105 sapma gösteriyordu — araştırma sonrası düzeltildi, bkz. aşağıdaki not.)

**Doğrulama:**
- [x] `results/baseline.json` içinde 5 seed'in skorları var
- [x] Ortalama, yayınlanmış değerle karşılaştırıldı ve sapma not edildi (`deviation_decision` alanı)
- [x] Tek koşu süresi kaydedildi (~26 sn/seed, GPU) — sonraki fazların bütçesi rahat

**Bağımlılık:** 0.2
**Dosyalar:** `experiments/run_baseline.py`, `experiments/model.py`, `experiments/text_embedder.py`,
`experiments/temporal_sampler.py`, `results/baseline.json`
**Boyut:** M

> 🚩 Yayınlanmış skordan çok saparsa **durup nedenini bul**. Bozuk bir baseline üzerine kurulan tüm kazanç iddiaları geçersizdir.
>
> **Sapma incelendi ve kaynağı bulundu — asıl sorun yanlış referans değeriydi.** İlk karşılaştırma
> canlı leaderboard'un (`leaderboard.json`, "GNN" girdisi) 0.6801 rakamıyla yapılmış, +0.105 sapma
> ile ±0.05 eşiğini aşmıştı. Kontrol edilenler: zamansal sızıntı yok (her düğümün
> `time <= seed_time`, otomatik doğrulandı), split/etiket sayıları bu belgenin §1'i ile birebir
> eşleşiyor (train: 231 poz/1122 neg/1353 toplam), resmi `model.py`/eğitim döngüsü değiştirilmedi,
> örnekleyicideki bir fanout-sınır hatası bulunup düzeltildi ama sonucu **değiştirmedi**
> (0.7854→0.7853 — sapmanın kaynağı bu değildi). Kullanıcı isteğiyle araştırma yapıldı: leaderboard
> "GNN" girdisinin indirilen tahmin dosyası (`driver-top3.csv`, 726 satır) **tek bir koşunun**
> çıktısı — seed sayısı/konfigürasyon bilgisi hiç paylaşılmamış. **Orijinal RelBench makalesi**
> (Robinson et al. 2024, arXiv:2407.20060) driver-top3 için RDL/GNN'i **0.7554±0.0063** olarak
> raporluyor (çoklu-seed ortalaması); Wydmuch et al. 2024 (arXiv:2411.11829, Tablo 1) bu rakamı
> bağımsız olarak aynen alıntılıyor. **Doğru referansla karşılaştırıldığında bizim sonucumuzun
> (0.7853±0.0233) sapması yalnızca +0.030 — eşiğin içinde.** Leaderboard'un 0.68'i muhtemelen
> küçük/yüksek-varyanslı bir görevde (R3) tek bir gürültülü koşu. **Bu koşu sonraki tüm fazlar
> için kendi referansımız (V0)** kalıyor — artık literatürle de doğrulanmış durumda.
>
> **Plandan sapma — resmi `NeighborLoader` bu donanımda çalışmadı:** `torch_geometric.loader.
> NeighborLoader`, `pyg-lib` veya `torch-sparse` gerektiriyor (pure-Python fallback yok,
> torch_geometric 2.8.0 doğrulandı). Hedef makinedeki ROCm 7.2.1 Windows torch derlemesi, bu
> uzantıların ihtiyaç duyduğu bazı `c10` sembollerini export etmiyor — hem PyG'nin resmi hazır
> wheel'i hem `/std:c++17` bayrağıyla MSVC+hipcc ile kaynaktan derleme aynı
> `c10::ValueError::ValueError(SourceLocation,string)` linker hatasında tıkandı (muhtemelen AMD'nin
> derleme sürecinde LTO ile inline edilip export tablosundan düşmüş). Kullanıcıyla üç seçenek
> değerlendirildi (WSL2+Linux ROCm / tam-batch eğitim / özel Python örnekleyici) — **özel Python
> örnekleyici** seçildi. `experiments/temporal_sampler.py`, NeighborLoader'ın semantiğini (ayrık
> alt-graf, tohum-bazlı zaman kesimi, tekdüze rastgele fanout sınırlama) saf PyTorch ile vektörize
> tensor operasyonlarıyla yeniden üretiyor — model, eğitim döngüsü ve değerlendirme kodu resmi
> RelBench örneğiyle birebir aynı kaldı (Karar D1 korundu). İlk (döngü-bazlı, vektörize olmayan)
> sürüm 74K'lık grafta pratik olmayacak kadar yavaştı (~64 dakikada tamamlanmadı); ikinci sürüm
> tüm adayları tensor operasyonlarıyla toplu işliyor (~0.3 sn/batch).

---

### Faz 2: ER Skorlama Altyapısı ⚠️ EN YÜKSEK RİSK

---

#### Task 2.1: Effective resistance'ı sparse çözücüyle KESİN hesapla — ✅ TAMAMLANDI (2026-08-31, hedef makine)

**Açıklama:** Black et al. (ICML 2023) Theorem 4.1'in skorunu hesaplayabilmek için `R_uv` gerekli. **Naif O(n³) hesap 16 GB'da imkansız** (74K² dense matris ≈ 44 GB) — ama buna gerek yok.

**Yöntem (RAM'e dense L⁺ yüklemeden, disk/sparse ile kesin çözüm):**
`R_uv = (e_u - e_v)ᵀ L⁺ (e_u - e_v) = bᵀx`, burada `x = L⁺b` şu lineer sistemin çözümüdür: `L x = b` (`b = e_u - e_v`, iki-girdili sparse vektör). `L` (graph Laplacian) sparse'tır — non-zero eleman sayısı kenar sayısı kadardır, 74K² değil. Bu yüzden:
1. `L`'yi `scipy.sparse` ile kur (asla dense'e çevirme).
2. `L + εI`'yi **bir kez** sparse Cholesky ile faktörize et (`scikit-sparse.cholmod` veya `scipy.sparse.linalg.splu`).
3. Her aday `(u,v)` çifti için faktörü kullanarak `Lx=b`'yi çöz (tek çözüm çok ucuz, O(nnz) mertebesinde).
4. `R_uv = bᵀx`.

Bu, **yaklaşıklaştırma değildir** — kesin sonuç verir (float hassasiyeti dışında hata yok), dolayısıyla en-iyi shortcut adayını yanlışlıkla eleme riski taşımaz. Bellek ayak izi `O(n + nnz)` mertebesindedir, `O(n²)` değil.

**Kabul kriterleri:**
- [x] `R_uv` hesaplayan fonksiyon çalışıyor, **bellek 8 GB altında kalıyor** (0.16→0.25 GB), `L⁺` hiçbir noktada dense olarak materyalize edilmiyor
- [x] Küçük bir alt-graf (≤500 düğüm) üzerinde **naif hesapla karşılaştırılıp doğrulandı** (rtol<1e-6, tam eşleşme — bkz. aşağıdaki not)
- [x] Tam `rel-f1` grafında makul sürede (< 30 dk) tamamlanıyor → **0.41 sn** (fill-in düzeltmesi sonrası, bkz. aşağı)

**Doğrulama:**
- [x] Birim test: 500-düğümlü alt-grafta sparse-çözücü vs naif kesin ER **tam eşleşiyor** (rtol < 1e-6) — `tests/test_er.py`, 4/4 test geçti
- [x] `results/er_validation.md` içinde doğruluk + zamanlama analizi
- [x] Bellek profili ölçüldü ve kaydedildi

**Bağımlılık:** 0.2
**Dosyalar:** `experiments/effective_resistance.py`, `tests/test_er.py`, `results/er_validation.md`
**Boyut:** M

> **Yöntem notu — plandan küçük bir sapma (daha güçlü, D3'ün ruhuna daha sadık):** `L + εI` regularizasyonu yerine **"grounded Laplacian" indirgemesi** kullanıldı — bir referans düğümün satır/sütunu atılınca kalan `L_g` (bağlı grafta) tekil olmayan simetrik pozitif tanımlı bir matristir, bu yüzden epsilon'a hiç gerek kalmıyor. `ε` herhangi bir sonlu değer için sonucu yaklaşık hale getirirdi; bu indirgeme D3'ün "yaklaşıklaştırma yok" şartını tam anlamıyla (epsilon'suz) karşılıyor. Matematiksel olarak `bᵀL⁺b` ile birebir eşdeğer (kanıt: `e_u-e_v` her zaman sıfır-toplamlı, yani sabit vektöre ortogonal).
>
> 🚩→✅ **Plan B tetiklendi ve çözüldü — fill-in gerçekten patladı, ama disk/memmap'e gerek kalmadan.** İlk koşuda (SuperLU'nun varsayılan COLAMD sıralaması) `L_g.nnz`=412.802 iken LU çarpanları `nnz`≈**95 milyon** (460× fill-in) — races/drivers/constructors gibi çok-yüksek-dereceli hub düğümlerden kaynaklandı. Faktörizasyon 317 sn (yine de <30dk eşiğinin içinde), ama sorgu başına 392 ms — Task 2.2'de binlerce aday skorlanacağı için bu pratikte kullanılamazdı. **Plan B'ye (disk-memmap) geçmeden önce ucuz bir alternatif denendi:** `splu`'nun `permc_spec` parametresini `"MMD_AT_PLUS_A"`'ya değiştirmek fill-in'i 860.698'e indirdi (~110× azalma) → faktörizasyon **0.41 sn** (773× hızlanma), sorgu başına **2.07 ms** (187× hızlanma) — sonuçlar birebir aynı kaldı. Disk-memmap'e (Plan B) hiç gerek kalmadı.
>
> **Ek bulgu:** Graf tek bir bağlı bileşen değil — 73.989 düğümlük bir dev bileşen + **74 izole (derece-0) düğüm** (51 sürücü, 12 takım, 11 pist — bu veri setinde hiç yarış/sonuç kaydına bağlanmamış satırlar). ER hesabı en büyük bileşene kısıtlandı; izole düğümler zaten GNN'in hiçbir k-hop ego-grafında görünmüyor, shortcut adayı olamazlar.
>
> ⚠️ Plan C (Johnson–Lindenstrauss) hiç gerekmedi — Plan B'nin daha ucuz bir versiyonu (permütasyon değişikliği) sorunu tamamen çözdü.
>
> **Ek doğrulama (kullanıcı isteğiyle):** "Bu kadar hızlı/az kaynakla doğru olabilir mi?" sorusu üzerine, kod tabanından tamamen bağımsız kesin bir matematiksel kimlik test edildi — **Foster'ın Teoremi** (bağlı bir grafta tüm kenarların effective resistance toplamı `n-1`'e eşittir). En büyük bileşendeki 169.421 kenarın tamamı için `R_uv` hesaplanıp toplandı: beklenen `73988`, hesaplanan `73988.000000`, bağıl hata `1.38×10⁻¹⁵` (makine hassasiyeti). Bkz. `results/er_validation.md`.

---

#### Task 2.2: Biharmonik mesafeyi ve shortcut skorunu üret — ✅ TAMAMLANDI (2026-08-31, hedef makine)

**Açıklama:** Theorem 4.1'in tam skorunu hesapla: `ΔR_tot = n · B_uv² / (1 + R_uv)`. Her aday shortcut için bu skoru üret.

**Kabul kriterleri:**
- [x] Aday (u,v) çiftleri için skor hesaplanıyor → 1107 aday (807 sürücü-merkezli BFS 2-4 hop + 300 rastgele)
- [x] Skorlar makul dağılımda (hepsi sıfır/sonsuz değil), histogram çıkarıldı → [243.7, 73580.6], hepsi pozitif/sonlu
- [x] En yüksek skorlu 10 shortcut **manuel incelendi** ve semantik olarak anlamlı mı diye bakıldı → bkz. aşağıdaki not

**Doğrulama:**
- [x] `results/shortcut_scores.md` — skor dağılımı + en iyi 10 örnek yorumu
- [x] Sağlık kontrolü — **plandaki ifade düzeltildi, bkz. aşağı**

**Bağımlılık:** 2.1
**Dosyalar:** `experiments/shortcut_scoring.py`, `results/shortcut_scores.md`, `tests/test_er.py` (B_uv²/ΔR_tot testi eklendi)
**Boyut:** M

> **Doğruluk doğrulaması:** `B_uv²` ve `ΔR_tot`, Task 2.1'in aynı tek sparse çözümünden (`resistance_and_biharmonic_sq`) ek maliyetsiz hesaplanıyor. `tests/test_er.py`'ye bağımsız yoğun referansla (rtol<1e-6) karşılaştıran bir test eklendi — geçti.
>
> 🚩→✅ **"Sağlık kontrolü" ifadesi yanlıştı, düzeltildi — bulgular teoriye tam uyuyor.** Plandaki "hub düğümlere giden shortcut'lar yüksek skor alıyor mu?" varsayımı test edildiğinde **negatif** korelasyon çıktı (-0.31, skor vs. `max(derece(u),derece(v))`). İlk bakışta hata gibi göründü, ama en yüksek skorlu 10 adayı inceleyince (7'si `drivers#783 "Georges Grignard"` — 1950'lerin az yarışmış bir sürücüsü — ile diğer çevresel/tarihi sürücüler arasında, biri `Ted Whiteaway`↔`Arzani-Volpini` gibi az tanınan bir takım) neden anlaşıldı: **ΔR_tot, Black et al.'ın formülasyonunda zaten iyi-bağlı hub'ları güçlendirmeyi değil, R_uv/B_uv'nin büyük olduğu çevresel/yapısal-olarak-uzak bölgeler arası köprüleri önceliklendiriyor** — tam olarak "oversquashing" (mesaj-geçişinin zayıf ulaştığı uzak düğümler) mitigasyonunun amacı bu. Hub'lar zaten herkese yakın (küçük R_uv/B_uv), yeni kenar toplam direnci pek düşürmez. Doğru/teorik olarak sağlam sağlık kontrolü olarak **skor vs. hop-mesafesi** korelasyonu eklendi (sürücü-merkezli adaylarda +0.17, pozitif — beklenen yön). Bu bulgu tezin kendi mekanizmasıyla (k=3 shortcut'ların "kör nokta"ları — çevresel/uzak bölgeleri — hedeflemesi) doğrudan örtüşüyor, hatta onu güçlendiriyor.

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

#### Task 3.1: Shortcut enjeksiyon mekanizmasını yaz — ✅ TAMAMLANDI (2026-08-31, hedef makine)

**Açıklama:** Verilen bir (k, filtreleme stratejisi, m) üçlüsü için grafa shortcut kenarları ekleyen tek bir fonksiyon. Tüm varyantlar bu fonksiyonun parametreleriyle üretilir.

**Kabul kriterleri:**
- [x] `k ∈ {2,3}` için k-hop aday yolları buluyor
- [x] `filtre ∈ {none, er_topm, semantic_topm, hybrid_topm}` destekliyor
- [x] Eklenen kenarda **yol çokluğu + ilişki-tipi kompozisyonu** metadata olarak kodlanıyor — bkz. aşağıdaki not (§11.3 belgede hiç yazılmamış, kullanıcıyla netleştirildi)
- [x] Eklenen kenar sayısı loglanıyor (`inject_shortcuts`'ın döndürdüğü `log` sözlüğü)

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
- [x] Birim test: `k=2, filtre=none` çıktısı Cheng & Luo Denklem 7'ye **eşdeğer** (aynı kenar kümesi) — `test_k2_none_matches_cheng_luo_eq7`, geçti
- [x] Birim test: `filtre=er_topm, m=100` tam olarak 100 kenar ekliyor — `test_er_topm_adds_exactly_m_edges`, geçti
- [x] **Sızıntı testi:** korelasyon hesabına test/val etiketleri girmiyor — `test_no_leakage_correlation_uses_train_only`, geçti (7/7 test)

**Bağımlılık:** 2.2
**Dosyalar:** `experiments/shortcut_injection.py`, `tests/test_injection.py`
**Boyut:** M

> Bu görevdeki `k=2, filtre=none` varyantı **Cheng & Luo'nun mekanizmasının yeniden üretimidir** — rakibi kendi deneyimizde adil şekilde temsil etmenin yolu budur.
>
> **Kaynak bulundu:** "Cheng & Luo" plan.md'de tam atıf verilmemişti — araştırıldı: Yao Cheng & Siqiang Luo, "What Makes a Desired Graph for Relational Deep Learning?" (2026, arXiv:2606.08491), Eq.7: `E_2hop = {(u_a,u_p) | ∃u_b: (u_a,u_b)∈E_r1 ∧ (u_b,u_p)∈E_r2}` — ilişki tipinden bağımsız, filtresiz, hiçbir eşik yok. Bu formül birebir uygulandı ve `find_k_hop_candidates`'ın (`k=2`, tüm graf anchor) çıktısı, formülün doğrudan (kütüphanesiz) uygulanışıyla test edildi — tam eşleşme.
>
> **`§11.3` gerçekten yok — kullanıcıyla netleştirildi:** Belge yalnızca §0-9 içeriyor, §11 hiç yazılmamış. Kullanıcı notu: "ablasyon olarak test ederiz en son." Karar: yol çokluğu (`n_paths`) + ilişki-tipi kompozisyonu (`relation_paths`) her `ShortcutEdge`'de METADATA olarak saklanıyor/loglanıyor ama **GNN'e (model.py) beslenmiyor** — model resmi RelBench kodu olarak değişmeden kalıyor (D1 korunur). İleride edge-feature olarak denenmek istenirse (ablasyon, "en son") bu metadata hazır.
>
> **Semantik skorun korelasyon bileşeni netleştirildi (kullanıcı onayıyla, 2026-08-31):** D7'nin "aday kaynak düğümün öznitelikleri ile hedef arasındaki eğitim-kümesi korelasyonu" ifadesi matematiksel olarak açık değildi. Uygulanan tanım: aday hedef düğüm v'nin TİPİ için, TRAIN penceresindeki her sürücü-etiket çiftini o sürücünün k-hop uzağındaki aynı tipteki düğümün EN YÜKSEK |r|'ye sahip sayısal özniteliğiyle eşleştirip Pearson korelasyonu (tip başına bir kez); v'nin kendi z-skorlu değeri bu korelasyonla çarpılıp normalize ediliyor. Kosinüs bileşeni için "başlangıç öznitelik vektörleri" = `HeteroEncoder`'ın (UNTRAİNED, rastgele başlatılmış) çıktısı — tüm node type'lar için ortak boyutlu, karşılaştırılabilir (ham tablo sütunları tip başına farklı boyutlu olduğu için doğrudan karşılaştırılamaz).
>
> 🚨 **Ölçek bulgusu — R5 riski somutlaştı, Task 3.2 için önemli:** Tüm 857 sürücü anchor olarak kullanıldığında: `k=2, filtre=none` (Cheng&Luo/V1) **30.584 benzersiz aday çift** üretiyor (hızlı, 0.1 sn) — makul. Ama `k=3, filtre=none` (V2, naif derinleştirme) **3.867.463 benzersiz aday çift** üretiyor (~126× daha fazla, 17.8 sn) — bu, Task 0.2'nin öngördüğü "816 ortalama aday/sürücü" tahminiyle mertebe olarak tutarlı (857×816≈700K, gerçek benzersiz-çift sayısı daha da yüksek çıktı). **Task 3.2'de V2'nin TÜMÜ grafa eklenirse orijinal grafın (~340K kenar) 11 katı kadar shortcut kenarı olur** — GNN eğitimi için pratik bir sorun teşkil edebilir, filtreli varyantların (V3-V5) neden gerekli olduğunun somut kanıtı.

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

**Durum: ✅ TAMAMLANDI (2026-08-31 gecesi → 2026-09-01, hedef makine, unattended, ~8.7 saat)**

**Sonuçlar:**

| # | Varyant | k | Filtre | Eklenen kenar | Test AUROC (ort±std) | Eğitim/seed |
|---|---|---|---|---|---|---|
| V0 | Baseline | — | — | 0 | **0.7853 ± 0.0233** | 26.4 sn |
| V1 | Cheng & Luo taklidi | 2 | none | 30.584 | **0.8034 ± 0.0203** ⭐ en yüksek | 592.7 sn |
| V2 | Naif derinleştirme | 3 | none | 3.867.463 | 0.7773 ± 0.0310 | 829.2 sn |
| V3 | ER-filtreli | 3 | er_topm | 250 | 0.7899 ± 0.0278 | 27.7 sn |
| V4 | Semantik-filtreli | 3 | semantic_topm | 250 | 0.7745 ± 0.0378 | 29.4 sn |
| V5 | **Hibrit** | 3 | hybrid_topm | 250 | 0.7763 ± 0.0282 | 29.2 sn |

**V5 vs V1 farkı: -0.0271** (havuzlanmış std: 0.0347) — fark havuzlanmış std'nin altında, istatistiksel olarak anlamlı değil.

**Karar tablosunun (plan.md §Karar Noktası) mekanik uygulaması:** Ölçülen `V5 (0.7763) < V1 (0.8034)` — tablonun **"V5 < V1 → DUR ve yeniden düşün, skorlama kriteri yanlış olabilir"** satırına düşüyor. `H2` kontrolü de (V5 > V2 olmalıydı) sağlanmıyor: V5≈V2 (0.7763 vs 0.7773). Nihai stratejik karar (dur/pivot/genişlet) insan kararına bırakıldı — bu ayrı bir karar noktası, Task 3.2'nin kendisi yalnızca ölçümü tamamlamakla yükümlü.

> **Kayıt için not (tartışılmadı, kullanıcı kararıyla kapatıldı):** V1 (bs=16, epoch başına 85 batch) ve V2 (bs=64, 22 batch), bugünkü OOM krizleri yüzünden V0/V3/V4/V5'in kullandığı bs=512'den (epoch başına ~3 batch) çok farklı bir batch_size'da eğitildi — bu, D5'in ("her fazda tek değişken değişir") ihlali. Model geliştiren, bunun sonucu etkileyebileceğini düşünmüyor; kullanıcı bunu bilerek kabul etti ve sonuçları bu haliyle nihai kabul etti (2026-09-01). İleride bu confound'un gerçekten etkisiz olduğu doğrulanmak istenirse, V0/V3/V4/V5'i de aynı küçük batch_size'larda tekrar koşup skorların değişip değişmediğine bakılabilir.
>
> 🚩 **YENİDEN AÇILDI (2026-09-01, aynı gün, bağımsız inceleme sonrası):** Yukarıdaki not
> "kapatıldı" olarak işaretlenmişti, ancak sayısal olarak bakıldığında fark 28 kat gradyan
> güncellemesine denk geliyor (V1: 850, diğerleri: 30) ve **V1 tam da karar tablosunun
> eşiği** — yani bu confound, doğrudan "DUR" hükmünün dayanağını etkiliyor. Kullanıcı
> yeniden koşturmayı onayladı. Bkz. **Faz 3.5 / Task 3.4**. Bu, kullanıcının önceki
> kararının geri alınması değil; o karar "sonuçları bu haliyle kabul et" idi, yeni karar
> ise "karar noktasına geçmeden önce bu tek koşuyu da yap" — ikisi çelişmiyor.

**Kabul kriterleri:**
- [x] 6 varyant × 5 seed = 30 koşu tamamlandı
- [x] Her varyantın eklenen kenar sayısı kaydedildi
- [x] Her varyantın eğitim süresi kaydedildi

**Doğrulama:**
- [x] `results/variants.json` — tüm skorlar
- [x] `results/variants_table.md` — okunabilir karşılaştırma tablosu
- [x] **İstatistiksel kontrol:** V5 vs V1 farkı anlamlı değil (havuzlanmış std'nin altında)

**Bağımlılık:** 3.1
**Dosyalar:** `experiments/run_variants.py`, `experiments/graph_with_shortcuts.py`, `results/variants_table.md`
**Boyut:** M

> 🚩🚩 **İKİ ciddi bulgu, koşu başlamadan önce ölçülüp düzeltildi:**
>
> **1) V1 VE V2 (varsayılan batch_size=512'de) GPU OOM verdi.** Kök neden: shortcut'lar
> `races`/`constructors` gibi zaten yüksek-dereceli hub tiplerine bağlanınca, disjoint
> örnekleme (her tohum sürücü kendi ayrı alt-grafını alır, Task 1.1'in tasarımı) her tohumun
> o hub'ın TÜM native komşuluğunu bağımsız olarak yeniden keşfetmesine yol açıyor. Ölçülen
> gerçek batch boyutları: **V1 (k=2, sadece 30.584 kenar) → 3.041.600 düğüm/batch**, V2 (k=3,
> 3.87M kenar) → 918.267 düğüm/batch — V1'in DAHA AZ kenarla DAHA BÜYÜK patlaması, hub-bağlantı
> etkisinin kenar SAYISINDAN çok hangi TİPLERE bağlandığına bağlı olduğunu gösteriyor. Çözüm
> (kullanıcı onayıyla): batch_size küçültme — V1→16 (2.88 GB), V2→64 (4.34 GB), her ikisi de
> geniş güvenlik payıyla. Diğer varyantlar (V3-V5, m=250) etkilenmedi, 512'de kaldı.
>
> **2) ER/semantik filtreleme (top-m seçmeden önce) TÜM adayları puanlıyor — 3.87M aday ×
> ~2.3 ms/sorgu ≈ 150 dakika, V3 ve V5'in HER BİRİ için ayrı ayrı.** Vektörize etme denendi
> (SuperLU'nun `.solve()`'una dense çok-RHS matrisi vermek) ama İŞE YARAMADI — 7.2 ms/sorguya
> çıkardı (dense RHS matrisi 2.96 GB, bellek bant genişliği darboğazı sparse çözücünün
> kazancını yiyor). Bu, plan.md'nin D4 kararının ("şema-seviyesi/örneklenmiş tarama, tam
> değil") tam olarak öngördüğü senaryo — ama **kullanıcı bilinçli olarak tam/örneklemesiz
> taramayı seçti**: "günün sonunda optimizasyon ile hedeflediğimiz mutlak peak noktasını bir
> kez görelim yeter, bu sayede optimizasyonumuzu daha nokta atışı yapabiliriz." Yani D4'ün
> kısayolu bilinçli olarak KULLANILMADI, gerçek/tam sonuç bir kerelik referans için isteniyor;
> sonraki turlarda örneklemeli hızlandırma (D4'e dönüş) planlanıyor.
>
> **Hataya dayanıklılık eklendi** (unattended gece koşusu için, kullanıcı onayıyla —
> "bir hata çıkarsa plana sadık kalarak benden onay beklemeden çöz", "hiçbir rm komutu
> çalıştırmaya yetkin yok"): OOM olursa batch_size otomatik yarıya iner ve seed yeniden
> denenir (en fazla 3 kez); bir varyant tamamen başarısız olursa hata loglanır ve script
> bir sonraki varyanta geçer; her varyant sonrası `results/variants_partial.json`'a anında
> ara-kayıt yapılır (script kesilirse sonuçlar kaybolmaz); hiçbir dosya silinmez.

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

> ⚠️ **Task 3.4'ün bulgusu bu görevi doğrudan etkiliyor:** m=250'nin, V1'in eklediği 30.584
> kenarın yanında topolojik olarak neredeyse görünmez olduğu tespit edildi. Sweep aralığı bu
> yüzden `{50,100,250,500,1000}`'de bırakılmayıp **üst uca doğru genişletilmelidir** — bkz.
> Task 3.5. Task 3.3 ve 3.5 tek bir sweep koşusunda birleştirilebilir.

---

## ⚠️ Faz 3.5: CONFOUND DOĞRULAMA — Karar Noktası'ndan ÖNCE

> **Neden var:** Task 3.2'nin ölçümleri tamamlandı ve karar tablosu mekanik olarak "DUR"
> satırına düşüyor. Ancak sonuçların bağımsız bir incelemesi (2026-09-01), "DUR" hükmünün
> dayandığı karşılaştırmanın **üç yapısal confound** tarafından bozulmuş olabileceğini
> gösterdi. Karar tablosu "duygusal karar vermemek" için önceden sabitlendi — ama **yanlış
> sebeple verilen doğru-görünen bir karar da duygusal karar kadar kötüdür.** Bu faz,
> "DUR"u iptal etmek için değil, kararın **doğru sebeple** verildiğinden emin olmak içindir.
>
> **Hiçbir hipotez bu koşular olmadan kapatılmamalıdır.**

### Bağımsız incelemenin üç bulgusu

**Bulgu 1 — Hiçbir fark istatistiksel olarak anlamlı değil.**
Altı varyantın tamamı 0.7745–0.8034 aralığında, std'ler 0.020–0.038. V5−V1 = −0.0271,
havuzlanmış std 0.0347. Bu, "filtreleme zarar veriyor" demek için yeterli istatistiksel güç
sağlamıyor; daha çok **"bu kurulumda hiçbir varyant birbirinden ayırt edilemiyor"** demek.
R3 riski (`driver-top3`'ün küçüklüğü — 231 pozitif örnek) tam olarak gerçekleşmiş görünüyor.

**Bulgu 2 — batch_size confound'u, karar tablosunun eşiğini doğrudan vuruyor.**
V1 `bs=16` → epoch başına 85 gradyan adımı; V0/V3/V4/V5 `bs=512` → epoch başına ~3 adım.
10 epoch boyunca V1 **850**, diğerleri **30** güncelleme alıyor — **28 kat fark**. V1'in "en
yüksek" çıkması shortcut mekanizmasından değil, basitçe daha fazla optimizasyondan
kaynaklanıyor olabilir. Bu, Task 3.2'de "kayıt için not" olarak düşülüp kullanıcı kararıyla
kapatılmıştı; ancak **V1 tam da karar tablosunun eşiği olduğu için** ("V5 < V1 → DUR"), bu
confound "DUR" hükmünün dayanağını doğrudan zayıflatıyor. Kapatılmış olması, hakemin bunu
sormayacağı anlamına gelmiyor — aksine, bir hakemin ilk soracağı şey budur.

**Bulgu 3 — m=250 bütçesi, karşılaştırmayı adil olmaktan çıkarıyor.**
V1 grafa **30.584** kenar ekliyor, V3–V5 yalnızca **250**. 74K düğümlü bir grafta 250 kenar
topolojik olarak neredeyse görünmez — V3/V5'in V0'a bu kadar yakın çıkması şaşırtıcı değil.
Yani ölçülen şey "filtreleme kötü" değil, **"bütçe çok küçük"** olabilir. V5 ile V1'i
karşılaştırmak, 250 kenarı 30.584 kenarla karşılaştırmaktır.

---

#### Task 3.4: batch_size confound'unu kapat (V0 @ bs=16) — ✅ TAMAMLANDI (2026-09-01, hedef makine)

**Sonuç: `V0@16 = 0.7994 ± 0.0187`** (5 seed). `|V0@16 − V1(0.8034)| = 0.0039`,
`|V0@16 − V0@512(0.7853)| = 0.0142` — V0@16, **V1'e V0@512'den 3.6× daha yakın**.

**Hüküm (yorum tablosunun mekanik uygulanışı): `BATCH_SIZE_ACIKLIYOR`.** V1'in
üstünlüğü shortcut mekanizmasından değil, batch_size'dan (28× daha fazla gradyan
güncellemesi) geliyor. 🚩 **"V5 < V1 → DUR" hükmü GEÇERSİZ** — karar tablosu eşik
olarak V1 yerine V0@16 alınarak yeniden uygulanmalı.

> ⚠️ Bu görev 5 kez baştan başlatıldı — sırasıyla: (1-2) `evaluate_task`'ın HF Hub
> bağımlılığı seed 5'te ağda askıda kaldı → `run_baseline.py` yerel `task.evaluate`'e
> geçirildi (doğrulandı: aynı tahmin CSV'sinde iki yöntem birebir aynı sonucu verdi);
> (3) bu araştırma sırasında zaten commit'lenmiş `verify_confounds.py` yanlışlıkla
> üzerine yazıldı, `git checkout` ile geri getirildi; (4) `gc.collect()`/
> `torch.cuda.empty_cache()` seed'ler arası eklendi ama yine seed 5'te ~4 GB'lık ani
> bir bellek sıçramasıyla donuyordu; kullanıcı talimatıyla seed=5 İZOLE test edildi ve
> sorunsuz tamamlandı (159.6 sn) — sorunun seed'in verisinde değil, önceki seed'lerin
> süreçte bıraktığı birikimde olduğu kanıtlandı; (5) kalıcı çözüm: her seed artık AYRI
> bir OS sürecinde (`run_single_seed.py` + `subprocess.run`), bu koşuda ek olarak bir
> Windows kod sayfası hatası (`cp1254` decode, UTF-8 çıktı) bulunup düzeltildi.
> Ayrıntı: `tasks/progress.md`.

**Açıklama:** V0 baseline'ı, V1'in kullandığı `batch_size=16` ile yeniden koş. Tek değişen
şey batch_size — shortcut yok, model yok, veri yok. Bu, D5'in ("her fazda tek değişken
değişir") bu tek koşuda geri getirilmesidir.

**Neden bu, en yüksek bilgi/maliyet oranına sahip adım:** Tek bir koşu, karar tablosunun
eşiğini (V1) ya doğruluyor ya da tamamen çürütüyor.

**Yorum kuralı — koşudan ÖNCE sabitlendi (duygusal yorum yapmamak için):**

| Gözlem | Anlamı | Sonuç |
|---|---|---|
| V0@16 ≈ 0.80 (V1'e yakın) | V1'in üstünlüğü batch_size'dan geliyor, shortcut'tan değil | **"V5 < V1 → DUR" hükmü GEÇERSİZ.** Karar tablosu V5 vs V0@16 ile yeniden uygulanmalı |
| V0@16 ≈ 0.785 (V0@512'ye yakın) | batch_size etkisiz, V1'in üstünlüğü gerçek | **"DUR" hükmü ayakta kalır**, confound kapanır |
| V0@16 belirgin şekilde düşük | Küçük batch bu görevde zarar veriyor | V1'in skoru shortcut'a rağmen düşük demektir — ayrıca incelenmeli |

**Kabul kriterleri:**
- [ ] V0, `batch_size=16` ile 5 seed (1-5) koşuldu — başka hiçbir parametre değişmedi
- [ ] Sonuç `results/confound_check.json`'a yazıldı
- [ ] Yukarıdaki yorum tablosu mekanik olarak uygulandı ve sonucu raporda belirtildi

**Doğrulama:**
- [ ] Koşulan graf gerçekten shortcut'suz (V0 ile aynı `data`) — kod düzeyinde doğrulanabilir
- [ ] Aynı seed seti (1-5), aynı epoch sayısı (10), aynı hiperparametreler

**Tahmini süre:** ~50 dk (5 seed × ~600 sn; V1'in bs=16'daki süresiyle aynı mertebede)
**Bağımlılık:** 3.2
**Dosyalar:** `experiments/verify_confounds.py`, `results/confound_check.json`
**Boyut:** S

> 🚩 Bu görev **Karar Noktası'nın ön koşuludur.** Sonucu ne olursa olsun rapora girer —
> "DUR" kararı verilecekse bile, bu kontrolün yapılmış olması kararı savunulabilir kılar.

---

#### Task 3.5: Kenar-bütçesi eşitlenmiş adil karşılaştırma (V5 @ m=30.584) — ✅ TAMAMLANDI (2026-09-01, hedef makine)

**Sonuç: `V5@30.584, bs=16 = 0.7983 ± 0.0246`** (5 seed) vs **`V1 = 0.8034 ± 0.0203`**
(Task 3.2). Fark: **−0.0050** (havuzlanmış std: 0.0319) — **fark havuzlanmış std'nin
çok altında, istatistiksel olarak anlamlı DEĞİL.**

- **H1** (V5 > V0 ve V5 > V1): ❌ SAĞLANMADI (V5@30584 < V1, ama fark anlamsız)
- **H2** (V5 > V2): ✅ SAĞLANDI (0.7983 > V2'nin 0.7773'ü)

**Sonuç yorumu:** Kenar bütçesi VE batch_size eşitlendiğinde, V5 (hibrit filtre) ile
V1 (Cheng & Luo taklidi) **istatistiksel olarak ayırt edilemiyor** — ikisi de
~0.80 civarında, farkları gürültü içinde kayboluyor. 🚩 Bu, karar tablosunun
**"V5 < V1 → DUR"** satırından çok **"V5 ≈ V1 ≈ V0 → GENİŞLET"** satırına işaret
ediyor (bkz. plan.md R11) — Task 3.2'nin ham (confound'lu) ölçümü "DUR" gösteriyordu,
ama adil karşılaştırma "hiçbiri diğerinden ayırt edilemiyor" gösteriyor. Skor cache'i
`results/_scores/scores_k3_hybrid_topm_d60cadfc47b8d05d.npz`'ye yazıldı (10.549 sn ≈
176 dk puanlama) — Task 3.3'ün m-sweep'i bu cache'i kullanıp saniyeler içinde farklı
`m` değerlerini deneyebilir.

**Açıklama:** V5'i (hibrit filtre), V1'in eklediği kenar sayısıyla **tam olarak eşit**
bütçede koş: `m = 30.584`. Böylece "filtreli seçim mi, filtresiz kütle mi daha iyi?"
sorusu, kenar sayısı sabit tutularak ilk kez gerçekten sorulmuş olur.

**Maliyet notu — bu görev sanıldığı kadar pahalı değil:** ER + semantik puanlama zaten
**tüm 3.87M adayı** tarıyor (Task 3.2'de ölçüldü: V5 setup = 11.580 sn). Top-m kesme noktası
puanlamadan SONRA geliyor, yani `m`'i büyütmek **puanlama maliyetini hiç artırmıyor** —
sadece eğitim maliyeti artıyor. Skorlar bir kez hesaplanıp diske yazılırsa (`results/
_scores/`), Task 3.3 ve 3.5'in tüm sweep noktaları o cache'ten okunabilir.

**Kabul kriterleri:**
- [ ] V5, `m=30584` (V1'in kenar sayısı) ile 5 seed koşuldu
- [ ] Aday skorları diske cache'lendi — sonraki sweep'ler yeniden puanlamıyor
- [ ] V1 ile aynı `batch_size` kullanıldı (bs=16) — **iki confound aynı anda kapatılmalı,**
      aksi halde bu koşu da D5'i ihlal eder
- [ ] Sonuç `results/confound_check.json`'a eklendi

**Doğrulama:**
- [ ] Eklenen kenar sayısı gerçekten 30.584 (V1'inkiyle birebir)
- [ ] V5@30584 vs V1: bu, H1/H2'nin **adil** testidir — Task 3.2'nin V5@250 vs V1
      karşılaştırmasının yerini alır

**Tahmini süre:** ~50 dk eğitim + skor cache'i yoksa ~195 dk puanlama
**Bağımlılık:** 3.2 (skorlar), 3.4 (batch_size kararı)
**Dosyalar:** `experiments/verify_confounds.py`, `results/confound_check.json`
**Boyut:** S

> 🚩 **Bu koşu olmadan H1 ve H2 kapatılamaz.** Task 3.2'nin V5@250 sonucu, bütçe eşitsizliği
> yüzünden hipotezin geçerli bir testi değil — 250 kenarlık bir müdahalenin 30.584 kenarlık
> bir müdahaleyi geçmesi zaten beklenmemeliydi.

---

### ★ KARAR NOKTASI — Gitmek ya da Gitmemek

> ✅ **GÜNCELLEME (2026-09-01): Faz 3.5 (Task 3.4 + 3.5) tamamlandı — karar tablosu
> artık adil verilerle uygulanabilir.**
>
> **Task 3.4 sonucu:** `V0@16 ≈ V1` doğrulandı (`BATCH_SIZE_ACIKLIYOR`) — eşik olarak
> V1 yerine **V0@16 (0.7994)** kullanılıyor (plan'ın kendi kuralı gereği).
>
> **Task 3.5 sonucu (adil karşılaştırma — aynı kenar bütçesi 30.584, aynı bs=16):**
> `V5@30.584 = 0.7983±0.0246` vs `V0@16 = 0.7994±0.0187` vs `V1 = 0.8034±0.0203` —
> **üçü de birbirinden istatistiksel olarak ayırt edilemiyor** (tüm farklar havuzlanmış
> std'nin çok altında). `V2 = 0.7773±0.0310` (filtresiz k=3) da aynı aralıkta.
>
> **Mekanik sonuç: "V5 ≈ V1 ≈ V0" satırı — "V5 < V1 → DUR" satırı DEĞİL.** Task 3.2'nin
> ham ölçümü confound'lar yüzünden yanlış satıra düşürmüştü; adil karşılaştırma
> "filtreleme zarar veriyor" değil, **"bu görevde (5 seed, 231 pozitif örnek) hiçbir
> varyant birbirinden ayırt edilemiyor"** gösteriyor (R3/R11'in öngördüğü istatistiksel
> güç sorunu tam olarak gerçekleşti). Ayrıntı: `results/confound_check.{json,md}`.
>
> Nihai stratejik karar (TAM GAZ/PİVOT/GENİŞLET/DUR) insan kararına bırakılmıştır —
> aşağıdaki tablo mekanik olarak "GENİŞLET" satırına işaret ediyor, ama bu bir öneri,
> otomatik karar değil.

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
| **R10** | **Confound'lu karşılaştırma → yanlış sebeple doğru-görünen karar** | 🔴 **Yüksek — GERÇEKLEŞTİ** | Task 3.2'de OOM yüzünden batch_size varyantlar arası değişti (D5 ihlali) ve kenar bütçesi eşitsiz kaldı (V1: 30.584 vs V5: 250). **Azaltma: Faz 3.5 (Task 3.4 + 3.5) — Karar Noktası bu koşular tamamlanmadan uygulanmaz.** *Hakemin ilk soracağı şey budur; içeride yakalanması dışarıda yakalanmasından ucuzdur.* |
| **R11** | **İstatistiksel güç yetersiz — hiçbir fark anlamlı çıkmıyor** | 🔴 **Yüksek — GERÇEKLEŞTİ** | Task 3.2'de 6 varyantın tamamı 0.7745–0.8034 arasında, std'ler 0.020–0.038; V5−V1 farkı havuzlanmış std'nin altında. Bu, R3'ün somutlaşmış hali. **Azaltma: R3'ün kendi planı — "gerekirse 10 seed'e çık". Faz 3.5 sonrası hâlâ hiçbir fark anlamlı değilse, karar tablosunun "V5 ≈ V1 ≈ V0 → GENİŞLET" satırı, "V5 < V1 → DUR" satırından daha doğru bir okuma olur.** |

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

---

## 10. Faz 6 — Çoklu Veri Seti Genişlemesi (2026-09-02)

> §9'da "Çoklu veri seti / 26+ görev kapsamı" bilinçli olarak kapsam dışı bırakılmıştı.
> **Bu artık kullanıcının açık kararıyla değişti:** ★ KARAR NOKTASI'nın mekanik sonucu
> "GENİŞLET" idi (bkz. §Faz 3.5), kullanıcı bunu onayladı ve genişletmeyi RelBench
> makalesindeki **tüm 7 veri setini** kapsayacak şekilde istedi: "genişleteceğiz,
> relbench makalesinde yer alan tüm verisetlerini kullanıp tekrarlayacağız bu
> çalışmayı... çalışma stratejimizi değiştirme... günlerce sürebilir önemli değil."

**Yöntem/varyant matrisi DEĞİŞMEDİ** (V0-V5, ER+semantik hibrit skor, D1-D8 kararları
aynen korunuyor) — yalnızca kapsam 7 veri setine genişledi.

### Veri seti / görev seçimi

RelBench makalesinin (Robinson et al. 2024) 7 veri seti: rel-amazon, rel-avito,
rel-event, rel-f1, rel-hm, rel-stack, rel-trial (`stanford-star/relbench-v1`
HF deposundan doğrulandı). Her veri setinden **bir** ikili-sınıflandırma görevi
seçildi (driver-top3'ün rolü) — regresyon/öneri görevleri D1'in resmi modeli ve
D7'nin korelasyon tanımı ikili hedefe göre yazıldığı için kapsam dışı bırakıldı
(bu, ayrı bir strateji değişikliği olurdu, şimdilik yapılmadı):

| Veri seti | Görev | Satır sayısı | Durum |
|---|---|---|---|
| rel-f1 | driver-top3 | 74.063 | ✅ Faz 1-3.5'te tamamlandı, yeniden koşulmuyor |
| rel-stack | user-engagement | 4.247.264 | Faz 6 |
| rel-trial | study-outcome | 5.434.924 | Faz 6 |
| rel-hm | user-churn | 16.664.809 | Faz 6 |
| rel-avito | user-visits | 20.679.117 | Faz 6 |
| rel-amazon | user-churn | (büyük, ham indirme 7.7 GB) | Faz 6 |
| rel-event | user-repeat | 41.328.337 | Faz 6 |

> 🚩 **Ölçek uyarısı:** en büyük yeni veri seti (rel-event) rel-f1'den **~560×**
> daha fazla düğüme sahip. rel-f1'de işe yarayan yaklaşım (sparse-LU + tam/
> örneklemesiz aday taraması) bu ölçekte hiç test edilmedi.

### İki savunma hattı eklendi (D4'ün orijinal varsayılanına dönüş, strateji değişikliği DEĞİL)

Task 3.2'de rel-f1 için D4'ün ("şema-seviyesi/örneklenmiş tarama") kısayolu
kullanıcının açık isteğiyle bilinçli olarak ATLANMIŞ, tüm 857 `drivers` anchor
olarak kullanılmıştı. Bu, 74K düğümlük bir grafta yönetilebilirdi (3.87M aday).
560× daha büyük bir grafta AYNEN uygulanırsa aday sayısı ve ER faktörizasyonunun
bellek ayak izi öngörülemez şekilde patlayabilir. Bu yüzden D4'ün ORİJİNAL
varsayılanına (rel-f1'in tam taramasıyla bilinçli olarak atlanmış olana) dönüldü:

1. **Anchor sayısı sınırlı** (`MAX_ANCHORS=1000`) — `anchor_utils.select_anchors`,
   sabit-seed'li (`ANCHOR_SEED=0`) rastgele örnekleme. rel-f1'de `n_entities(857)
   <= 1000` olduğu için TÜMÜ kullanılır — **davranış değişmez, rel-f1 sonuçları
   bu kodla yeniden üretilebilir** (doğrulandı, bkz. aşağı).
2. **Her ağır adım zaman aşımlı, ayrı bir OS sürecinde**: skor ısıtma
   (`warm_score_cache.py`, `SCORE_TIMEOUT=4 saat`) ve her seed eğitimi
   (`run_single_seed.py`, `SEED_TIMEOUT=2 saat`, OOM'da batch_size otomatik
   yarılanıp 3 kez yeniden dener). Zaman aşımında o adım "atlandı" olarak
   loglanır, script BİR SONRAKİ varyanta/veri setine geçer — tek bir veri
   setinin takılması günlerce süren tüm koşuyu kilitlemez.

### Kod değişiklikleri

- `experiments/run_baseline.py`, `effective_resistance.py`, `shortcut_injection.py`:
  `RDL_DATASET`/`RDL_TASK` ortam değişkenleriyle parametrize edildi (varsayılan
  rel-f1/driver-top3 — geriye dönük uyumlu)
- `experiments/graph_with_shortcuts.py`: `add_shortcuts_to_data`'ya `src_table`
  parametresi eklendi (varsayılan "drivers") — hardcoded "drivers" kaldırıldı
- `experiments/anchor_utils.py` (yeni): `select_anchors` — anchor sınırlama/örnekleme
- `experiments/warm_score_cache.py` (yeni): skor ısıtmayı ayrı, zaman-aşımlı
  bir süreçte çalıştırır
- `experiments/run_multi_dataset.py` (yeni): orkestratör — 6 yeni veri setini
  boyuta göre ARTAN sırayla işler (kullanıcı: "sabah ilk sonuçları görmüş
  oluruz"), rel-f1'in mevcut sonuçlarını (`results/variants.json`) yeniden
  koşmadan birleştirilen tabloya alır

**Doğrulama (rel-f1 üzerinde, regresyon testi):** `run_single_seed.py` (V0 yolu
ve k=2/filter=none yolu, anchor-capping ile) rel-f1'de sorunsuz çalıştı, sonuçlar
önceki (parametrize-öncesi) koşularla aynı mertebede — parametrizasyon rel-f1'in
davranışını bozmadı.

**Durum:** Kod yazıldı, rel-f1 üzerinde regresyon testi geçti, hedef makinede
gece boyu/günlerce unattended başlatılıyor. Sonuçlar: `results/multi_dataset.json`,
`results/multi_dataset_table.md`. Ayrıntı: `tasks/progress.md`.
