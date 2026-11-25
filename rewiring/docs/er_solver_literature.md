# Ölçeklenebilir ER çözücü — literatür taraması ve seçenekler (Hafta 3–4 girdisi)

Tarih: 2026-11-25. Amaç: Hafta 3–4 çözücüsünü (B seçeneği: yerel/ölçeklenebilir ER, LCC kavramını ortadan
kaldıran) tasarlamadan önce literatürdeki karşılıkları görmek. Hocanın planındaki "Localized Subgraph Resistance
Solver + FAISS ANN" fikri ayrıca değerlendirildi. Karar bu dokümanda **verilmez**; seçenekler §5'te.

Yöntem: hedefli web/arXiv taraması (birincil kaynaklar okunarak). Teorem/eşitlik numaraları kaynağın HTML
sürümünden alındı; "[doğrulanmadı]" işaretli ayrıntılar yalnızca özetten geliyor.

---

## 1. ER nedir, bizde nerede kullanılıyor

**Tanım.** Grafın her kenarını 1 ohm'luk bir direnç say. u ile v arasına 1 amper akım verildiğinde oluşan
gerilim farkı *effective resistance*'tır: `R_uv = (e_u − e_v)ᵀ L⁺ (e_u − e_v)`. Burada `L⁺`, Laplacian'ın
pseudoinverse'i (Black vd., 2023, §3). Sezgi: u–v arasında çok sayıda kısa ve paralel yol varsa R küçüktür.
Yollar dar bir boğazdan geçiyorsa R büyüktür. ER, rastgele yürüyüşün gidiş-dönüş süresiyle (*commute time*)
orantılıdır: `C_uv = 2m·R_uv`.

**Neden GNN'de önemli.** Black vd. (2023), iki düğüm arasındaki ER'nin yüksekliğinin o çift arasındaki
*over-squashing*'i (mesajın darboğazda ezilmesi) sınırladığını gösteriyor. Grafın toplam direnci
(`R_tot`, tüm çiftlerin ER toplamı) over-squashing'in küresel ölçüsü olarak öneriliyor. Aynı aile:
Topping vd. (2022) eğrilik (BFC/SDRF, yerel ölçü), Arnaiz-Rodríguez vd. (2022) DiffWire (commute time,
türevlenebilir). Rewiring survey'i (arXiv 2411.17429) direnç tabanlı yöntemleri "küresel", eğrilik
tabanlıları "yerel" olarak sınıflıyor.

**Bizdeki kullanım** (`src/rewiring/rewiring/shortcut_injection.py`, `src/rewiring/solvers/effective_resistance.py`):
1. Anchor düğümlerden (görev varlıkları, ör. sürücüler; büyük setlerde `max_anchors` ile örneklenir)
   k-hop (k=2/3) aday çiftleri `(u, v)` çıkarılır (Cheng & Luo Eq. 7 genellemesi).
2. `er_topm` / `hybrid_topm` filtrelerinde her aday, **ER'nin kendisiyle değil**, Black vd. Teorem 4.1'in
   kapalı formuyla skorlanır: `ΔR_tot = n · B²_uv / (1 + R_uv)`. Bu skor, (u,v) kenarı eklenirse toplam
   direncin ne kadar düşeceğini verir. `B²_uv = ‖L⁺(e_u − e_v)‖²` *biharmonik uzaklık*tır.
3. Skorlar min-max normalize edilir, top-m kenar enjekte edilir (`hybrid`: 0.5·semantik + 0.5·ER).
4. Hesap: tüm tablolar tek bir tipsiz homojen grafa birleştirilir; **yalnızca en büyük bağlı bileşen (LCC)**
   alınır; grounded Laplacian SuperLU ile bir kez faktörize edilir; her aday çift için bir çözüm yapılır.

**Yeni çalışmadaki rolü.** Karşılaştırma noktası RelBench'tir (rewiring'siz graf); legacy yalnızca kod kaynağı.
ER, "yalnızca yapıya bakarak kenar ekleme" yönteminin skoru: görevden habersiz, grafın darboğazlarını açmaya
çalışır. Dört bileşenli planda görev-güdümlü şablonlar (öğrenilebilir kapılar) bunun karşısında durur; ER
bir yapısal rewiring karşılaştırması ve/veya şablonlar için aday filtresi olarak kullanılabilir. Bütün veri
setlerinde koşabilmesi gerekiyor. Gereken doğruluk: sıralama (top-m) doğru olmalı, mutlak değer değil.

**İki olası seçim kriteri (K0):**
- `R_uv` büyük olan çiftleri bağlamak (çift düzeyi darboğaz; Miquel-Oliver vd. 2026 ERR).
- `ΔR_tot` büyük olan kenarı eklemek, yani grafın toplam direncini en çok düşürmek (Black vd. 2023 GTR; mevcut
  kod). İki kriter aynı şey değil: ikincisi kenarın grafın geneline etkisini de sayar.

## 2. Sorunumuz (ölçülmüş)

| Sorun | Kanıt | Kök neden |
|---|---|---|
| Faktörizasyon büyük setlerde bitmiyor | rel-hm `er_factorize` 3 sa'te kapanmadı, RSS 6,4–7,6 GB (`windows_week2b_report.md`) | Doğrudan (LU) çözücü: fill-in, hub düğümler |
| Çift başına çözüm pahalı | rel-trial `er_score` ~1 sn/çift; 10⁵–10⁶ aday | Her çift için n boyutlu tam çözüm; `B²` tüm vektörü istiyor |
| LCC dışı adaylar `0.0` alıyor | rel-stack 397k düğüm LCC dışı (170k user, 87k badge), rel-avito 46,5k | ER yalnızca LCC'de; `shortcut_injection.py:401` sessizce 0 atıyor → min-max sonrası sistematik sapma |

**Önemli yapısal gözlem:** `B²_uv` küresel bir büyüklük (`L⁺(e_u − e_v)` vektörünün tüm grafa yayılan normu).
`R_uv` ise yalnızca bu vektörün iki girdisi. Bu yüzden "yerel" yöntemler `R_uv` için doğal, `ΔR_tot` için değil.

## 3. Literatürdeki senaryolar ve yapılanlar

### 3.1 Rewiring literatürü ER'yi nasıl hesaplıyor
- **Black vd. (2023), GTR:** her adımda `B²/(1+R)`'yi en büyükleyen kenarı ekleyen açgözlü algoritma.
  Naif O(n³) (L⁺ SVD ile), Laplacian çözücü + JL ile O(m polylog n + n² polylog n) [doğrulanmadı].
  Deneyler küçük graflarda (TUDataset, Cora). Graf **bağlı** varsayılıyor (§2.1).
- **Miquel-Oliver vd. (2026), ERR:** tüm çiftlerin ER'si, her adımda argmax; Cora/CiteSeer boyutu (≤3,3k düğüm).
  Yönlü durumda çiftler aynı güçlü bileşenle sınırlanıyor ("farklı SCC'ler arasında direnç sonlu değil").
- **DiffWire (2022):** commute time'ı spektral bir gömmeyle (CT-Layer) öğreniyor; tam ER hesabı yok.
- **CBERR (2026, Neurocomputing):** topluluk düzeyindeki alt graflarda ER; ölçek için graf bölümleme.
  [yalnızca özet okundu]

**Sonuç:** rewiring literatürü ER'yi ya küçük graflarda tam hesaplıyor ya da bölümlüyor. 10⁶–10⁷ düğümlü
ilişkisel graflarda ER-rewiring yapan bir çalışma bulmadım. Bu boşluk bizim katkımız olabilir.

### 3.2 Büyük graflarda ER/biharmonik hesaplama (algoritma literatürü)

| Yöntem | Fikir | Hata | Ön koşul | Bize uygunluk |
|---|---|---|---|---|
| **Spielman & Srivastava (2008/2011)** JL sketch | `R_uv = ‖W^{1/2}B L⁺(e_u−e_v)‖²` bir Öklid uzaklığı. k = O(log n/ε²) rastgele izdüşüm, her biri bir Laplacian çözümü. Sonra her sorgu O(k) | (1±ε) çarpımsal | Laplacian çözücü (CG+AMG) | **Yüksek.** Aynı hile `B²` için de geçerli: `B²_uv = ‖L⁺(e_u−e_v)‖²` da bir Öklid uzaklığı → `Q L⁺` ile sketch. Bağlantısız grafta bileşen başına doğal. |
| **Peng vd. (KDD 2021)** yerel | `L⁺ = Σ Pⁱ D⁻¹` serisini ℓ terimde kesip rastgele yürüyüşle tahmin | ±ε toplamsal | Graf bağlı, **karışma süresi küçük** (ispatlı: uzun karışmalı graflarda yerel algoritma mümkün değil) | Orta. Yalnızca `R_uv`; varsayımı bizim graflarda ölçülmedi |
| **Yang & Tang (SIGMOD 2023)** AMC/GEER | Aynı seri; uyarlamalı MC + seyrek matris-vektör | ±ε toplamsal | λ (spektral) ön-hesap O(m) | Orta. 65M düğümlü graflarda test edilmiş; yalnızca `R_uv` |
| **Liao vd. (SIGMOD 2023/2024)** landmark | Kolay ulaşılan bir landmark düğümü topraklayıp push/yürüyüş; tek-kaynak sorgu (bir u'dan tüm v'lere) | toplamsal, ispatlı (2024: indeks) | Hub düğüm (bizde var) | **Yüksek (R için).** Grounded Laplacian'ımızın yerel/yaklaşık karşılığı; tek-kaynak = anchor merkezli adaylarımız |
| **Liu, Zehmakan & Zhang (KDD 2024)** biharmonik | `β(s,t) = ‖h‖² − (h·1)²/n`, h kesik seriden; Push/STW/SWF | ±ε | Bağlı, iki parçalı değil | **Tek doğrudan `B²` kaynağı**; Push en kötü O(m log(n/ε)) |
| **Rayleigh monotonluğu** (Doyle & Snell; yerel sınırlar arXiv 2102.08441) | u,v çevresinde d-hop top: dışarıyı **kesmek** R'yi artırır (üst sınır), sınırı **kısa devre** etmek R'yi azaltır (alt sınır); fark d ile monoton daralır | iki taraflı, deterministik | yok | **Hocanın "localized subgraph" fikrinin teorik zemini** (yalnızca `R_uv` için) |
| **Schur complement** (Durfee vd., arXiv 1802.09111) | Düğüm eleme ER'yi korur; aday düğümlere indirgenmiş küçük graf | spektral ε | çözücü | Düşük–orta; uygulaması ağır |

### 3.3 Bağlantısız graflar
- Black vd., Peng vd., Liu vd. hepsi **bağlı graf** varsayıyor. Miquel-Oliver vd. yönlü durumda çiftleri aynı
  bileşenle sınırlıyor.
- Matematik açık: bağlantısız grafta `L⁺` bileşen başına bloklu-köşegendir. **Aynı bileşendeki çiftler için
  `R_uv` ve `B²_uv` o bileşenin kendi değerine birebir eşittir.** Farklı bileşenler arası direnç sonsuzdur,
  `L⁺`'tan okunan sonlu değer anlamsızdır. k-hop adaylarımız tanım gereği her zaman aynı bileşende. Yani
  "LCC dışı = skorlanamaz" varsayımı yanlış: bu adaylar skorlanabilir, şu an yalnızca skorlanmıyor.
- `R_tot` bağlantısız grafta sonsuz. Teorem 4.1 bileşen içinde uygulanınca n yerine **bileşen boyutu n_c**
  gelir: `ΔR_tot^(c) = n_c · B²/(1+R)`. Küçük adacıklardaki adaylar kendiliğinden düşük skor alır (kullanıcı +
  rozet yıldızında R ≤ 2, B² küçük). Bu, `0.0`'ın keyfi sapmasının yerine ilkeli bir sıralama koyar. Ama
  **n mi n_c mi kullanılacağı bir karar** (§5, K2).

### 3.4 Uyarı: büyük graflarda ER bilgisiz olabilir
von Luxburg, Radl & Hein (JMLR 2014): büyük rastgele komşuluk graflarında commute time (∝ ER), uygun
ölçeklemeyle `1/d_u + 1/d_v`'ye yakınsıyor; yani yalnızca uç düğüm derecelerini yansıtıyor, global yapıyı
değil. DiffWire'ın Lovász sınırı da aynı şeyi söylüyor: spektral boşluk büyüdükçe commute time bilgisizleşiyor.
Bu **test edilebilir**: rel-f1'de
`R_uv` ile `1/d_u + 1/d_v` arasındaki korelasyonu ölçmek. `B²` (dolayısıyla `ΔR_tot`) bu yozlaşmaya daha
dayanıklı (biharmonik uzaklığın motivasyonu bu), ama bizim graflarda ölçülmedi.

## 4. Hocanın önerisi: "Localized Subgraph Resistance Solver + FAISS ANN"

Planda iki parça var. Bunların ne kastettiği plan metninde ayrıntılı değil; aşağıdaki yorum benim, hocayla
teyit edilmeli.

**(a) Localized subgraph solver.** En makul okuma: her aday (u,v) için ER'yi tüm graf yerine çevresindeki
d-hop alt grafta hesaplamak. Literatür karşılığı: Rayleigh kesme/kısa devre sınırları (§3.2). Ayrıca Peng vd.
ve Liao vd.'nin yerel algoritmaları.
- ✔ `R_uv` için ilkeli: kesilmiş alt graf üst sınır, sınırı kısa devre edilmiş alt graf alt sınır verir.
  Sınırlar daralmıyorsa d büyütülür (uyarlamalı, hata kontrollü).
- ✔ LCC sorununu kendiliğinden çözer: adacıktaki aday kendi küçük alt grafında kesin skorlanır.
- ✔ Çift başına maliyet grafın boyutundan bağımsız (alt graf boyutuna bağlı) → O(|V|) hedefiyle uyumlu.
- ✘ **`ΔR_tot`'u yerelleştiremez:** `B²` küresel. Kriter `R_uv` ise sorun değil; kriter `ΔR_tot` ise `B²`
  için ayrı bir küresel tahmin gerekir (S4).
- ✘ Hub düğümlerde (rel-f1 races, rel-hm articles) 2–3 hop top grafın büyük kısmını kapsayabilir; yerellik
  ilişkisel graflarda düşündüğümüzden zayıf olabilir. Ölçülmeli.

**(b) FAISS ANN.** İki olası okuma:
1. *Enjeksiyon şablonları için* (type-wise kNN, behavioral similarity): öznitelik gömmelerinde en yakın
   komşu aramak. Bu ER ile ilgili değil, Hafta 7–8 şablon modülünün aday üreticisi. Literatürde standart.
2. *ER gömmesinde arama:* JL sketch ile her düğüm k boyutlu bir vektör olur ve `R_uv ≈ ‖z_u − z_v‖²`. Böylece
   FAISS "en düşük/yüksek dirençli çiftleri" k-hop sınırı olmadan bulabilir. Bu, Spielman–Srivastava
   yapısının doğal uzantısı. `B²` için ikinci bir sketch ile `ΔR_tot` da aynı şekilde sorgulanır.

İkinci okuma ER çözücüsüyle tutarlı, birinci okuma plan metniyle ("type-wise kNN") daha uyumlu. **Hocaya
sorulacak.**

## 5. Bizim senaryomuz için seçenekler

Ortak zemin (hepsinde): tek Laplacian, bileşen başına çözüm (topraklama her bileşende bir düğüm) veya
bileşen-farkında yerel hesap. LCC kısıtı kalkıyor; `0.0` ataması kaldırılıyor.

| | Seçenek | Ne hesaplar | Maliyet (kaba) | Artı | Eksi |
|---|---|---|---|---|---|
| **S1** | **JL sketch (R ve B² için)**, iteratif çözücü (CG + AMG ön-koşullayıcı), bileşen başına | `R_uv` ve `ΔR_tot`, (1±ε) | ~2k Laplacian çözümü, her biri ~O(m); sorgu O(k). Faktörizasyon yok | İki kriteri de destekler; LCC sorunu matematiksel olarak çözülür; ANN ile birleşebilir | k–ε dengesi: teorik k binler, pratikte 100–400 ile sıralama hatası ölçülmeli; tek seferlik küresel maliyet; AMG bağımlılığı (`pyamg`) |
| **S2** | **Anchor merkezli tek-kaynak** (Liao tarzı): anchor başına `L⁺e_u` ve `L⁺²e_u` çözümü + köşegenler için sketch (Hutchinson/JL) | `R_uv` ve `ΔR_tot`; anchor sütunu kesin, köşegenler yaklaşık | anchor sayısı × 2 çözüm + k sketch çözümü | Adaylarımız zaten anchor merkezli; kesinliğe S1'den yakın | Köşegen tahmini yine sketch; anchor sayısı büyürse (rel-hm) maliyet artar |
| **S3** | **Rayleigh yerel alt graf** (hocanın (a)'sı): aday başına d-hop top, kesme/kısa devre iki taraflı sınır | Yalnızca `R_uv` (sınırlarla) | aday başına küçük çözüm; hub'larda büyüyebilir | Hata sınırı deterministik; en basit; tamamen yerel; LCC sorunu kendiliğinden yok | `ΔR_tot`'u hesaplayamaz; hub'larda yerellik zayıf |
| **S4** | **Hibrit:** `R_uv` yerel (S3), `B²` küresel sketch (S1'in yarısı) | `ΔR_tot` | S1'den biraz ucuz | Hocanın yerel fikrini kullanır, ΔR_tot'u destekler | İki farklı yaklaşıklık türü; hata analizi karmaşık |

Her seçenekte doğrulama aynı: kesin çözücü (`EffectiveResistanceSolver`) rel-f1'de referans; ölçüt top-m
kesişimi ve Spearman sıra korelasyonu; ayrıca rel-trial'da süre (<15 dk hedefi).

**Seçenek, kriter kararına (K0) bağlı.** Karşılaştırma noktamız RelBench (rewiring'siz); legacy ile
karşılaştırılabilirlik bir ölçüt değil. Kriter `R_uv` ise S3 (hocanın önerisi) en doğal ve en basit yol.
Kriter `ΔR_tot` ise S1 (veya S4). Kriteri seçmeden önce K4 ölçümleri, `R_uv`'nin k-hop adaylarımız arasında
bilgi taşıyıp taşımadığını (yoksa yalnızca derece mi yansıttığını) gösterir.

## 6. Karar bekleyenler

- **K0 — Kriter:** `R_uv` mi, `ΔR_tot` mi (§1). Çözücü seçimi buna bağlı.
- **K1 — Seçenek:** S1 / S2 / S3 / S4.
- **K2 — Bağlantısız graf ölçeği (yalnızca kriter `ΔR_tot` ise):** Teorem 4.1'de `n` (tüm graf) mı, `n_c` (adayın bileşeni) mı? `n_c`
  teoremin bileşen içi okuması; `n` tüm adaylarda sabit bir çarpan (sıralamayı yalnızca B²/(1+R) belirler,
  adacık adayları LCC adaylarıyla aynı ölçekte yarışır).
- **K3 — Hocaya:** "localized subgraph" ve "FAISS ANN"in tam olarak neyi kastettiği (§4).
- **K4 — Ölçüm önerisi (ucuz, rel-f1, Mac):** (i) `R_uv` ~ `1/d_u+1/d_v` korelasyonu (von Luxburg
  yozlaşması); (ii) spektral boşluk λ (yerel yöntemlerin ön koşulu); (iii) hub'larda 2–3 hop top boyutu.

## Kaynaklar

- Arnaiz-Rodríguez, A., Begga, A., Escolano, F., & Oliver, N. (2022). DiffWire: Inductive graph rewiring via the Lovász bound. *LoG 2022*, PMLR 198. [arXiv:2206.07369](https://arxiv.org/abs/2206.07369)
- Black, M., Wan, Z., Nayyeri, A., & Wang, Y. (2023). Understanding oversquashing in GNNs through the lens of effective resistance. *ICML 2023*, PMLR 202, 2528–2547. [arXiv:2302.06835](https://arxiv.org/abs/2302.06835)
- CBERR: Community-based effective resistance graph rewiring (2026). *Neurocomputing*. [ScienceDirect](https://sciencedirect.com/science/article/abs/pii/S0925231226004133)
- Doyle, P. G., & Snell, J. L. (1984/2000). *Random walks and electric networks*. [arXiv:math/0001057](https://arxiv.org/abs/math/0001057)
- Durfee, D., Gao, Y., Goranci, G., & Peng, R. (2018). Dynamic effective resistances and approximate Schur complement on separable graphs. [arXiv:1802.09111](https://arxiv.org/abs/1802.09111)
- Liao, M., Li, R.-H., Dai, Q., Chen, H., Qin, H., & Wang, G. (2023). Efficient resistance distance computation: The power of landmark-based approaches. *SIGMOD 2023*. [PDF](https://mhliao516.github.io/paper/landmark.pdf)
- Liao, M., Zhou, J., Li, R.-H., Dai, Q., Chen, H., & Wang, G. (2024). Efficient and provable effective resistance computation on large graphs: An index-based approach. *Proc. ACM Manag. Data 2*(3), 133. [PDF](https://ronghuali.github.io/PaperFiles/Efficient%20and%20Provable%20Effective%20Resistance%20Computation%20on%20Large%20Graphs%20an%20Index-based%20Approach.pdf)
- Liu, C., Zehmakan, A. N., & Zhang, Z. (2024). Fast query of biharmonic distance in networks. *KDD 2024*. [arXiv:2408.13538](https://arxiv.org/abs/2408.13538)
- Miquel-Oliver vd. (2026). Effective resistance rewiring. *ICLR 2026 GRaM Workshop*. [arXiv:2603.11944](https://arxiv.org/abs/2603.11944)
- Optimal intervention in transportation networks (yerel kesme/kısa devre sınırları). [arXiv:2102.08441](https://arxiv.org/abs/2102.08441)
- Peng, P., Lopatta, D., Yoshida, Y., & Goranci, G. (2021). Local algorithms for estimating effective resistance. *KDD 2021*, 1329–1338. [arXiv:2106.03476](https://arxiv.org/abs/2106.03476)
- Spielman, D. A., & Srivastava, N. (2011). Graph sparsification by effective resistances. *SIAM J. Comput. 40*(6). [arXiv:0803.0929](https://arxiv.org/abs/0803.0929)
- Topping, J., Di Giovanni, F., Chamberlain, B. P., Dong, X., & Bronstein, M. M. (2022). Understanding over-squashing and bottlenecks on graphs via curvature. *ICLR 2022*. [arXiv:2111.14522](https://arxiv.org/abs/2111.14522)
- von Luxburg, U., Radl, A., & Hein, M. (2014). Hitting and commute times in large random neighborhood graphs. *JMLR 15*(52), 1751–1798. [JMLR](https://jmlr.org/papers/v15/vonluxburg14a.html)
- Yang, R., & Tang, J. (2023). Efficient estimation of pairwise effective resistance. *Proc. ACM Manag. Data 1*, 16 (SIGMOD 2023). [arXiv:2312.06123](https://arxiv.org/abs/2312.06123)
- Rewiring survey (2024). Graph rewiring in GNNs to mitigate over-squashing and over-smoothing: A survey. [arXiv:2411.17429](https://arxiv.org/abs/2411.17429)

*Not: Bu tarama yapay zekâ destekli araçlarla yapıldı; teorem numaraları birincil kaynakların HTML
sürümlerinden kontrol edildi, Black vd. Teorem 4.1'in tam ifadesi ise legacy'deki sayısal doğrulamaya
(`legacy/tests/test_er.py`; henüz `rewiring/tests/`e taşınmadı) dayanıyor.*
