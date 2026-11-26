# Kenar ekleme ölçütü: ER'den sonra ne? Literatür taraması ve seçenekler

Tarih: 2026-11-26. Girdi: ER tanı deneyinin sonucu (`results/diagnostic/er/report.md`, protokol §4 kural 4).
Bu doküman **karar vermez**; karar §6'daki seçenekler üzerinden kullanıcıyla verilir.

**Soru.** Kenar eklerken neyi ölçüt alacağız? Şart: tek bir algoritma tanımlanacak ve rel-f1'in de, rel-stack'in de
(ve öbür RelBench setlerinin de) görevlerinde aynı algoritma çalışacak. Göreve özel bir şey yazılmayacak (zorunda
kalınmadıkça).

**Yöntem.** Hedefli web/arXiv taraması (2026-11-26). Birincil kaynakların özetleri ve gerektiğinde tam metni
okundu. "[özetten]" işaretli sayılar kaynağın kendisinde satır satır doğrulanmadı. AI destekli tarama: arama ve
özetleme Claude ile yapıldı, kaynakların varlığı tek tek kontrol edildi.

---

## 0. Kısa sonuç

1. **Görevden tamamen bağımsız yapısal ölçütlerin (ER, spektral boşluk, eğrilik, difüzyon) gerçek verideki
   kaydı zayıf.** Bağımsız değerlendirmeler, bu tür rewiring'in gerçek düğüm sınıflandırma verisinde nadiren
   fayda sağladığını buluyor (Tortorella & Micheli, 2025; Saber & Salehi-Abari, 2025). Bizim M2 sonucumuz da bu
   tabloya uyuyor: ER, alakayı ayırt etmiyor.
2. **RDB'ye özgü en yakın çalışma (Cheng & Luo, ICML 2026), "tek bir kural her göreve uymaz" sonucuna
   varıyor.** Sınıflandırma görevleri öznitelik-benzerliği kenarlarından, regresyon zamansal süreklilik
   kenarlarından, öneri görevleri davranışsal benzerlik kenarlarından fayda görüyor. Yanlış şablon zarar
   veriyor. Çözümleri: tek algoritma, ama hangi şablonun açık kalacağı **görev başına öğrenilen kapılarla**
   seçiliyor.
3. **Önemli konumlandırma uyarısı:** Planımızın 1. bileşeninin tamamı (kolon/tablo Hard-Concrete L0 kapıları,
   VIB, dört şablon: type-wise kNN, two-hop, behavioral similarity, temporal continuity, şablon kapıları g_k)
   Cheng & Luo'da zaten var. Bu bileşen katkı olarak sunulamaz. **Baseline'ımız** olur.
4. **Görevden bağımsız ve RelBench'in tamamında işe yaradığı gösterilmiş tek yapısal kural şemadan geliyor:**
   RelGNN'in atomic route'ları (ICML 2025, 30 görev). Kural, görev etiketine değil şemaya (birincil ve yabancı
   anahtarlara) bakıyor.
5. **Öğrenilen ama görevden bağımsız yapı öğrenimi mümkün.** Etiketsiz öğrenen (SUBLIME) ve graflar arası
   transfer edilen (GraphGLOW) örnekleri var. RDB'de bu yolu deneyen bir çalışma bulamadık. Bu bir boşluk; aynı
   zamanda bizim için bir fırsat.

---

## 1. "Görevden bağımsız" iki farklı şey olabilir

Seçenekleri tartmadan önce bu ayrım netleşmeli:

| | (a) Seçilen kenarlar görevden bağımsız | (b) Algoritma aynı, ayarı görevden öğreniliyor |
|---|---|---|
| Ne demek | Veritabanı başına **tek bir graf** üretilir; driver-dnf de driver-top3 de aynı eklenmiş kenarları görür | Her görevde aynı kod çalışır, ama hangi kenarların kalacağı o görevin eğitiminden öğrenilir |
| Örnek | ER/FoSR/DIGL rewiring, RelGNN atomic route, SUBLIME | Cheng & Luo kapıları, PR-MPNN, HGSL |
| Artı | Ucuz, bir kez hesaplanır, sızıntı riski yok, yorumlanabilir | Görevin ihtiyacına uyar |
| Eksi | Görevin ihtiyacını bilemez (bizim M2 bulgumuz) | Göreve göre ayrı eğitim; Cheng & Luo zaten yaptı |

Sizin "rel-f1'i de rel-stack'i de aynı algoritmayla geçirelim" şartını iki seçenek de karşılıyor. "Görev özelinde
çalışmasın" şartını ise yalnızca (a) tam karşılıyor. Literatürün bize söylediği: (a) tek başına genelde yetmiyor,
(b) ise RDB'de alınmış durumda. Aradaki boşluk §5'te.

---

## 2. Literatür haritası

### 2.1 Yapısal, kural tabanlı (görevden bağımsız, (a) türü)

Hepsi aynı soruyu soruyor: "mesaj A'dan B'ye rahat ulaşabiliyor mu?" (*over-squashing*). Hiçbiri "B'nin bilgisi
A'nın tahmini için alakalı mı?" diye sormuyor.

| Yöntem | Ölçüt (sade) | Not |
|---|---|---|
| GTR (Black vd., 2023) | Toplam direnci en çok düşüren kenar (bizim `ΔR_tot`) | Bizim ER hattımızın kaynağı |
| FoSR (Karhadkar vd., 2023) | Grafın "genişleme" gücünü (spektral boşluk) en çok artıran kenar | Küresel, ucuz yaklaşık |
| SDRF / BORF (Topping vd., 2022; Nguyen vd., 2023) | Eğriliği çok negatif (darboğaz) kenarların çevresine kenar | Yerel |
| LASER (Barbero vd., ICLR 2024) | Darboğazı aç ama yalnızca yakın çevrede, seyrek kal | Spektral yöntemlerin yerelliği bozduğunu gösteriyor |
| DIGL (Klicpera vd., NeurIPS 2019) | Rastgele yürüyüşün (PPR / ısı çekirdeği) en sık uğradığı düğümleri bağla | Birçok veri setinde tutarlı kazanç rapor edildi; bugün standart baseline |
| Graph Cascades (Pindiprolu vd., NeurIPS 2026) | Çok-adımlı yollarla tekrar tekrar desteklenen çiftleri bağla, O(\|V\|+\|E\|) | Teoriyi ER ile kuruyor; düşük dereceli ve darboğazlı graflarda başarısızlığı öngörüyor [özetten] |
| RAwR (Porcedda vd., 2026) | Yapısal "rolü" aynı düğümleri ortak bir temsilci (sanal) düğüme bağla | Uç durumda tek sanal düğüme indirgeniyor [özetten] |
| Sanal düğüm (Southern vd., 2024) | Herkesi tek bir küresel düğüme bağla | Etkisi grafın spektrumuyla sınırlanıyor |

**Kanıtın durumu.**
- Tortorella & Micheli (Pattern Recognition Letters 2025) bu yöntemleri sistematik karşılaştırıyor. Gerçek
  veride rewiring'in mesaj iletici modellere pratikte nadiren fayda verdiğini buluyorlar.
- Saber & Salehi-Abari (2025) nedensel bir analiz yapıyor. Düğüm sınıflandırmada rewiring çoğu zaman
  over-squashing'i bile azaltmıyor; performans değişimi over-squashing'le birlikte hareket etmiyor.
- Teori tarafında Di Giovanni vd. (ICML 2023), over-squashing'in gidiş-dönüş süresi (ER'nin katı) yüksek
  çiftlerde olduğunu kanıtlıyor. Yani ER, over-squashing'in **doğru** ölçüsü. Ama over-squashing'in görevin
  darboğazı olduğu varsayımı ayrı bir iddia.

RelBench görevlerinin hepsi düğüm (varlık) düzeyinde. Bu yüzden bu kanıt bize doğrudan uyuyor.

**RDB'de deneyen var mı?** Bulamadık. Cheng & Luo'nun karşılaştırdığı baseline'lar arasında yapısal rewiring
yöntemi yok.

### 2.2 Öznitelik tabanlı kural (görevden bağımsız)

- **Type-wise kNN:** aynı tablodaki, öznitelikleri en benzer satırları bağla. Cheng & Luo'da şablon (a).
- **Delaunay rewiring** (Attali vd., ICML 2024): grafı öznitelik uzayındaki üçgenlemeden yeniden kurar. Hem
  darboğazı hem aşırı yumuşamayı azaltıyor.
- **GRAPHITE** (ICLR 2026): ortak ayrık özniteliği olan düğümleri bir "öznitelik düğümü" üzerinden bağlar,
  homofiliyi kanıtlanabilir şekilde artırır.

Bunlar bizim **hocanın FAISS ANN önerisine** en yakın aile: FAISS, öznitelik uzayında en yakın komşuyu bulmanın
ölçeklenebilir aracı. ER'e değil, bu aileye hizmet ediyor.

### 2.3 Şema ve zaman tabanlı kural (görevden bağımsız)

- **RelGNN** (Chen, Kanatsoulis & Leskovec, ICML 2025): köprü ve hub tablolarındaki yolları şemadan otomatik
  çıkarıp tek adımda mesajlaştırıyor (atomic route). 30 RelBench görevinin çoğunda en iyi sonuç, %25'e varan
  kazanç. Bizim planın 2. bileşeni.
- **Two-hop shortcut** ve **temporal continuity** (aynı varlığın ardışık kayıtlarını bağla): Cheng & Luo
  şablonları (b) ve (d).
- **Meta-path** yöntemleri (MetaRTL, 2026): elle tasarlanan tip dizileri. RelGNN bunların elle seçilmesini
  eleştiriyor.

Gözlem: RDB'de görevden bağımsız işe yarayan kurallar **şemayı ve zamanı** kullanıyor, genel grafların
spektrumunu değil.

### 2.4 Öğrenilen, görevden bağımsız (sabit girdiler + etiketsiz hedef)

- **SUBLIME** (Liu vd., WWW 2022): yapıyı etiketsiz, kendi kendine denetimli (karşıtsal) öğreniyor. Hedef, orijinal
  veriden üretilen bir "çapa graf".
- **GraphGLOW** (Zhao vd., KDD 2023): **tek bir yapı öğrenici** birden çok graf üzerinde eğitiliyor, sonra
  dondurulup **görmediği graflara** uygulanıyor. Hedef grafta yalnızca GNN eğitiliyor. Graf başına optimize eden
  yöntemlerle başa baş, eğitimi çok daha hızlı [özetten]. Sizin "bir modeli eğitip her veri setine aynı
  girdilerle uygulayalım" fikrinin literatürdeki en yakın karşılığı bu.
- **İlişkisel temel modeller** (KumoRFM; KumoRFM-2, 2026): birçok veritabanında önceden eğitilip yeni
  veritabanında yeniden eğitim olmadan tahmin. Kenar seçmiyorlar, ama "veritabanları arası transfer edilen,
  tablo yapısından bağımsız girdi" fikrinin çalıştığını gösteriyorlar.

RDB'de, görevden bağımsız öğrenilen bir **kenar seçici** bulamadık.

### 2.5 Öğrenilen, görev-güdümlü ((b) türü)

- **Cheng & Luo (ICML 2026)**, "What Makes a Desired Graph for Relational Deep Learning?":
  - Teşhis: şemadan mekanik kurulan graf "bilgi yükü" (alakasız kolon/tablo) ve "anlamsal parçalanma" (uzun FK
    zincirleri) taşıyor.
  - Yöntem: L0 kolon/tablo kapıları + VIB + dört şablon, her biri öğrenilen bir kapıyla. Görev kaybıyla uçtan
    uca eğitiliyor.
  - Bulgu (bizim için en önemlisi): şablonun faydası **görev ailesine bağlı**. Uyumsuz şablon zarar veriyor
    (ör. zamansal görevlerde shortcut).
  - Sonuç: 26 RelBench görevinde RelGNN/RelGT'ye göre çoğunlukla iyileşme. Örnekler [özetten]: rel-stack
    user-engagement 91.62 (RelGNN 88.26), rel-f1 driver-top3 86.82 (RelGT 83.14).
  - Kod: `github.com/cy623/Structural_Optimizer_RDL`.
  - Bir baseline'ları da ilginç: **LLM-Struct** (GPT-4'e şema ve görev açıklaması verilip filtre ve kenar
    önerdiriliyor; etiket kullanılmıyor). Bazı görevlerde bu baseline onları geçiyor [özetten].
- **HGSL, PR-MPNN, IPR-MPNN:** görev kaybıyla öğrenilen yapı (heterojen / olasılıksal).

### 2.6 Veritabanı literatürü: join keşfi

ARDA, Hippasus, FeatNavigator ve "Retrieve, Merge, Predict" aynı soruyu tablo düzeyinde soruyor: hangi tabloyu,
hangi yoldan bağlarsak model iyileşir? Ortak sonuçları iki tane:
- Yol seçimi çoğunlukla **görev etiketine bakarak** yapılıyor.
- Asıl maliyet, adayları üretip denemekte. Erken budama şart.

Bu, bizim kenar düzeyindeki problemimizin tablo düzeyindeki kuzeni.

---

## 3. Matematiksel olarak ER dışında ne var?

"İki düğüm arasında kenar olmalı mı?" sorusunun sorulabileceği büyüklükler, ne ölçtüklerine göre:

| Büyüklük | Ne ölçer | Görev alakasıyla ilişkisi | Hesap |
|---|---|---|---|
| ER, gidiş-dönüş süresi, spektral boşluk, eğrilik | Mesajın ulaşabilirliği (darboğaz) | Dolaylı; bizim M2'de yok | Küresel/pahalı (ER), yerel (eğrilik) |
| PPR / ısı çekirdeği (difüzyon) | "u'dan başlayan yürüyüş v'ye ne sık uğrar": yakınlık + çok yolla desteklenme | Dolaylı; DIGL'de geniş veri setlerinde işe yaramış | **Yerel** (push algoritması), LCC sorunu yok |
| Ortak komşu / Adamic-Adar | Paylaşılan bağlantılar (ör. aynı yarışlara katılan iki sürücü) | Davranışsal benzerlik = Cheng & Luo şablon (c) | Yerel, ucuz |
| Yapısal rol (eşit bölümleme) | Düğümlerin graftaki "görev tanımı" benzerliği | Bilinmiyor | Orta |
| Öznitelik benzerliği | Satır içeriklerinin benzerliği (homofili) | Sınıflandırmada faydalı (Cheng & Luo) | FAISS ile ölçeklenir |
| Zaman yakınlığı | Aynı varlığın ardışık olayları | Regresyonda faydalı (Cheng & Luo) | Ucuz |
| Şema yolu tipi | Kenarın hangi tablo dizisinden geçtiği | RelGNN'in başarısının kaynağı | Ücretsiz |
| Karşılıklı bilgi (aday v'nin bilgisi ↔ u'nun hedefi) | Doğrudan alaka | **Doğrudan**, ama hedef = görev etiketi | Etiket gerekir |

Son satır asıl düğüm noktası. Alakayı doğrudan ölçen tek büyüklük hedefe bakıyor. Görevden bağımsız kalıp alakaya
yaklaşmanın literatürdeki yolu, görev etiketinin yerine **etiketsiz bir vekil hedef** koymak (SUBLIME'ın çapa
grafı, temel modellerin ön-eğitim hedefleri).

**Bizim için bir gözlem (literatür değil, bizim önerimiz):** RelBench görevlerinin çoğu "bu varlık önümüzdeki
pencerede ne yapacak?" biçiminde (sürücü yarışı bitirecek mi, kullanıcı etkileşecek mi, ürün satacak mı). Her
veritabanında zaman damgalı olay tablolarından **görevden bağımsız bir vekil hedef** türetilebilir: "varlığın
gelecek penceredeki aktivitesi" (olay sayısı, ilişkili kolonların değişimi). Bu, görev tanımına bakmadan, her
RDB'de aynı kuralla üretilir.

---

## 4. Bizim verimiz ne söylüyor?

- **M1:** rel-f1'de ER ≈ derece. rel-stack'te değil.
- **M2:** iki veri setinde de yüksek ER'li çiftler alakayı ayırt etmiyor. k=3'te zayıf, anlamsız bir "daha
  alakasız" eğilimi var.
- Bu, §2.1'deki dış kanıtla aynı yönde: darboğaz ölçüleri alaka ölçüsü değil.

Hâlâ bilmediğimiz şey: §3'teki öbür büyüklüklerin (PPR, ortak komşu, öznitelik benzerliği, zaman yakınlığı, yol
tipi) **bizim graflarımızda** alakayla ilişkisi ne? M2 altyapısı bunu ölçmeye hazır. Ölçüt değiştirmek, aynı
deneyi bu büyüklüklerle tekrar koşmak demek.

---

## 5. Boşluk: katkı nerede olabilir?

Cheng & Luo RDB'de görev-güdümlü yapı optimizasyonunu yaptı. RelGNN, şemadan görevden bağımsız yolu yaptı.
**Açık kalan:**

> Görev etiketine bakmadan, her RDB'de aynı kuralla üretilen sabit girdilerle (yapı, şema yolu, öznitelik, zaman)
> çalışan; etiketsiz bir hedefle (ör. gelecek aktivite) eğitilen ve veritabanları arasında transfer edilebilen bir
> **kenar seçici**. Bu seçici, Cheng & Luo'nun görev başına kapılarına karşı test edilir.

Bu çerçeve sizin iki endişenizi de karşılıyor:

- **"Görev özelinde olmasın":** seçici hiç görev etiketi görmüyor.
- **"ML modeline her daim sabit girdi bulamayabiliriz":** §3'teki girdilerin hepsi her RDB'de tanımlı.
  - Şema: her zaman var.
  - Zaman: RelBench'te her veritabanında var.
  - İlk satır gömmesi: RelBench encoder'ı her tablo için üretiyor.
  - Yapısal skorlar: graftan hesaplanıyor.
  - Girdi boyutu tablo sayısından bağımsız tutulabiliyor (çift başına sabit bir skor vektörü + yol tipi).

---

## 6. Seçenekler

| | Seçenek | Görevden bağımsız mı | Risk | Maliyet |
|---|---|---|---|---|
| A | Kural: ER yerine başka **tek** yapısal ölçüt (ör. PPR/DIGL) | Tam | Literatür ve M2'ye göre yüksek: alaka garantisi yok, legacy'deki gibi sıfır sonuç tekrarlanabilir | Düşük; PPR yerel olduğu için çözücü sorununu da çözer |
| B | Kural: Cheng & Luo şablonlarının hepsi sabit açık (kapısız), aynı graf her göreve | Tam | Cheng & Luo'ya göre yüksek: yanlış şablon zarar veriyor | Düşük |
| C | Tek algoritma, görev başına öğrenilen kapı (Cheng & Luo tarzı) | Yalnızca (b) anlamında | Katkı riski: bu zaten yayımlandı | Orta |
| D | **Görevden bağımsız öğrenilen seçici:** sabit girdiler + etiketsiz hedef, veritabanları arası transfer (§5) | Tam | Orta: etiketsiz hedefin görev alakasına ne kadar vekil olduğu bilinmiyor; RDB'de denenmemiş | Orta-yüksek |
| E | D + C'ye karşı hafif bir görev kapısı (D aday üretir, C budar) | Aday üretimi tam | Orta | Yüksek |

**Önerim: D'yi ana yön olarak al, önce ucuz bir tanıyla doğrula.**

1. **Tanı (M2'nin genişletilmesi):** Mevcut M2 altyapısıyla, §3'teki büyüklüklerin her birinin alakayla
   ilişkisini rel-f1 ve rel-stack'te ölç. Aynı zamanda etiketsiz vekil hedefle ("gelecek aktivite") ilişkisini
   de ölç.
   - Asıl soru: **vekil hedefe göre seçilen çiftler, görev etiketine göre de alakalı mı?**
   - Evetse D'nin temeli var. Hayırsa D zayıflar, C/E'ye kayarız.
2. **Seçim yanlılığına karşı:** ölçütleri rel-f1/rel-stack'e bakarak seçiyorsak, son değerlendirmeyi bu
   tanıda kullanılmayan setlerde (rel-avito, rel-amazon, rel-hm) yapalım. Bunu tanıdan önce ön-kayıta yazalım.
3. **Planın düzeltilmesi:** 1. bileşen (L0 + VIB + dört şablon) katkı listesinden çıkıp **Cheng & Luo
   baseline'ı** olarak ana karşılaştırmaya girer. Bileşen 2 (RelGNN) zaten bir baseline/backbone.
4. **ER ve FAISS:**
   - ER, D'nin girdilerinden biri olarak kalabilir (rel-stack'te dereceden bağımsız bilgi taşıyor).
   - Ana ölçüt değil.
   - Çözücü için PPR'nin yerel hesabı ER'den çok daha ucuz. FAISS, öznitelik benzerliği girdisi için kullanılır.

---

## 7. Hocaya sorulabilecekler (isteğe bağlı)

Hoca yön gösteriyor, karar bizde. Yine de iki şeyi konuşmak işe yarar:

1. "Planın 1. bileşeni Cheng & Luo (ICML 2026) ile birebir örtüşüyor. Onu baseline yapıp katkıyı görevden
   bağımsız seçiciye kaydırmamız sizce makale açısından yeterince güçlü bir hikâye mi?"
2. "FAISS ANN önerisi, öznitelik benzerliğiyle aday üretmek içindi, değil mi? (ER'le doğrudan ilgisi yok.)"

---

## 8. Sınırlar

- Tarama hedefliydi, sistematik değil (PRISMA yok). 2026'nın son aylarındaki çalışmalar eksik olabilir.
- Cheng & Luo'nun sonuç tablosu ve ablasyonları tam metinden değil, özetten okundu ([özetten] işaretli sayılar).
  Baseline olarak kullanmadan önce kodları ve tablolar doğrulanmalı. Ayrıca özette 26, girişte 23 görev
  yazıyor.
- Graph Cascades, RAwR ve GraphGLOW yalnızca özetten değerlendirildi.
- §3'teki "gelecek aktivite vekil hedefi" bizim önerimiz. Literatürde RDB için denenmiş hâlini bulamadık.

---

## Kaynakça

- Attali, H., Buscaldi, D., & Pernelle, N. (2024). Delaunay graph: Addressing over-squashing and over-smoothing using Delaunay triangulation. *ICML 2024*. https://proceedings.mlr.press/v235/attali24a.html
- Barbero, F., Velingker, A., Saberi, A., Bronstein, M., & Di Giovanni, F. (2024). Locality-aware graph rewiring in GNNs. *ICLR 2024*. https://arxiv.org/abs/2310.01668
- Black, M., Wan, Z., Nayyeri, A., & Wang, Y. (2023). Understanding oversquashing in GNNs through the lens of effective resistance. *ICML 2023*.
- Chen, T., Kanatsoulis, C., & Leskovec, J. (2025). RelGNN: Composite message passing for relational deep learning. *ICML 2025*. https://arxiv.org/abs/2502.06784
- Cheng, Y., & Luo, S. (2026). What makes a desired graph for relational deep learning? *ICML 2026*. https://arxiv.org/abs/2606.08491
- Chepurko, N. vd. (2020). ARDA: Automatic relational data augmentation for machine learning. *PVLDB 13*.
- Di Giovanni, F. vd. (2023). On over-squashing in message passing neural networks: The impact of width, depth, and topology. *ICML 2023*. https://arxiv.org/abs/2302.02941
- Fey, M. vd. (2025). KumoRFM: A relational foundation model. https://kumo.ai/company/news/kumo-relational-foundation-model/ ; KumoRFM-2: https://arxiv.org/abs/2604.12596
- Karhadkar, K., Banerjee, P. K., & Montúfar, G. (2023). FoSR: First-order spectral rewiring for addressing oversquashing in GNNs. *ICLR 2023*. https://arxiv.org/abs/2210.11790
- Klicpera, J., Weißenberger, S., & Günnemann, S. (2019). Diffusion improves graph learning. *NeurIPS 2019*. https://arxiv.org/abs/1911.05485
- Liu, Y. vd. (2022). Towards unsupervised deep graph structure learning (SUBLIME). *WWW 2022*. https://arxiv.org/abs/2201.06367
- Nguyen, K. vd. (2023). Revisiting over-smoothing and over-squashing using Ollivier-Ricci curvature (BORF). *ICML 2023*.
- Pindiprolu, M. C., Le, M., & Ruiz, L. (2026). Graph Cascades: Contagion-based mesoscopic rewiring for structure-aware graph machine learning. *NeurIPS 2026*. https://arxiv.org/abs/2606.05046
- Porcedda vd. (2026). RAwR: Role-aware rewiring via approximate equitable partition. arXiv:2605.09457. https://arxiv.org/abs/2605.09457
- Qian, C. vd. (2024). Probabilistic graph rewiring via virtual nodes (IPR-MPNN). *NeurIPS 2024*. https://arxiv.org/abs/2405.17311
- Saber & Salehi-Abari (2025). Over-squashing in GNNs and causal inference of rewiring strategies. arXiv:2508.09265. https://arxiv.org/abs/2508.09265
- Southern, J. vd. (2024). Understanding virtual nodes: Oversquashing and node heterogeneity. arXiv:2405.13526. https://arxiv.org/abs/2405.13526
- Topping, J. vd. (2022). Understanding over-squashing and bottlenecks on graphs via curvature (SDRF). *ICLR 2022*.
- Tortorella, D., & Micheli, A. (2025). An empirical evaluation of rewiring approaches in graph neural networks. *Pattern Recognition Letters*. https://arxiv.org/abs/2305.19717
- Zhao, W., Wu, Q., Yang, C., & Yan, J. (2023). GraphGLOW: Universal and generalizable structure learning for graph neural networks. *KDD 2023*. https://arxiv.org/abs/2306.11264
- Join keşfi: Hippasus (arXiv:2602.02025), FeatNavigator (arXiv:2406.09534), Retrieve-Merge-Predict (arXiv:2402.06282).
- GRAPHITE / Graph homophily booster (ICLR 2026). https://arxiv.org/abs/2509.12530

---

## 9. Karar (2026-11-26) ve sonrası

**Karar (kullanıcı):**
- Cheng & Luo **baseline** olarak kullanılacak.
- Katkı yönü **D**: görevden bağımsız, self-supervised eğitilen edge scorer.
- Şart: data leakage olmayacak.

### 9.1 Cheng & Luo kodu incelemesi (`github.com/cy623/Structural_Optimizer_RDL`, commit 030b07c)

- **Kapsam:** yalnızca binary classification.
  - `tasks.json`'da 13 görev var. `Model.__init__`: "implements the validated binary-classification model".
  - Regression ve recommendation görevleri (makaledeki 26 görevin kalanı) kodda yok. Bu görevlerde baseline'ı
    bizim genişletmemiz gerekir; bu da "onların yöntemi" değil, "bizim uyarlamamız" olarak raporlanır.
- **Template kenarları sampled subgraph içinde kuruluyor.** `build_templates`, her seed'in disjoint causal
  subgraph'ında çalışıyor, global grafta değil.
  - kNN: aynı subgraph'taki aynı tipten düğümler arasında.
  - two_hop: subgraph'taki iki relation'ın birleşimi.
  - Sonuç: global solver yok, LCC sorunu yok, zaman sızıntısı sampler'da çözülmüş.
- **Gate'ler kaba taneli.** Template başına tek bir Hard-Concrete gate var; kenar başına seçim yok. Bir template
  açıksa o template'in bütün kenarları girer (`knn_k=10`, `sim_threshold=0.5`, `recent_k=5` sabit). D'nin kenar
  başına skoru bu noktada fark yaratabilir.
- **Leakage hijyeni iyi, örnek alınacak:**
  - `NeighborLoader(input_time = t − 1)`.
  - `CausalTransform`: seed zamanından sonraki düğümleri ve kenarları siler, ihlalde hata fırlatır.
  - Kolon istatistikleri ilk train seed zamanından **önceki** satırlardan hesaplanıyor.
  - Test label'ı hiç yüklenmiyor.
- **Hiperparametreler bizim protokolden farklı:** lr 1e-3, 50 epoch, `num_neighbors` 64, channels 128,
  val AUROC ile seçim. Bizim eşit bütçe protokolümüzde koşturulmalı.
- **Veri:** `stanford-star/relbench-v1` (HF, sabit revision). Bizim RelBench kurulumumuzla aynı snapshot olup
  olmadığı doğrulanacak.

### 9.2 D için leakage kuralları (tasarım şartı; ön-kayda girecek)

1. **Zaman:** Seed zamanı t olan bir anchor için scorer'ın gördüğü her şey (aday kenarlar, feature'lar,
   PPR/common neighbors gibi yapısal skorlar) yalnızca zamanı **< t** olan satırlardan gelir. Aday kenarlar
   Cheng & Luo gibi causal sampled subgraph içinde kurulur. Bu yüzden global graf (`get_db()`, val/test dahil)
   kullanılmaz.
   - Not: ER tanısı global grafı kullandı (protokol §5'te kabul edildi). Bu, yöntem için geçerli değil.
2. **Proxy target:**
   - Bir train seed zamanı t için `[t, t+Δ)` penceresindeki aktiviteden hesaplanır.
   - Scorer eğitiminde `t + Δ ≤ val_timestamp` olmak zorunda. RelBench'in train label'larını kurma biçimiyle
     aynı.
   - val/test dönemindeki hiçbir satır proxy'ye girmez.
3. **Görev label'ı scorer eğitiminde hiç okunmaz.** Task tablosu scorer kodunun import ettiği hiçbir yerde
   yüklenmez.
4. **Proxy–görev örtüşmesi:** Proxy, bazı görevlere çok benzeyebilir (ör. "gelecek aktivite" ile
   user-engagement). Bu zamansal bir sızıntı değil, ama "görevden bağımsız" iddiasını zayıflatır. Önlemler:
   - Proxy tanımı görevlere bakılmadan, ön-kayıtta sabitlenir.
   - Proxy ile her görev label'ı arasındaki train-dönemi korelasyonu raporlanır.
   - En az bir alternatif proxy ile ablation yapılır.
5. **Seçim yanlılığı:** Ölçüt, proxy ve hiperparametreler rel-f1 ve rel-stack üzerinde seçilir. Nihai
   değerlendirme bu seçimde **hiç kullanılmayan** setlerde (rel-avito, rel-amazon, rel-hm) yapılır. Test seti
   her görevde bir kez açılır.
6. **Otomatik testler:**
   - Seed zamanı t'den sonraki bir satırı değiştirmek scorer çıktısını değiştirmemeli (perturbation testi).
   - Proxy builder, kullandığı en geç satırın zamanının `val_timestamp`'ten küçük olduğunu assert eder.
   - Legacy'deki `test_no_leakage` örnek alınır.
