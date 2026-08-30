# Auto-RDL / DyGSL — Literatür Araştırması: Doğrulanmış Bilimsel Bulgular

> Bu belge, Relational Deep Learning (RDL) üzerine Dinamik Graf Yapısı Öğrenimi (Graph Structure Learning, GSL) katmanı önerimiz için yapılan tüm literatür taramalarının doğrulanmış (arXiv/venue çapraz kontrollü) sonuçlarını toplar. Her kaynak WebSearch ve/veya WebFetch ile en az bir kez doğrulanmıştır. Doğrulanamayan isimler ayrı bir bölümde açıkça işaretlenmiştir.

---

## 1. Baseline / Mevcut Standart Ekosistem

### 1.1 RelBench
- **Başlık:** *RelBench: A Benchmark for Deep Learning on Relational Databases*
- **Yazarlar:** Joshua Robinson, Rishabh Ranjan, Weihua Hu, Kexin Huang, Jiaqi Han, Alejandro Dobles, Matthias Fey, Jan E. Lenssen, Yiwen Yuan, Zecheng Zhang, Xinwei He, Jure Leskovec
- **Venue / Yıl:** NeurIPS 2024, Datasets & Benchmarks Track
- **arXiv:** 2407.20060
- **Kod:** `github.com/snap-stanford/relbench`
- **Özet:** SQL tablolarındaki PK-FK ilişkilerini kural tabanlı/deterministik biçimde kenara çevirip Heterojen Zamansal Graf (Temporal Heterogeneous Graph) inşa eden, GNN tabanlı öngörü için ilk kapsamlı ampirik çalışma. Manuel öznitelik mühendisliği + tabular ML paradigmasından uçtan uca öğrenilen GNN'lere geçişi gösteriyor.
- **RelBench v2:** arXiv:2602.12606 (Şubat 2026) — 11 veri setine, 22M+ satıra, 29 tabloya genişletilmiş versiyon; KDD'25 makalesiyle (bkz. §1.4) birlikte duyurulmuş.

### 1.2 RelGNN
- **Başlık:** *RelGNN: Composite Message Passing for Relational Deep Learning*
- **Venue / Yıl:** ICML 2025
- **arXiv:** 2502.06784
- **Kod:** `github.com/snap-stanford/RelGNN`
- **Özet:** "Atomic routes" kavramını tanıtıyor — kaynak ve hedef düğüm arasında tek-adımlı (single-hop) etkileşim sağlayan basit yollar. PK-FK ilişkilerinden doğan iki yapısal deseni hedefliyor:
  - **Bridge node:** tam olarak iki FK'yı birbirine bağlayan düğüm (tripartite yapı)
  - **Hub node:** üç veya daha fazla FK'yı birbirine bağlayan düğüm (yıldız-şekilli alt graf)
  - Bu düğümler üzerinden composite message passing + attention ile doğrudan, tek-adımlı iletişim sağlanıyor; standart çok-hop message passing'in bu düğümlerde yarattığı bilgi seyrelmesi (oversmoothing) azaltılıyor.
- **Performans:** RelBench'in 30 görevinin çoğunda state-of-the-art, bazı görevlerde %25'e varan iyileşme.
- **⚠️ Kritik sınır (bu proje için önemli):** Atomic routes yaklaşımı **yalnızca 2-hop'a özel bir kısayoldur** — bridge/hub node etrafındaki belirli iki-adımlı deseni tek adıma indirger. **Genel 3+ hop zincirlerine (A→B→C→D) genellenmez.**

### 1.3 Relational Graph Transformer (RelGT)
- **Başlık:** *Relational Graph Transformer*
- **Yazarlar:** Vijay Prakash Dwivedi, Sri Jaladi, Yangyi Shen ve ekip (Stanford)
- **Yıl:** Mayıs 2025
- **arXiv:** 2505.10960
- **Kod:** `github.com/snap-stanford/relgt`
- **Özet:** İlişkisel tablolara özel ilk graph transformer mimarisi. Her düğümü 5 bileşene ayıran ("multi-element tokenization") bir yaklaşım kullanıyor: **features, type, hop distance, time, local structure**.
- **Performans:** RelBench'in 21 görevinde GNN baseline'larını %18'e kadar geçiyor.
- **⚠️ Kritik sınır (bu proje için önemli):**
  - "Hop distance" bilgisi modele bir **positional encoding** olarak besleniyor — **gürültü azaltma / budama sinyali olarak KULLANILMIYOR.**
  - Örnekleme, düğüm başına sabit boyutlu, **yalnızca 2-hop'luk local subgraph** ile sınırlı (temporal-aware sampling, K komşu, 2-hop içinde).
  - Yani hem derinlik sınırlı hem de "hop uzaklaştıkça güven azalt" mantığı mimaride yok.

### 1.4 "Relational Deep Learning: Challenges, Foundations and Next-Generation Architectures"
- **Yazarlar:** Vijay Prakash Dwivedi, Charilaos Kanatsoulis, Shenyang Huang, Jure Leskovec (Stanford SNAP)
- **Venue / Yıl:** KDD 2025 (3–7 Ağustos 2025, Toronto)
- **arXiv:** 2506.16654
- **Özet:** Alanın "açık problemler" bildirisi niteliğinde. RelBench v2'yi (11 veri seti, 22M+ satır, 29 tablo) tanıtıyor. Neighborhood sampling ve multi-hop tokenization'ı "dev grafları yönetmenin pratik yolları" olarak listeliyor — ama bunları **receptive field'ı kısıtlayan/yaklaşıklayan** stratejiler olarak nitelendiriyor, çözülmüş bir problem olarak değil.
- **Kullanım notu:** "Alan bunu zaten açık problem olarak görüyor" argümanı için güçlü, otoriter bir referans.

---

## 2. Önerilen Fikirle DOĞRUDAN ÇAKIŞAN Çalışma (⚠️ En Kritik Bulgu)

### 2.1 "What Makes a Desired Graph for Relational Deep Learning?"
- **Yazarlar:** Yao Cheng, Siqiang Luo
- **Gönderim Tarihi:** 7 Haziran 2026
- **arXiv:** 2606.08491
- **Kod:** `github.com/cy623/Structural_Optimizer_RDL`
- **Doğrulama durumu:** arXiv abstract sayfası ve PDF içeriği doğrudan fetch edilerek doğrulandı (iki ayrı WebFetch çağrısı).

**Ana bulgu / çerçeveleme:** Şema-türevli grafların iki sistematik hatası olduğunu iddia ediyorlar:
1. **Information overload** — sizin "super-node/hub kirliliği" probleminizle örtüşüyor
2. **Semantic fragmentation** — sizin "heterofili uyumsuzluğu" probleminizle örtüşüyor

**Yöntem:** Uçtan uca bir **"structural optimizer"**: iki operasyonu dengeliyor —
- **Filtering** (bilgi yükünü azaltmak için budama)
- **Injection** (anlamsal parçalanmayı onarmak için eksik/faydalı kenar ekleme)

**Sonuç:** RelBench'in 26 görevinde tutarlı doğruluk artışı, çoğu zaman düşük çıkarım maliyetiyle.

**Multi-hop durumu (PDF'den doğrudan alıntı, bu oturumda ayrıca doğrulandı):**
> "deeper multi-hop paths can introduce noise and semantic fragmentation"
> "semantic fragmentation occurs when distant entities lack direct semantic relevance"

Ancak bu, makalenin **merkezi bir analitik çerçevesi değil, yan bir uyarı notu**. Ana yöntemleri (filtering+injection) esasen **tek-hop PK-FK kenar kalitesine** odaklı; hop-derinliğine göre parametrik bir decay/gate mekanizmaları **yok**.

**Sonuç / etki:** Bu makale önerilen fikrin 3 probleminden 2'sini (super-node + heterofili) neredeyse birebir çerçeveyle ele alıyor ve RelBench üzerinde deneysel olarak doğrulamış durumda. **Multi-hop / çok-hop birikimli gürültü**, bu makalede dahi çözülmemiş — bu, projenin en güçlü kalan özgünlük alanı.

---

## 3. Heterofili-Farkında Graf Yapısı Öğrenimi (Genel Graf Bağlamı)

### 3.1 HGUL
- **Başlık:** *Robust Learning on Heterogeneous Graphs with Heterophily: A Graph Structure Learning Approach*
- **Yazarlar:** Yihan Zhang, Ercan E. Kuruoglu
- **Gönderim Tarihi:** 30 Nisan 2026
- **arXiv:** 2604.27387
- **Doğrulama durumu:** WebFetch ile doğrudan doğrulandı.
- **Yöntem — 3 modül:**
  1. kNN-tabanlı graf inşası (güvenilir yerel komşulukları kurtarma)
  2. Graph structure learning modülü (adaptif olarak gürültülü kenarları filtreleme)
  3. Heterojen affinity learning modülü (polinom graf çekirdeğinden türetilen genişletilmiş affinity matrisiyle sınıf-düzeyi ilişkileri yakalama)
- **⚠️ Kritik sınır:** **Genel heterojen graf ortamında** çalışıyor, **RDL/SQL şemasına hiç uyarlanmamış.** Bu, sizin GSL yönteminizin RDL'ye özgü uygulamasını hâlâ özgün kılabilecek bir alan.

### 3.2 TabGraphs
- **Başlık:** *TabGraphs: A Benchmark and Strong Baselines for Learning on Graphs with Tabular Node Features*
- **Kuruluş:** Yandex Research
- **Venue / Yıl:** NeurIPS 2024
- **arXiv:** 2409.14500
- **Kod:** `github.com/yandex-research/tabgraphs`
- **Doğrulama durumu:** WebSearch ile çok kaynaklı doğrulandı (OpenReview, NeurIPS, GitHub eşleşiyor).
- **Önemli düzeltme:** Kullanıcının "GNN mimarisi" olarak varsaydığı çalışma **aslında bir mimari değil, bir BENCHMARK**. Heterojen tabular node feature'lı graflar üzerine bir değerlendirme seti oluşturuyor.
- **Bulgu:** Basit modeller + graf-augmented feature'lar bazı senaryolarda state-of-the-art GNN'leri geçebiliyor — "GNN her zaman gerekli mi" sorusunu gündeme getiriyor, sunumda tartışma malzemesi olarak kullanılabilir.

---

## 4. Differentiable Edge Pruning / Graph Sparsification — Metodolojik Ata Çalışmalar

### 4.1 NeuralSparse
- **Yöntem:** Supervised graph sparsification — görev-irrelevant kenarları öğrenerek kaldırıyor, offline bir neural network ile önem skoru düşük kenarları buduyor.
- **Sınır:** Çıkarılan alt grafları k-neighbor graf ile kısıtlıyor — bu varsayım öğrenme gücünü sınırlıyor, genelleme performansında suboptimal sonuçlara yol açabiliyor.

### 4.2 PTDNet
- **Başlık:** *Learning to Drop: Robust Graph Neural Network via Topological Denoising*
- **Venue / Yıl:** WSDM 2021
- **Yöntem:** Parametrized Topological Denoising Network — olasılıksal edge dropout mask ile gürültülü kenarları öğrenip düşürüyor. Nuclear norm regularization ile düşük-rank kısıtı uygulayarak tüm graf topolojisini hesaba katıyor.
- **Sonuç:** NeuralSparse'ı geride bırakıyor (k-neighbor kısıtı olmadığı için).
- **Kullanım notu:** Önerilen Gumbel-Softmax edge-masking metodolojinizin doğrudan metodolojik atası olarak referans gösterilebilir.

---

## 5. Multi-Hop Gürültü / Derinlik-Farkında Ağırlıklandırma (Genel Graf Bağlamı) — Bu Turun Ana Sorusu

> **Araştırma sorusu:** "3+ hop birikimli gürültüyü birlikte yakalayan bir çalışma var mı? Literatür bu konuda nereye gelmiş?"

### 5.1 HopGAT
- **Başlık:** *HopGAT: A multi-hop graph attention network with heterophily and degree awareness*
- **Venue / Yıl:** Pattern Recognition, Cilt 172, 2026
- **Yöntem — 3 bileşen:**
  1. Heterofili-tabanlı komşu örnekleme — yüksek-hop komşuları dereceye göre sıralı filtreleme
  2. Head/tail attention vektörleriyle multi-hop recursive öğrenme
  3. Ortalama düğüm derecesi + **hop decay modeling** kombinasyonuyla farklı hop'larda önem katsayıları öğrenme, adaptif toplama
- **Sonuç:** 9 benchmark veri setinde (farklı heterofili/derece seviyelerinde) anlamlı iyileşme.
- **⚠️ Kritik sınır:** **Genel homojen/heterojen graf ortamında**, RDL'ye/SQL şemasına **hiç uygulanmamış**. Bu proje hedefindeki üç unsuru (multi-hop + heterofili + hop-decay) birlikte içeren en yakın çalışma — ama yanlış alanda.

### 5.2 MQE (Multi-hop feature Quality Estimation)
- **Başlık:** *Noise-Resilient Unsupervised Graph Representation Learning via Multi-Hop Feature Quality Estimation*
- **Venue / Yıl:** CIKM 2024 (33rd ACM International Conference on Information and Knowledge Management, 21–25 Ekim 2024, Boise, ID)
- **arXiv:** 2407.19944
- **Yazarlar:** Shiyuan Li ve ekip
- **Doğrulama durumu:** WebFetch ile PDF içeriği doğrudan doğrulandı.
- **Temel içgörü:** Feature propagation "çift kenarlı bir kılıç" — hem gürültüyü temizleyebiliyor hem de yayabiliyor; bu da aynı düğümde bile **farklı hop'larda değişen özellik kalitesine** yol açıyor.
- **Matematiksel formülasyon (doğrulanmış):**
  ```
  p(x̂ᵢ⁽ˡ⁾ | zᵢ) = N(μ̃ᵢ⁽ˡ⁾, (σ̃ᵢ⁽ˡ⁾)²)
  ```
  Kayıp fonksiyonu:
  ```
  L = Σₗ₌₁^L Σᵢ₌₁ⁿ [ (xᵢ⁽ˡ⁾ − μ̃ᵢ⁽ˡ⁾)² / (2(σ̃ᵢ⁽ˡ⁾)²) + ln(σ̃ᵢ⁽ˡ⁾) ]
  ```
  Her propagation adımında (hop'ta) Gauss dağılımı varsayımıyla ortalama (μ) ve standart sapma (σ) tahmini yapılıyor — bu, "hop derinliğine göre güven/gürültü tahmini" fikrinin somut, doğrulanmış bir matematiksel örneği.
- **Test derinliği:** Maksimum L hop derinliğine kadar test edilmiş; Cora veri setinde 16-step propagation gösterilmiş, ancak optimal L değeri net belirtilmemiş.
- **⚠️ Kritik sınırlar:**
  - **Yalnızca homojen graflarda** test edilmiş: Cora, CiteSeer, PubMed (atıf grafları), Amazon Computers/Photo (co-purchase grafları). **Heterojen graf, RDF veya SQL şeması test edilmemiş.**
  - Differentiable/gradient-based pruning **DEĞİL** — k-NN tabanlı, **sabit, parametre-içermeyen bir graph augmentation** yöntemi kullanıyor (stokastik masking değil).

### 5.3 Diğer ilgili ama uzak çalışmalar (yüzeysel doğrulama, RDL'ye uyarlanmamış)
- **HHR-GNN (Hop-Hop Relation-aware GNN):** Farklı hop komşuluk bilgisini farklı latent uzaya haritalıyor, hop-farkında toplama (farklı attention katsayılarıyla) yapıyor.
- **HAPG (path-aware multi-hop graph, hop-level attention):** Orijinal grafı çoklu-yol/çoklu-hop grafa dönüştürerek tek katmanda multi-hop komşular arası mesaj geçişi sağlıyor — GNN'lerin aynı derinlikte sahip olduğundan daha geniş receptive field.
- **K-Hop Gaussian (KHG) Diffusion:** Uzak düğümler için Gauss-ağırlıklı multi-hop diffusion; yerel/global yayılımı dengeliyor, gürültülü/yapısal karmaşık graflarda öne çıkıyor.
- **Sorted-GNN:** k-hop komşularla düğüm-özel uyumluluk skorları hesaplayıp bunları sıralayan, gate ile seçici füzyon yapan öğrenilebilir bir çerçeve.
- **Not:** Bu dört çalışma da arama sonuçlarında isim/açıklama düzeyinde doğrulandı ancak PDF-seviyesinde derinlemesine incelenmedi; hiçbiri RDL/ilişkisel veritabanı bağlamına atıfta bulunmuyor (arama sonuçlarında böyle bir bağlantı çıkmadı).

### 5.4 Sentez — Bu Turun Cevabı
Literatür haritası net bir ikili ayrım gösteriyor:

| | RDL / İlişkisel Veritabanı Bağlamı | Genel Graf Bağlamı |
|---|---|---|
| **Multi-hop'u ciddiye alan var mı?** | ❌ Hayır — RelGNN 2-hop'ta duruyor (atomic routes), RelGT hop'u sadece positional encoding olarak kullanıyor + 2-hop'ta örnekliyor, Cheng&Luo (2026) yan not geçiyor | ✅ Evet — HopGAT (heterofili+decay), MQE (Gauss-tabanlı hop kalite tahmini), HHR-GNN, HAPG, KHG Diffusion |
| **Heterofili + multi-hop + differentiable gate birlikte var mı?** | ❌ Hiçbir RDL çalışmasında yok | ⚠️ Kısmen — HopGAT üçünü birleştiriyor ama differentiable gradient-based gate değil, decay modeling kullanıyor |

**Sonuç:** SQL şemasından türeyen çok-hop JOIN zincirlerinde **hop-derinliğine göre differentiable güven azaltma** kesişimi literatürde **boş**. Ancak bu "biz ilk keşfeden olduk" şeklinde değil, **"iki ayrı olgun literatürü (RDL + genel-graf multi-hop GSL) birleştiriyoruz"** çerçevesiyle sunulmalı — akademik olarak daha savunulabilir ve daha dürüst bir konumlandırma.

---

## 6. Doğrulanamayan / Muhtemelen Var Olmayan Kaynak

### "HOT-GNN"
- **Durum:** Birden fazla arama turunda (farklı sorgu varyasyonlarıyla) bu isimde bir makale **bulunamadı**.
- **Öneri:** Bu ismi mevcut haliyle sunumda veya yazılacak makalede **kullanmayın**. Kullanıcının aklında başka bir isim (HOGA — Hop-Wise Graph Attention, HoGA — Higher-Order Graph Attention, HGT — Heterogeneous Graph Transformer) karışmış olabilir; profesöre sorulmadan önce kaynağı hatırlanabiliyorsa yeniden hedefli arama yapılabilir.
- **Not:** Bu tur sırasında "HOGA (Hop-Wise Graph Attention)" adlı gerçek bir çalışmaya rastlandı — kullanıcının kastettiği bu olabilir, ancak teyit edilmedi.

---

## 7. Özgünlük Konumlandırma Özeti

| Problem | Literatürdeki Durum | Kalan Özgünlük |
|---|---|---|
| **Super-node / hub kirliliği (oversmoothing)** | RelGNN (2025, kısmi) + Cheng & Luo (2026, "information overload" adıyla, RelBench'te deneysel doğrulanmış) tarafından ele alınmış | Düşük — iki güçlü rakip çalışma var |
| **Heterofili uyumsuzluğu** | Cheng & Luo (2026, "semantic fragmentation" adıyla) + HGUL (2026, genel graf) tarafından ele alınmış | Düşük-orta — RDL'ye özel heterofili-attention hâlâ boşluk olabilir |
| **Multi-hop anlamsal sızıntı (3+ hop birikimli gürültü)** | RDL tarafında sistemli çözülmemiş; genel graf tarafında (HopGAT, MQE) çözülmüş ama RDL'ye taşınmamış | **En yüksek** — literatürün iki parçası arasındaki köprü henüz kurulmamış |

**Genel değerlendirme:** Proje artık "ilk" değil, ama **"iki olgun literatürü (RDL graf inşası + genel-graf multi-hop GSL) birleştiren, RDL'ye özgü hop-derinliği farkında differentiable edge masking"** çerçevesiyle hâlâ savunulabilir, dürüst ve yayınlanabilir bir özgünlük iddiası taşıyor.

---

## 9. Multi-Hop Direct Rewiring / Ego-Graph Shortcut Flattening — Ek Tur (2026-08-26)

> **Araştırma sorusu:** Hedef düğümden k-hop derinliğe (2,3,4) kadar semantik olarak filtrelenmiş adayları doğrudan 1-hop sanal kenarla (shortcut/virtual edge) bağlayıp tüm multi-hop bilgiyi hedef-merkezli bir yıldız-graf (star/ego-graph)'a indirgeyen bir mimari literatürde var mı?

### 9.1 Graph Rewiring & Virtual Shortcuts (Genel Graf Literatürü)

**Teorik temel:** *On the Bottleneck of Graph Neural Networks and its Practical Implications* (Alon & Yahav, ICLR 2021) — over-squashing kavramının kaynağı: k-katmanlı message passing'de receptive field O(b^k) büyür ve sabit boyutlu vektöre sıkıştırılır. Bu, rewiring yaklaşımlarının ortak teorik motivasyonu.

| Çalışma | Venue/arXiv | Mekanizma | Bizim konseptten farkı |
|---|---|---|---|
| **DIGL / GDC** | NeurIPS 2019, 1911.05485 | PPR/ısı-çekirdeği difüzyonuyla yoğun ağırlıklı matris, sonra top-k/eşik seyrekleştirme | Global, spektral difüzyon — göreve-özgü semantik filtreleme yok |
| **SDRF** | ICLR 2022 (Outstanding Paper HM) | Negatif eğrilikli kenar çevresine destek kenar ekleme (Balanced Forman curvature) | Lokal geometrik sinyal, hedef-düğüm-merkezli değil |
| **FoSR** | ICLR 2023, 2210.11790 | Spektral açıklığı 1. dereceden maksimize eden kenar ekleme | Global iyileştirme; kesin Big-O bu turda teyit edilemedi |
| **Exphormer** | ICML 2023, 2303.06147 | Virtual global nodes + expander graph (d-regular, seyrek) | Sabit/yarı-rastgele yapı, düğüm/görev bazlı dinamik değil |
| **NodeFormer** | NeurIPS 2022, 2306.08385 | Kernelized Gumbel-Softmax ile tüm-çift (all-pair) O(N) latent yapı öğrenimi | Global latent graf, k-hop tarama adımı yok |
| **DIFFormer** | ICLR 2023, 2301.09474 | Enerji-kısıtlı difüzyon, kapalı-form çift-yakınlık | Global tüm-çift difüzyon, hedef-merkezli değil |
| **Gophormer** | arXiv 2110.13094 | Ego-graph örnekleme + transformer (Node2Seq) | Topolojiyi korur, **flatten etmez**; amacı ölçeklenebilirlik |
| **HAPG** | Neurocomputing 2022 | Orijinal grafı multi-path multi-hop graf(lar)a dönüştürüp tek katmanda mesaj geçişi + hop-level attention | **En yakın genel-graf emsali** — ama RDB'ye uyarlanmamış, filtreleme adımı teyit edilemedi (ScienceDirect erişim engeli) |

**Sonuç:** Hiçbir çalışma "hedef-düğümden k-hop tara → semantik filtrele → doğrudan 1-hop shortcut'a bağla" üçlü mantığını TAM olarak uygulamıyor. HAPG ve Gophormer en yakın kavramsal emsaller ama farklı eksenlerde çalışıyorlar.

### 9.2 RDB/RelBench Uygulamaları — Cheng & Luo'nun "İki-Hop Shortcut"u Yeniden İncelendi

Cheng & Luo (arXiv:2606.08491) makalesi WebFetch ile iki bağımsız sorguyla tekrar dikkatle okundu. Sonuç: **makale gerçekten bir "two-hop shortcut" mekanizması içeriyor** — önceki turda bu netleştirilmemişti.

**Doğrudan alıntı (Denklem, §3.2/§4.2):**
> "To mitigate signal attenuation across long relational chains A→r1B→r2C, we introduce direct shortcut edges: ℰ2hop={(ua,uc)∣∃ub s.t. (ua,ub)∈ℰr1∧(ub,uc)∈ℰr2}."

**Kritik netleştirmeler:**
1. **Sabit 2-hop** — "3-hop" veya "k-hop" genellemesi makalede yok.
2. **Filtresiz / kör enjeksiyon** — şema-ilişki-tipi kalıbına (r1∘r2) uyan TÜM iki-hop yollar eklenir; önceden semantik/görev-alaka skorlaması yok.
3. Filtreleme yalnızca **sonradan** öğrenilebilir kapı ile yapılıyor: eğitimde soft gate `g_k · AGG(...)` (Denklem 17), çıkarımda hard threshold `E' = E ∪ {E_k | g_k > τ_k}` (Denklem 18).
4. Şema-seviyesinde statik template enjeksiyonu — çalışma-zamanında (runtime) düğüm-özgü dinamik tarama değil.

**Teknik/kuramsal fark tablosu:**

| Boyut | Cheng & Luo (2606.08491) | Önerilen "Dinamik 3+ Hop Ego-Rewiring" |
|---|---|---|
| Hop derinliği | Sabit 2-hop | Değişken k (2, 3, 4-hop) |
| Aday seçimi | Şema-tipi kalıbına uyan TÜM yollar (kör) | Semantik/göreve-özgü filtrelenmiş alt-küme |
| Filtreleme zamanı | Sonradan (post-hoc gate) | Öncesinde (pre-hoc, kenar eklenmeden seçim) |
| Yapı | Şema-seviyesi statik template | Düğüm/örnek-seviyesi dinamik ego-graph |
| Tahmin | Çok-katmanlı GNN üzerinde (shortcut ek kenar olarak) | Tek-katmanlı attention/GNN, tam yıldız-graf flatten |

Bu bulgu, Cheng & Luo'yu projenin **en doğrudan rakibi (closest prior work)** konumuna taşıyor — ama sadece bir alt-kümesini (2-hop, filtresiz) kapsadığı için farklılaştırma alanı hâlâ net.

**İlgili ek bulgu — LASER (Barbero et al., ICLR 2024, arXiv:2310.01668):** "Relational rewiring" terimini kullanıyor ama burada "relational" SQL/RDB anlamında değil, RGCN-tarzı farklı **ilişki tipleri**nin mesafe-katmanlarına atanması anlamında. Kademeli (E_0 ⊂ E_1 ⊂ ... ⊂ E_L) genişleme yapıyor, tek-adımlı 1-hop indirgeme değil. RDB'ye uyarlanmamış ama "hop-mesafesine göre farklı ilişki tipi ata" fikri metodolojik olarak transfer edilebilir.

### 9.3 O(d^k) Zaman/Bellek Darboğazı — Çözüm Aileleri

| Yöntem | Kaynak | Karmaşıklık | Mekanizma |
|---|---|---|---|
| **APPNP** | ICLR 2019, 1810.05997 | Kapalı-form, ek parametresiz | PPR-tabanlı propagation/prediction ayrımı (decoupling) |
| **PPRGo** | KDD 2020, 2007.01570 | Çıkarımda O(k) | Önceden hesaplanmış seyrek top-k PPR vektörleri, dağıtık ölçeklenme |
| **k-MIP Attention** | 2604.03815 (2026) | Lineer bellek | Top-k maksimum iç-çarpım seçimi, 500K+ düğümde tek GPU'da eğitilebilir, tam-attention'a expressivity yakınsaması |
| **Landmark-based GNN** | 2504.08216 (2025) | Sorguda O(l) | Landmark kümesinden üçgen eşitsizliğiyle mesafe yaklaşıklama |

**Sentez:** PPRGo, "k-hop tara → PPR ile skorla → top-m'i shortcut olarak tut" şeklinde önerilen yönteme doğrudan uygulanabilir bir emsal sunuyor; k-MIP ise attention aşamasında benzer bir seyrekleştirme sağlıyor.

### 9.4 Yayın Fırsatı — Teorik Çatı Değerlendirmesi

Üç teorik çatı arasında konumlandırma:
- **Graph Rewiring** (SDRF, FoSR, DIGL, LASER, Exphormer): görev-bağımsız, geometrik/spektral kriterli — semantik/göreve-özgü filtreleme yok.
- **Graph Structure Learning (GSL)** (NodeFormer, DIFFormer): global tüm-çift latent yapı öğrenimi — hedef-düğüm-merkezli k-hop tarama yok.
- **Graph Transformer** (Gophormer, Exphormer, k-MIP): ego-graph örnekleme/seyrek attention — topoloji dönüşümü (rewiring) değil.

**Önerilen konumlandırma:** "Graph Rewiring" ile "RDB-özel Graph Structure Learning" kesişimi — Cheng & Luo'nun (schema-level, sabit 2-hop, filtresiz) mekanizmasını **instance-level, değişken-derinlik, öncesinde-filtrelenmiş** dinamik ego-rewiring'e genelleştiren bir çalışma olarak sunulmalı.

**Doğrulanamayan/gri bölge (rapora dahil edilmedi):**
- **"DIGraph"** (kullanıcının sorduğu spesifik model adı) — bulunamadı, **FAIL**.
- **"CoGSL"** — model varlığı doğrulandı (mutual-information tabanlı GSL, iki-görünüm füzyonu) ama k-hop shortcut ile ilişkisi ve venue/yıl bilgisi teyit edilemedi — **kısmi FAIL**.
- HAPG'nin filtreleme adımı olup olmadığı ScienceDirect erişim engeli nedeniyle doğrulanamadı.
- FoSR'ın kesin Big-O ifadesi teyit edilemedi.

### 9.5 Genişletilmiş Özgünlük Tablosu

| Çalışma | Venue/Yıl | k-hop derinlik | Fiziksel shortcut/rewiring? | Semantik/göreve-özgü filtreleme | RDB/RelBench'e uyarlı mı | Hedef-düğüm-merkezli mi |
|---|---|---|---|---|---|---|
| RelGNN | ICML 2025 | Sabit 2-hop | Evet (atomic route) | Hayır (yapısal desen) | Evet | Kısmen |
| RelGT | arXiv 2505.10960 | Sabit 2-hop pencere | Hayır (PE) | Hayır | Evet | Hayır |
| **Cheng & Luo** | arXiv 2606.08491 | **Sabit 2-hop** | **Evet (Denklem 7)** | **Hayır (kör + sonradan gate)** | Evet | Kısmen (şema-tipi) |
| LASER | ICLR 2024 | Kademeli çoklu-mesafe | Evet (relation-type katmanlı) | Hayır (bağlanabilirlik μ) | Hayır | Hayır |
| HAPG | Neurocomputing 2022 | Çoklu-hop | Evet (multi-path graf) | Belirsiz | Hayır | Hayır |
| SDRF/FoSR | ICLR 2022/2023 | Yerel tek-adım | Evet (eğrilik/spektral) | Hayır | Hayır | Hayır |
| DIGL/GDC | NeurIPS 2019 | Global difüzyon | Evet | Hayır | Hayır | Hayır |
| NodeFormer/DIFFormer | NeurIPS22/ICLR23 | Tüm-çift | Evet (latent) | Hayır (görev-agnostik) | Hayır | Hayır |
| Gophormer | arXiv 2021 | Ego-graph örnekleme | Hayır (topoloji korunur) | Hayır | Hayır | Evet |
| **Önerilen Yöntem** | — | **Değişken 2/3/4-hop** | **Evet (dinamik shortcut)** | **Evet (öncesinde filtre)** | **Evet** | **Evet** |

---

## 10. Metodolojik Not (Şeffaflık)

- Tüm arXiv ID'leri, yazar isimleri ve venue bilgileri en az bir WebSearch ve mümkün olduğunda ek bir WebFetch ile çapraz doğrulandı.
- WebFetch aracı bazı PDF'leri (KDD'25 makalesi, VLDB workshop makalesi, ScienceDirect makaleleri) erişim/parse sorunları nedeniyle tam okuyamadı — bu durumlarda başlık/yazar/venue bilgisi WebSearch ile doğrulandı ama tam metin içeriği (özellikle açık-problem listeleri) doğrulanamadı. Sunum/makale öncesi bu belgelerin elle gözden geçirilmesi önerilir.
- "Gray zone = FAIL" ilkesi uygulandı: doğrulanamayan "HOT-GNN" ismi rapora dahil edilmedi, sadece doğrulanamadığı açıkça not edildi. §9 turunda aynı ilke "DIGraph" (bulunamadı) ve "CoGSL" (yalnızca isim doğrulandı, mekanizma detayı belirsiz) için de uygulandı.
- §9'da ScienceDirect (Elsevier) kaynaklarına (HAPG tam metodolojisi) 403 erişim engeli nedeniyle yalnızca ikincil kaynaklar (özet sayfaları, GitHub) kullanılabildi — tam PDF erişimiyle yeniden doğrulama önerilir.

---

## 11. 3W Taraması (2026-08-27) — "k-Hop → 1-Hop Flattening Matematiksel Olarak Mümkün mü?"

> **Araştırma sorusu:** Hedef-merkezli bir ego-graph rewiring algoritmasıyla her k-hop (k≥2) ilişkisel yolu tek bir ağırlıklı 1-hop shortcut kenarına indirgemek matematiksel olarak mümkün mü? Teorik gerekçe (over-squashing, spectral gap, expressivity) nedir, kazanılacak nicel değer nedir, en yakın rakip çalışmalara göre katkı deltası nedir?

### 11.1 WHY / HOW / WHAT Karşılaştırma Tablosu

| # | Çalışma | **WHY** (motivasyon) | **HOW** (mekanizma) | **WHAT** (sonuç/kanıt) |
|---|---|---|---|---|
| A | **Alon & Yahav** — *Bottleneck of GNNs*, ICLR 2021 | k-katmanlı MP'de receptive field O(b^k) büyür, sabit vektöre sıkışır | Over-squashing kavramını tanımlar; son katmanda fully-adjacent layer önerir | Kavramsal temel; tüm rewiring literatürünün ortak WHY'ı |
| B | **Topping et al.** — *SDRF*, ICLR 2022 | Negatif eğrilikli kenarlar darboğaz yaratır | Balanced Forman curvature ile lokal destek kenarı ekleme | Jacobian sınırı eğrilikle ilişkilendirilir; görev-agnostik |
| C | **Black, Wan, Nayyeri & Wang** — *Oversquashing through Effective Resistance*, ICML 2023, arXiv:2302.06835 | Eğrilik yalnızca komşu düğümler için geçerli; tüm yolları toplayan bir ölçüt gerekli | **Total effective resistance** R_tot'u over-squashing üst sınırı olarak önerir; greedy kenar ekleme | **Bu projenin matematiksel omurgası** — aşağıda §11.2'de detaylandırıldı |
| D | **Di Giovanni et al.** — *Width, Depth, Topology*, ICML 2023 (PMLR 202:7865–7885), arXiv:2302.02941 | Over-squashing'i genişlik/derinlik/topoloji eksenlerinde ayrıştırma | Sensitivity analizi | **Kritik bulgu:** derinlik over-squashing'i ÇÖZMEZ — katman artışı vanishing gradient'e dönüşür; **topoloji baskın faktördür**, yüksek commute time'lı düğümler arasında oluşur. → "Daha derin GNN yerine grafı düzleştir" argümanının doğrudan dayanağı |
| E | **Feng, Chen, Li, Sarkar & Zhang** — *How Powerful are K-hop MPNNs*, NeurIPS 2022, arXiv:2205.13328 | k-hop MP'nin ifade gücü belirsiz | 1-WL / 3-WL hiyerarşisinde konumlandırma | **k-hop MP, 1-WL'den kesinlikle güçlüdür ve neredeyse tüm regular grafları ayırt eder; üst sınırı 3-WL'dir.** → Flattening'in expressivity kaybı DEĞİL, kazancı olduğunun kanıtı |
| F | **Attali et al.** — *Graph Rewiring Survey*, arXiv:2605.00951 (Mayıs 2026) | Alanın taksonomik haritası | structural-fix (curvature/resistance/walk/spectral/virtual-node) vs feature-aware (Delaunay, ComFy, JDR) | **Açık problem olarak "Task-Specificity" ilan ediliyor:** *"A single rewiring method is unlikely to be appropriate across diverse applications, graph families, and tasks."* **İlişkisel/heterojen graflar hiç ele alınmamış.** Karmaşıklık notu: eğrilik kriterleri kenar sayısında kare–küp, effective resistance düğüm sayısında küp ölçekleniyor |
| G | **Cheng & Luo** — *What Makes a Desired Graph for RDL?*, arXiv:2606.08491 | Şema-türevli graflarda information overload + semantic fragmentation | Filtering (Hard-Concrete gate) + Injection (4 şablon) | **En yakın rakip** — aşağıda §11.3'te tam matematiksel ayrıştırma |
| H | **Yao, Wang, Zhang & Liang** — *SEK / Injecting Contextualized Substructure Info*, KDD 2023, arXiv:2406.19244 | k-hop MP hâlâ bazı yapıları ayırt edemiyor | k-hop ego-network'e substructure encoding enjeksiyonu | SEK 1-WL testi; Subgraph 1-WL ve K-hop 1-WL'den güçlü, **3-WL'den az güçlü değil**. → Flattening'e "yapısal kodlama" eklemenin expressivity'yi daha da yükselttiğinin emsali |

### 11.2 Matematiksel Çekirdek — Kazanç Nicel Olarak Hesaplanabilir (Doğrulanmış)

Black et al. (ICML 2023) PDF'inden `pdftotext` ile doğrudan çıkarılan, projenin **niceliksel kazanç iddiasını taşıyabilecek** üç sonuç:

**(1) Lemma 3.2 — Jacobian'ın normalize komşuluk matrisi kuvvetleriyle sınırı:**
```
‖ ∂h_u^(r) / ∂x_v ‖  ≤  (2αβ)^r · Σ_{l=0}^{r} (Â^l)_uv
```
(α = ‖∇φ_l‖ üst sınırı, β = max{‖∇ψ_l‖, 1}, Â = normalize komşuluk matrisi)

> Not: Bu, Topping et al. (2021) Lemma 1'den farklıdır — orada u ve v'nin **tam olarak r uzaklıkta** olması gerekir; burada **herhangi iki düğüm** için geçerlidir.

**(2) Theorem 3.3 — Effective resistance üzerinden over-squashing sınırı:**
```
‖ ∂h_u^(r) / ∂x_v ‖  ≤  (2αβ)^r · (d_max/2) · [ (2/d_min)·(r + 1 + μ^(r+1)/(1−μ)) − R_uv ]
```
(R_uv = u,v arası effective resistance; μ = max{|μ₂|, |μ_n|}, Â'nın ikinci büyük mutlak özdeğeri)

**Yorum:** Düşük effective resistance → yüksek Jacobian üst sınırı → daha iyi bilgi akışı. **R_uv doğrudan bir over-squashing ölçütüdür.**

**Corollary 3.6** aynı sınırı tüm düğüm çiftleri üzerinden toplayarak **R_tot** (total effective resistance) ile ifade eder — yani "grafın toplam over-squashing miktarı".

**(3) Theorem 4.1 — Bir kenar eklemenin kazancı KAPALI FORMDA hesaplanabilir:**
```
R_tot(G) − R_tot(G ∪ {u,v})  =  n · B_uv² / (1 + R_uv)
```
burada **biharmonic distance** `B_uv = sqrt( (1_u − 1_v)^T (L⁺)² (1_u − 1_v) )`.

**Bu, projenin en değerli matematiksel silahıdır.** Sonuçları:
- **Rayleigh Monotonicity:** Herhangi bir kenar eklemek R_tot'u **kesinlikle azaltır** → shortcut eklemek over-squashing'i teorik olarak **her zaman** iyileştirir (bilgi kaybı yönünden).
- Formül **hangi shortcut'ın ne kadar kazandıracağını önceden skorlamayı** mümkün kılar → "semantik filtreleme" adımı için **teorik olarak gerekçelendirilmiş bir aday sıralama kriteri** (B_uv²/(1+R_uv)) sunar. Bu, mevcut planınızdaki "semantik filtreleme"ye matematiksel bir üçüncü ayak ekler.
- Theorem 3.9 (Ghosh et al. 2008): `R_tot = n · tr(L⁺) = n · Σ_{i=2}^{n} 1/σ_i` → **spectral gap'in tamamı devrede**, sadece λ₂ değil.

**Kritik uyarı (dürüstlük için):** Rayleigh monotonicity **yalnızca topolojik bilgi akışını** garanti eder. Kenar eklemek aynı zamanda **over-smoothing'i ve semantik gürültüyü artırabilir** — Attali et al. survey'i bunu açıkça not ediyor (*"spatial rewiring methods often result in denser computational graphs, which raises memory complexity and may inadvertently exacerbate over-smoothing"*). Cheng & Luo da ampirik olarak **ters-U davranışı** (inverted-U) gözlemliyor. Dolayısıyla **"her kenarı ekle" değil, "en yüksek B_uv²/(1+R_uv) skorlu + semantik olarak alakalı olanı ekle"** tezi savunulabilir olandır.

### 11.3 Soru 1'in Cevabı — Flattening Ne Zaman Bilgi-Koruyucu, Ne Zaman Kayıplı?

**Kısa cevap: Evet, mümkün — ama koşullu ve tam-kayıpsızlık genelde imkansız.**

**(a) Kayıpsız olduğu durum (upper bound tarafı):** Feng et al. (NeurIPS 2022) k-hop MP'nin **1-WL'den kesinlikle güçlü** olduğunu kanıtlıyor. Yani k-hop komşuluğu tek katmanda toplamak, standart 1-hop MPNN'e göre **ifade gücü kaybı değil, kazancıdır**. Üst sınır 3-WL. → "Flattening bilgi kaybettirir" itirazına karşı doğrudan savunma bu teoremdir.

**(b) Kayıplı olduğu durum:** Flattening **yol kimliğini (path identity)** siler. A→B→C ve A→B'→C iki farklı yol aynı (A,C) shortcut'ına çökerse, ara düğümün (B) özniteliği ve yolun ilişki-tipi dizisi (r₁∘r₂) kaybolur. Bu, RDB bağlamında **kritik**tir: farklı JOIN yolları farklı semantik taşır.

**Bunun çözümü literatürde var ve projeye doğrudan transfer edilebilir:**
- **Kenar ağırlığı/çokluğu (multiplicity):** kaç farklı k-hop yolun o shortcut'a katkı verdiğini ağırlık olarak kodla (Â^k'nin (u,v) girdisi zaten bu sayıdır).
- **İlişki-tipi etiketi:** LASER (ICLR 2024) tam olarak bunu yapıyor — hop mesafesine göre farklı **relation type** ataması. RDB'de bu, r₁∘r₂ kompozisyonunun kendisi olur.
- **Substructure encoding:** Yao et al. (KDD 2023) k-hop ego-network'e bağlamsal alt-yapı bilgisi enjekte ederek expressivity'yi 3-WL seviyesine taşıyor.

> **Formel koşul (savunulabilir ifade):** Flattening, shortcut kenarı `(u,v)` üzerinde **(i) yol çokluğu, (ii) ilişki-tipi kompozisyonu r₁∘…∘r_k, (iii) ara düğüm özniteliklerinin permütasyon-değişmez bir özeti** birlikte kodlandığında bilgi-koruyucudur; bu üçlüden herhangi biri atıldığında kayıplıdır. Bu, makalenizin **Teorem 1** adayıdır.

### 11.4 Soru 2'nin Cevabı — Nicel Kazanç

| Eksen | Mevcut (k-katmanlı MPNN) | Önerilen (1-hop flatten) | Kazanç |
|---|---|---|---|
| **Receptive field maliyeti** | O(b^k), b = ortalama branching factor | O(m), m = seçilen shortcut sayısı (m ≪ b^k) | **Üstelden lineere** |
| **Katman sayısı** | k katman | **1 katman** | Vanishing gradient tamamen elenir (Di Giovanni et al.: derinlik over-squashing'i çözmez, kötüleştirir) |
| **Over-squashing** | R_uv yüksek (uzun yol) | R_uv düşük (doğrudan kenar) | Kazanç **kapalı formda ölçülebilir:** ΔR_tot = n·B_uv²/(1+R_uv) |
| **İfade gücü** | 1-WL sınırlı | k-hop MP: 1-WL < X ≤ 3-WL | **Kesin artış** (Feng et al. NeurIPS 2022) |
| **Commute time** | Yüksek | Düşük | Di Giovanni et al.: over-squashing yüksek commute time'da oluşur |

**Bu tablo makalenin "Theoretical Analysis" bölümünün iskeletidir.** Her satırın arkasında doğrulanmış bir kaynak var.

**Dürüstlük notu:** O(b^k) → O(m) kazancı **çıkarım (inference)** tarafındadır. **Ön-işleme (preprocessing)** tarafında k-hop yolları taramak hâlâ maliyetlidir. Bu maliyeti yönetmek için §9.3'te doğrulanan emsaller kullanılmalı: **PPRGo** (önceden hesaplanmış seyrek top-k PPR vektörleri) ve **k-MIP attention** (lineer bellek). Ayrıca effective-resistance hesabı naif haliyle O(n³)'tür (survey'in kendi uyarısı) — Johnson-Lindenstrauss tabanlı yaklaşık resistance hesabı veya landmark yöntemi gerekir. **Bu, makalede açıkça ele alınması gereken bir sınırlamadır; saklanırsa reviewer bunu ilk vuracaktır.**

### 11.5 Soru 3'ün Cevabı — Cheng & Luo'ya Göre Katkı Deltası (PDF'den Tam Doğrulama)

Cheng & Luo (arXiv:2606.08491) PDF'i bu turda `pdftotext` ile **tam metin olarak** parse edildi. Önceki turun bulguları **doğrulandı ve keskinleşti**:

**Denklem 7 (verbatim):**
```
E_2hop = {(u_a, u_c) | ∃u_b s.t. (u_a,u_b) ∈ E_r1 ∧ (u_b,u_c) ∈ E_r2}
```
Bağlam cümlesi: *"To mitigate signal attenuation across long relational chains A →r1 B →r2 C, we introduce direct shortcut edges... This explicitly reduces the message-passing depth for high-order dependencies."*

**Doğrulanan kesin sınırlar:**
1. **Kesinlikle 2-hop.** Metinde k-hop veya 3-hop genellemesi **yok** (grep ile tüm PDF tarandı).
2. **Filtresiz/kör enjeksiyon.** Denklem 7 bir **varoluşsal niceleyici (∃)** — şema kalıbına uyan **TÜM** yollar eklenir. Skorlama, sıralama veya top-k seçimi yok.
3. **Şablon-seviyesi (schema-level), örnek-seviyesi değil.** Enjeksiyon `M(s) = {E_k^(s)}` şablon kümesi olarak tanımlı; kapılar (g_k) **şablon başına birer skaler** — düğüm başına değil. Yani "bu template açık/kapalı" kararı verilir, "bu düğüm için bu shortcut faydalı mı" kararı **verilemez**.
4. **Teorik çerçeve tamamen farklı bir eksende.** Tek teoremleri **Theorem 3.2 (Filtering controls structural capacity)** — Bernoulli kapılarının Shannon entropisi üzerine bir sınır: `H(M) ≤ Σ h(π_j) ≤ J·h(μ/J)`. Bu bir **kapasite/sparsity** argümanıdır. **Over-squashing, effective resistance, spectral gap veya expressivity (WL hiyerarşisi) hakkında tek bir teorem yok.** Injection tarafı için yalnızca Proposition H.1 (monotonicity — "kapıyı sıfırlayabildiğin için enjeksiyon en kötü ihtimalle zarar vermez") var, ki bu **kazanç değil, zarar-yokluğu** iddiasıdır.

**Katkı deltası tablosu (netleştirilmiş):**

| Boyut | Cheng & Luo (2606.08491) | Önerilen yöntem | Delta durumu |
|---|---|---|---|
| Hop derinliği | **Sabit 2** (Denk. 7) | Değişken k ∈ {2,3,4} | ✅ Kesin genelleme |
| Aday seçimi | ∃-niceleyici: TÜM eşleşen yollar | Skorlanmış + top-m seçim | ✅ Yeni |
| Skorlama kriteri | **Yok** | Semantik alaka **+ B_uv²/(1+R_uv)** (Black et al. Thm 4.1) | ✅ Teorik olarak gerekçeli, literatürde bu kombinasyon yok |
| Filtreleme zamanı | Post-hoc (eklendikten sonra gate) | Pre-hoc (eklenmeden önce seçim) | ✅ Yeni — hesaplama tasarrufu da sağlar |
| Granülarite | Şablon başına skaler kapı | **Düğüm/örnek başına** dinamik ego-graph | ✅ Yeni |
| Tahmin mimarisi | Çok-katmanlı GNN (shortcut ek kenar) | **Tek katmanlı** attention, tam yıldız-graf | ✅ Yeni |
| Teorik dayanak | Entropi/kapasite sınırı (Thm 3.2) | **Over-squashing (ER) + expressivity (WL)** | ✅ **Ortogonal eksen — çakışma yok** |

**Sonuç:** Cheng & Luo, önerilen yöntemin **k=2, filtresiz, şablon-seviyesi, teorisiz** özel durumudur. Bu, "inkremental" değil, **iyi konumlanmış bir genelleme** olarak sunulabilir — çünkü hem mekanizma (değişken-k + pre-hoc skorlama + instance-level) hem de teorik eksen (ER/WL vs entropi) farklı.

### 11.6 Cross-Paper Sentez

**Ortak WHY (tüm 8 çalışma hemfikir):** Sabit boyutlu düğüm vektörlerine üstel büyüyen receptive field'ı sıkıştırmak bilgi kaybettirir; **topoloji, derinlikten daha belirleyicidir** (Di Giovanni et al. bunu kanıtlıyor).

**Ayrışan HOW (üç kamp):**
- **Geometrik/spektral** (SDRF, FoSR, Black et al., DIGL): görev-agnostik, topoloji-only sinyal.
- **Feature-aware** (ComFy, JDR, HGUL): öznitelik benzerliği kullanır ama şema-farkında değil.
- **Şema-farkında** (RelGNN, RelGT, Cheng & Luo): RDB yapısını kullanır ama **over-squashing teorisine bağlanmaz**.

**En güçlü WHAT:** Black et al.'ın Theorem 4.1'i — çünkü **tek kapalı-form formül** hem "hangi kenarı ekleyeyim" sorusunu cevaplıyor hem de kazancı **ölçülebilir** kılıyor.

**Çözülmemiş boşluk (projenin tam oturduğu yer):**
> Üç kampın kesişimi boş: **şema-farkında (RDB), örnek-seviyesi (instance-level), over-squashing-teorisiyle-gerekçelendirilmiş (ER/WL), değişken-derinlikli** rewiring. Attali et al. survey'i (Mayıs 2026) hem "task-specificity"yi açık problem ilan ediyor hem de **ilişkisel/heterojen grafları hiç kapsamıyor** — bu, boşluğun literatürün kendisi tarafından teyididir.

### 11.7 Önerilen Makale İskeleti (Katkı İddiaları)

1. **Contribution 1 (Teorem):** RDB şema graflarında k-hop flattening'in bilgi-koruyucu olma koşulu — yol çokluğu + ilişki-tipi kompozisyonu + permütasyon-değişmez ara-düğüm özeti üçlüsü (§11.3).
2. **Contribution 2 (Algoritma):** Effective-resistance-güdümlü (B_uv²/(1+R_uv)) **pre-hoc** shortcut skorlaması + semantik filtreleme; instance-level ego-graph flattening.
3. **Contribution 3 (Analiz):** O(b^k) → O(m) çıkarım kazancı + ΔR_tot kapalı-form kazanç ölçümü; PPRGo/k-MIP ile ön-işleme ölçeklendirmesi.
4. **Contribution 4 (Deney):** RelBench üzerinde Cheng & Luo (k=2 filtresiz) ablasyonu — kendi yöntemlerinin **özel durumu** olarak; k ∈ {2,3,4} ve filtreli/filtresiz çapraz ablasyon.

### 11.8 Bu Turda Doğrulanan Kaynaklar (Metodolojik Şeffaflık)

| Kaynak | Doğrulama yöntemi | Durum |
|---|---|---|
| Black et al. 2302.06835 | arXiv abstract (WebFetch) + **PDF tam metin (pdftotext)** — Lemma 3.2, Thm 3.3, Cor 3.6, Thm 3.9, Thm 4.1 verbatim çıkarıldı | ✅ Tam |
| Cheng & Luo 2606.08491 | **PDF tam metin (pdftotext)** — Denk. 3–9, Thm 3.2, Prop H.1 çıkarıldı; k-hop genellemesi grep ile yokluğu teyit edildi | ✅ Tam |
| Feng et al. 2205.13328 | arXiv abstract (WebFetch) + çoklu WebSearch (NeurIPS proceedings, ACM DL eşleşiyor) | ✅ Doğrulandı |
| Yao et al. 2406.19244 | **PDF tam metin (pdftotext)** — KDD'23 künyesi ve SEK 1-WL iddiaları çıkarıldı | ✅ Tam |
| Attali et al. 2605.00951 | arXiv HTML (WebFetch) — taksonomi, açık problemler, Tablo 1 | ✅ Doğrulandı |
| Di Giovanni et al. 2302.02941 | WebSearch çoklu kaynak (PMLR 202:7865–7885, arXiv, TAU/Technion CRIS eşleşiyor) | ⚠️ Künye doğrulandı, PDF tam metni okunmadı |

**Gri bölge / okunmamış:** Di Giovanni et al.'ın kesin teorem ifadeleri (yalnızca özet-seviye bulgular kullanıldı — "derinlik yardımcı olmaz", "topoloji baskındır" iddiaları ikincil kaynaklardan). Makale yazımından önce PDF tam metni okunmalı. Alon & Yahav (ICLR 2021) ve LASER (ICLR 2024) bu turda yeniden doğrulanmadı — §9'daki önceki doğrulamaları geçerli sayıldı.
