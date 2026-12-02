# Aşama B — Dondurulmuş S1 scorer kenarlarıyla GNN (rel-f1) — ön-kayıt

**Durum:** Hiçbir Aşama B ölçümü yapılmadan yazıldı (2026-12-01). Karar kuralları koşudan sonra değişmez.
Değişiklik gerekirse ayrı bir ek olarak, gerekçesiyle ve "sonuç görüldükten sonra / önce" notuyla eklenir.

**Bağlam:**
- S1 Aşama A (`docs/s1_scorer_protocol.md`) `own` ve `joint` için kural 2 verdi: probe ile ölçülen seçim
  rastgeleden güvenilir biçimde iyi değil.
- Kullanıcı yine de GNN ile denenmesine karar verdi. Gerekçe: probe bir GNN değildir (S1 §9). Bu karar
  Aşama A sonucu **görüldükten sonra** alındı.
- Aşama B'nin tasarımı S1 §7'deki tasarım notudur. Sampler yön hatası düzeltildi (`1c55e30`). Aşama B
  yalnızca düzeltilmiş sampler ile koşulur.

## 1. Veri, görevler, bölmeler

- Veri: rel-f1. Görevler driver-top3, driver-dnf, driver-position.
- Train bölmeleri S1 §1 ile birebir aynı:
  - dilim: `t < q₃₀`;
  - boşluk: Δ = görev ufku;
  - kalan: `t ≥ q₃₀ + Δ`.
- Val ve test tabloları RelBench'in kendi tablolarıdır, bütün kollarda aynıdır.
- Probe'un fit/eval ayrımı (E) Aşama B'de kullanılmaz.

## 2. Kollar

Her görev için:

| Kol | GNN train satırları | Eklenen kenar |
|---|---|---|
| (i) `full` | train'in tamamı | yok |
| (ii) `rest` | kalan | yok |
| (iii-own) `rest+own` | kalan | görevin `own` scorer'ının top-m'i |
| (iii-joint) `rest+joint` | kalan | `joint` scorer'ın (bu görevin) top-m'i |
| (iv) `rest+random` | kalan | aynı aday kümesinden m rastgele aday |

- (iv), S1 §8'deki "kazançlar her zaman aynı sayıda rastgele adaya karşı ölçülür" kuralının GNN karşılığıdır.
  Fark kenar eklemenin kendisinden mi, seçimden mi geliyor, bunu ayırır.
- Scorer'lar Aşama A'da eğitilmiş ve dondurulmuş haldedir. Yeniden eğitilmez, head kullanılmaz.

## 3. Kenarların üretimi ve eklenmesi

**Kenarların üretimi.** Kalan train, val ve test'teki her örnek (u, t) için:
- Aday kümesi C(u, t) S1 §3 ile aynıdır:
  - G_<t'de u'dan tam 2 adımda ulaşılan gerçek düğümler;
  - `cand_cap` alt-örneklemesi ve seed'i S1 ile aynı.
- φ(u, v, t), S1 §4 ile aynıdır. Yalnızca < t satırlar kullanılır. Standardizasyon istatistikleri Aşama A'da
  dilimden hesaplanmış olanlardır.
- Seçim:
  - (iii) için dondurulmuş scorer'ın en yüksek skorlu m adayı alınır.
  - (iv) için m aday düzgün rastgele seçilir. Seçim örnek başına sabit seed'le yapılır, bütün GNN seed'lerinde
    aynıdır.
  - |C| < m ise C'nin tamamı alınır.
- Seçimler bir kez hesaplanır, dosyaya yazılır ve bütün GNN seed'leri aynı dosyayı okur.

**Kenarların eklenmesi.** Kenarlar örnek başınadır. Statik grafa eklenmez, sampler'da tohum alt-grafına eklenir.
- Seçilen her v (tablosu T), tohumun alt-grafına 1. adım düğümü olarak girer. Aynı düğüm zaten örneklenmişse
  tekrar eklenmez.
- İki yönlü kenar tipi eklenir: `(T, "s1_to_<entity>", <entity>)` ve `(<entity>, "rev_s1_to_<entity>", T)`.
  Normal FK kenarları da iki yönlü olduğu için bu, mevcut grafla tutarlıdır.
- v, 2. adımda normal FK kenarlarıyla, tohum zamanına göre zaman filtresiyle genişletilir. Yani PyG yönünde
  davranır: v'nin komşuları v'ye, v de tohuma mesaj gönderir.
- (iii-own), (iii-joint) ve (iv) aynı kenar tiplerini kullanır. Model, bu kenar tiplerini metadata'dan alır.
  HeteroConv her kenar tipi için ayrı bir SAGEConv kurar. Bunun dışında model değişmez.

## 4. Eğitim ayarları ve bütçe

- Bütün kollar görevin `configs/rel-f1/<görev>.yaml` değerleriyle koşar: lr, batch size, epoch, fanout,
  temporal strategy, channels, aggr, norm.
- Bu değerler eski (hatalı) sampler'la yapılan pilotla seçildi. Pilot düzeltilmiş sampler'la yeniden
  koşulacak (kullanıcı kararı, 2026-12-01). **Aşama B, yeniden koşulan pilotun sabitlediği değerlerle
  başlar.** Aşama B başladıktan sonra bu değerler değişmez.
- Seed'ler 1–5'tir; her seed ayrı OS sürecinde koşar.
- Model seçimi her kolda aynıdır: val metriğine göre en iyi epoch (V0 sürücüsü). Rapor edilen sayı test
  metriğidir.
- **Bütçe:**
  - (ii), (iii) ve (iv) aynı satırlarla, aynı batch size ve epoch sayısıyla eğitilir, yani optimizer-adım
    sayıları eşittir.
  - (i) daha çok satır gördüğü için daha çok adım atar. Bu bilinçli bir seçimdir: (i) − (ii) tam olarak
    "veri ayırmanın maliyeti"ni ölçer.
- Hiperparametreler yalnızca config'ten okunur: m, `cand_cap`, seed'ler ve S1 değerleri.

## 5. Ölçümler

- Metrikler:
  - top3 ve dnf için test ROC-AUC;
  - position için test MAE (V0 sürücüsünün tune metriği nmae ise o da raporlanır).
- Farklar "pozitif = daha iyi" yönünde yazılır. MAE için işaret çevrilir.
- Bütün farklar seed'e göre eşleştirilmiştir. Seed sayısı n = 5'tir.
- Görev τ ve scorer s ∈ {own, joint} için:
  - **Δ_sel(τ,s)** = (iii-s) − (iv): seçimin katkısı.
  - **Δ_add(τ,s)** = (iii-s) − (ii): kenar eklemenin toplam katkısı.
  - **Δ_full(τ,s)** = (iii-s) − (i): "scorer için veri ayırmaya değer mi?"
  - Betimsel: (iv) − (ii) rastgele kenarların etkisi, (ii) − (i) veri ayırmanın maliyeti.
- Her fark için ortalama, %95 CI (t dağılımı, n=5) ve iki yönlü eşleştirilmiş t-test p değeri raporlanır.
- **Bonferroni:** Δ_sel, Δ_add ve Δ_full için ayrı ayrı, her birinde 6 karşılaştırma (3 görev × 2 scorer)
  vardır. Anlamlılık ölçütü: p × 6 < 0.01.
- Wilcoxon kullanılmaz. n=5'te iki yönlü en küçük p değeri 0.0625'tir, eşiğe hiç ulaşamaz.

## 6. Karar kuralları (ön-kayıtlı)

Her (τ, s) için:
- **"yararlı":** Δ_sel > 0 ve Δ_add > 0, ikisi de anlamlı.
- **"zararlı":** Δ_add < 0 ve anlamlı.
- **"fark yok":** diğer durumlar.

Her scorer s için **birleşik sonuç**:
1. En az iki görevde "yararlı" ve hiçbir görevde "zararlı" yok → **scorer kenarları GNN'e katkı veriyor**
   (rel-f1, bu kurulum).
2. Hiçbir görevde "yararlı" yok → **katkı yok**.
3. Diğer durumlar → kullanıcıyla yorumlanır.

**Veri ayırma kuralı** (her (τ, s) için):
- Δ_full > 0 ve anlamlı → "ayırmaya değer".
- Δ_full < 0 ve anlamlı → "değmez".
- Diğer durumlar → "belirsiz".

## 7. Leakage önlemleri

- Scorer yalnızca dilim label'larıyla eğitildi. (ii), (iii) ve (iv) dilimi görmez; boşluk label
  pencerelerinin örtüşmesini engeller.
- (i) dilimi train olarak görür. Bu bir sızıntı değildir; scorer'ı kullanmayan referans koldur.
- Kenar seçimi ve bütün öznitelikler yalnızca G_<t ve < t satırlarından hesaplanır (S1 perturbation
  testleri). Val/test örneklerinde de aynı kural geçerlidir.
- Eklenen düğümün özellikleri ve 2. adım genişletmesi sampler'ın zaman filtresinden geçer. Gelecek satır
  görünmez.
- Kod koşudan önce şu testleri içerir:
  1. Eklenen kenarlar tohuma doğru mesaj taşır (`test_sampler_direction` benzeri).
  2. Gelecekte eklenen satırlar seçimi değiştirmez.
  3. (iii) ve (iv) için kenar sayıları ≤ m.

## 8. Bilinen sınırlar

- Aday kümesi S1 ile aynıdır: yalnızca varlık grafında 2 adım ötedeki gerçek düğümler.
  - Hub üzerinden doğrudan bağlı çiftler (ör. sürücü–yarış) aday değildir. Kullanıcı kuralı bunlara izin
    veriyor (hafıza: hub-exclusion-meaning). Ama dondurulmuş scorer bunlarla eğitilmedi.
  - Bu çiftleri katmak yeni bir Aşama A ister.
- n=5 ve top3'te seed std'si yaklaşık 0.015 (sampler kontrolü). Yaklaşık 0.03'ten küçük farklar anlamlı
  çıkmayabilir. "Fark yok", "etki yok" demek değildir.
- top3'te kalan train yaklaşık 950 satırdır; (ii)–(iv) çok küçük veriyle eğitilir.
- Config değerleri tam train'li pilotla seçildi. Bu, (i)'yi hafifçe kayırabilir.
- Scorer'lar Aşama A'da probe'la rastgeleden iyi bulunmadı. Bu yüzden önsel beklenti "katkı yok"tur.
- rel-stack bu ön-kaydın kapsamı dışındadır: Aşama A orada koşulmadı.

---

## Ek 1 (2026-12-01, herhangi bir Aşama B veya S1b ölçümünden **önce**)

Kullanıcı kararları:

**(a) S1b kolları.** Hub üzerinden bağlı çiftler de denenir (`docs/s1b_scorer_protocol.md`). Kollara üç kol
eklenir. Bunlar, S1b Aşama A sonucundan bağımsız olarak koşulur:

| Kol | GNN train | Eklenen kenar |
|---|---|---|
| (iii-own-b) `rest+own_b` | kalan | S1b `own` scorer'ının C⁺ üzerindeki top-m'i |
| (iii-joint-b) `rest+joint_b` | kalan | S1b `joint` scorer'ının top-m'i |
| (iv-b) `rest+random_b` | kalan | C⁺'tan m rastgele aday |

- S1b kollarında Δ_sel, (iv-b)'ye göre hesaplanır. Δ_add ve Δ_full §5'teki gibidir.
- Seçilen v zaten örneklenmiş bir düğüm olabilir. O durumda düğüm tekrar eklenmez, yalnızca doğrudan kenar
  eklenir (§3).
- Scorer sayısı 4 olur (own, joint, own_b, joint_b). Bonferroni k = 3 görev × 4 scorer = **12**; ölçüt
  p × 12 < 0.01. §6'daki kurallar her scorer için ayrı ayrı uygulanır.

**(b) Seed sayısı ve Wilcoxon.**
- Ara aşama (bu ön-kaydın kararları): n = 5 seed, eşleştirilmiş t-test (§5–6).
- **Son raporlama aşaması:** n = 20 seed (1–20; ilk 5'i yeniden kullanılır). Eşleştirilmiş t-test ve
  Wilcoxon signed-rank (iki yönlü, exact) birlikte raporlanır, ikisinde de Bonferroni k = 12.
  - Son raporda "anlamlı" demek için iki testin ikisi de p × 12 < 0.01 vermelidir.
  - Gerekçe: Wilcoxon'da iki yönlü en küçük p değeri 2/2ⁿ'dir. p × 12 < 0.01 için en az n = 11 gerekir; bu
    yalnızca bütün seed'ler aynı yönde olduğunda yeter. 20, gerçekçi karışık sonuçlarda da güç bırakır.
- Son aşamaya geçmeden önce bu sayı config'te sabitlenir. Ara sonuçlar görüldükten sonra değiştirilirse, bu
  ayrı bir ek ve "sonuç görüldükten sonra" notuyla yazılır.

---

## Ek 2 (2026-12-02, herhangi bir Aşama B ölçümünden **önce**) — uygulama ayrıntıları

Kod: `scripts/stage_b_select.py` (seçim), `scripts/stage_b.py` (GNN + analiz), `src/rewiring/rewiring/s1_edges.py`,
`src/rewiring/eval/stage_b_stats.py`, sampler'da `inject` (`src/rewiring/data/temporal_sampler.py`). Testler:
`tests/test_stage_b.py` (§7'deki üç test ve fazlası). Bu ek kuralları değiştirmez; ön-kayıtta açık kalan
uygulama seçimlerini yazar.

**Scorer'lar.**
- Aşama A scorer'ları diske yazılmamıştı. Aynı dilim örnekleri ve aynı seed'le yeniden eğitilir.
- Holdout loss'ları Aşama A `summary.json` ile karşılaştırılır (göreli tolerans 1e-4). Tutmazsa `meta.json`
  `guard_ok=false` olur ve GNN sürücüsü başlamaz (çıkış 5).
- Ağırlıklar bu kez `selections/scorer*.npz` olarak saklanır.

**Aday alt-örneklemesi (`cand_cap`).**
- Kalan train'de S1 Geçiş 2 ile aynı rng akışı kullanılır (seed `candidates + 1`, t sırası). Seçim kümeleri
  S1 ile birebir aynı adaylardan gelir.
- Val ve test için ayrı akışlar: `candidates + 2` ve `candidates + 3`.

**Rastgele seçim (iv).**
- Örnek başına seed: `[random_seed, bölme kodu, satır]`. Bölme kodları: kalan 0, val 1, test 2.
- Seçim işlem sırasından bağımsızdır. S1 ve S1b aynı seed'i kullanır; aday kümeleri farklıdır.

**Kenar tipleri.**
- Eklemeli kolların hepsinde, dört gerçek tablonun (circuits, constructors, drivers, races) her biri için
  `(T, s1_to_drivers, drivers)` ve tersi grafa eklenir, kenar seçilmese bile. Bu tipler metadata'ya girer, böylece
  bütün eklemeli kollarda model mimarisi aynıdır.
- `full` ve `rest` kollarında bu tipler yoktur. Model RelBench modelinin aynısıdır.

**Ekleme anı.**
- 1. adımın normal örneklemesinden sonra yapılır.
- Bu tohum için zaten örneklenmiş düğüm yeniden eklenmez, yalnızca kenar eklenir. Yeni düğümler 1. adım
  frontier'ına girer ve 2. adımda tohum zamanı filtresiyle genişletilir.
- Eklenen düğümün zamanı tohum zamanını aşarsa sampler hata verir. Bu yalnızca bir güvenlik kontrolüdür:
  seçim zaten yalnızca `< t` düğümleri verir.

**Metrik.**
- position için karar metriği test MAE'dir: tahmin ile hedef arasındaki ortalama mutlak fark, işareti
  çevrilmiş. RelBench'in nmae değeri de kaydedilir.
- nmae = MAE / train std olduğundan iki metrik aynı p değerlerini verir.

**Ön-kayıt korumaları (§4).**
- `configs/rel-f1/<görev>.yaml` düzeltilmiş sampler'lı pilotla yeniden sabitlendiğinde içine `pilot_sampler: fixed`
  satırı eklenir.
- Bu satır yoksa sürücü koşmaz. Seçim dosyalarının hash'leri de her koşuda `meta.json` ile karşılaştırılır.

**Bilinen veri özelliği (sonuç görülmeden).**
- RelBench rel-f1 veritabanı 2009-11'de bitiyor. Test örnekleri ise 2010–2016 arasında.
- position test sürücülerinin yaklaşık %43'ünün o tarihe kadar hiç geçmişi yok. Bu örneklerde aday da eklenen
  kenar da yoktur.
- Bu durum bütün kollarda aynıdır. Val'de geçmişi olmayan sürücü oranı yaklaşık %5'tir.
