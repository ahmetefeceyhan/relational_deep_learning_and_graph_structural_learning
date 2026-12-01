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
