# S1 — Edge scorer, Aşama A (rel-f1, probe ile) — ön-kayıt

**Durum:** Hiçbir ölçüm yapılmadan yazıldı (2026-11-26). Karar kuralları koşudan sonra değişmez. Değişiklik
gerekirse ayrı bir ek olarak, gerekçesiyle ve "sonuç görüldükten sonra / önce" notuyla eklenir.

**Bağlam:** D0 (`docs/d0_diagnostic_protocol.md`) ilk proxy'nin görev faydasının vekili olmadığını gösterdi.
Kullanıcı kararları (2026-11-26):
- Seçenek 4: aday kenarları **birden çok bilgi türünü birlikte** (yapı + içerik + davranış) kullanan bir scorer
  seçer. Scorer görevin **geçmiş label'larıyla** eğitilir; algoritma her görevde aynıdır.
- Scorer, train'in **zamanca en erken %30'luk dilimiyle** eğitilir. Geri kalan her şey (probe, ileride GNN) bu
  dilimi görmez.
- Kenarlar yalnızca **gerçek düğümler** arasında kurulur. Hub/bridge tabloları (RelGNN tanımı: ≥2 FK) aday olamaz.
- Scorer hem **görev başına** hem **ortak** (üç görevin dilimleri birlikte) eğitilir.
- Aşama B'de GNN iki baseline'a karşı eğitilecek: tam train ve kalan train (§7).

## 1. Veri ve bölmeler

- Veri: rel-f1; görevler driver-top3, driver-dnf, driver-position. Val/test tablolarına dokunulmaz.
- Her görev için train satırları zamana göre:
  - **Dilim (scorer):** `t < q₃₀` (görevin train zamanlarının %30 quantile'ı).
  - **Boşluk:** `q₃₀ ≤ t < q₃₀ + Δ` atılır (Δ = görev ufku: top3/dnf 30 gün, position 60 gün). Dilimin label
    pencereleri kalan kısma değmez.
  - **Kalan (rest):** `t ≥ q₃₀ + Δ`. Aşama A'da probe, Aşama B'de GNN bunu kullanır.
- **Kalan içinde probe bölmesi:** fit = `t < E`, eval = `t ≥ E`. Görev başına tek bir E, bütün yöntemler için
  aynı:
  - `E = max(kalan zamanların %70 quantile'ı, L)`.
  - L = bu görevde değerlendirilen herhangi bir scorer'ın eğitiminde gördüğü en geç label penceresinin sonu
    (= üç görevin `q₃₀ + Δ` değerlerinin en büyüğü; görevler arası ve ortak scorer'lar da değerlendirildiği
    için).
  - Böylece hiçbir scorer, eval satırlarının olaylarını kapsayan bir label görmemiş olur.

## 2. Varlık grafı (yalnızca gerçek düğümler)

- **Gerçek tablo:** ≤1 FK'li tablolar. rel-f1: drivers, constructors, races, circuits.
- **Bağ (link) tablosu:** ≥2 FK'li tablolar (bridge: 2 FK, hub: 3+ FK). rel-f1: results, qualifying (hub);
  standings, constructor_results, constructor_standings (bridge).
- **Kenarlar G_<t:**
  - Her görünür bağ satırı (zamanı < t), FK'lerinin gösterdiği gerçek düğüm çiftlerinin hepsini bağlar
    (ör. bir results satırı: sürücü–yarış, sürücü–takım, yarış–takım).
  - Gerçek tablolar arası doğrudan FK (races → circuits) da kenardır. Zamanı, çocuk satırın zamanıdır.
  - Kenar ağırlığı = o çifti bağlayan görünür satır sayısı; "son zaman" = bu satırların en geç zamanı.
- Görünürlük D0 ile aynı: zaman sütunu olmayan tablo hep görünür; NaT zamanlı satır hiç görünmez; bir gerçek
  düğüm kendi zamanı < t ise görünür.

## 3. Adaylar ve düğüm temsili

**Aday kümesi C(u, t):** G_<t'de u'dan tam 2 adımda ulaşılan gerçek düğümler.
- u ve u'nun doğrudan komşuları hariç (bunlar zaten bağ satırlarıyla bağlı; RelGNN atomic route'ları).
- |C| > `cand_cap` ise sabit seed'le düzgün alt-örneklenir.

**Düğüm özeti S_t(v):** her gerçek düğüm için, t anında, yalnızca < t satırlardan:
- v'nin kendi sayısal sütunları.
- v'nin tablosuna FK ile bakan her çocuk tablo için:
  - log1p(geçmiş satır sayısı),
  - log1p(son `recent_days` gündeki satır sayısı),
  - çocuk tablonun sayısal sütunlarının geçmiş ortalaması (satır yoksa NaN).
- PK/FK/zaman sütunları hariç.

**Text embedding:** her gerçek düğümün text sütunları birleştirilip GloVe (RelBench'in encoder'ı) ile gömülür.
Statiktir; zamana bağlı değildir.

## 4. Çift öznitelikleri φ(u, v, t) (sabit liste)

| Grup | Öznitelik |
|---|---|
| Yapı | v'nin tablosu (one-hot); log1p(2-adım walk sayısı, ağırlıksız); log1p(2-adım walk, ağırlıklı); truncated PPR (α, `ppr_steps` adım); ara düğüm tablosuna göre ayrılmış log1p(2-adım walk) (tablo başına bir sütun); log1p(v'nin derecesi) |
| Davranış | log(1 + v'nin son aktivitesinden beri gün); log1p(v'nin son `recent_days` gündeki aktivitesi); log(1 + u–x–v yolunun en yeni zamanından beri gün), yol zamanı = min(son(u,x), son(x,v)), x üzerinden en büyüğü |
| İçerik | aynı tablo ise standardize S_t(u) ile S_t(v) cosine'ı, değilse 0; aynı-tablo göstergesi; text embedding cosine'ı |

Aktivite = düğüme FK ile bakan görünür çocuk satırlar.

## 5. Scorer

- **Model:** `s(u,v) = MLP(φ)`, tek gizli katman (`hidden`), çıktı skaler.
- **Eğitim (yalnızca dilim):** Her örnek (u, t, y) için bütün adaylar üzerinde softmax(s) ağırlıkları.
  - Her tablo T için ağırlıklı ortalama Σ_{v∈T} w_v·Ŝ_t(v) ve kütle Σ_{v∈T} w_v.
  - Bir head (tek gizli katmanlı MLP) [Ŝ_t(u), bu bloklar] → y. Binary için BCE, diğerleri için standardize y
    ile MSE.
  - Ŝ ve φ'nin standardizasyon istatistikleri yalnızca dilimden.
  - Early stopping: dilimin zamanca son `holdout_frac`'ı, holdout loss'u (task val'ine değil).
- **Kullanım:** Scorer dondurulur; head atılır. Her örnek için en yüksek skorlu `m` aday seçilir.
- **Varyantlar:**
  - `own`: görev başına, dilimin %100'ü.
  - `own_25`, `own_50`: dilimin rastgele %25 / %50'si (öğrenme eğrisi; betimsel).
  - `joint`: üç görevin dilimleri birlikte. Paylaşılan scorer, görev başına ayrı head.
  - `from_<görev>`: başka bir görevin `own` scorer'ı (görevler arası transfer).
- Scorer kalan kısmın hiçbir satırını görmez. Kod, önce yalnızca dilimden öznitelik üretir, scorer'ları eğitip
  dondurur, sonra kalan kısmı işler (iki geçiş).

## 6. Probe ve ölçümler (kalan kısımda)

- **Seçim yöntemleri:** `random` (n_random çekiliş, referans = metrik ortalaması), `walks_high`, `ppr_high`,
  scorer varyantları. Hepsi aynı C(u, t)'den, `m` aday.
- **Betimsel referanslar:** `base` (komşu bilgisi yok); `all` (bütün adayların tablo başına ortalaması; seçim
  yok).
- **Probe girdisi:**
  - base = S_t(u), log1p(derece u).
  - Komşu bloğu = her gerçek tablo için seçilen sayısı ve seçilenlerin S_t ortalaması.
  - HistGradientBoosting, ayarlar D0 ile aynı (config).
- **Metrik:** binary için AUROC, position için Spearman ρ.
- **Ölçümler:** G(r) = metrik(base + r) − metrik(base + random), eval'de, entity-cluster bootstrap %95 CI (D0 ile
  aynı). Ayrıca scorer `own` ve `joint` için aynı bootstrap'la:
  - D_w = metrik(scorer) − metrik(walks_high),
  - D_p = metrik(scorer) − metrik(ppr_high).

## 7. Karar kuralları (ön-kayıtlı)

Her görev ve her scorer varyantı (`own`, `joint`) için:
- **Seviye 1 ("rastgeleden iyi"):** G(scorer) CI > 0.
- **Basit kurallara göre:**
  - "iyi": D_w ve D_p CI'larının ikisi de > 0.
  - "kötü": herhangi biri < 0.
  - "denk": diğer durumlar.

**Birleşik sonuç (her varyant için ayrı):**
1. Üç görevin en az ikisinde Seviye 1 ve hiçbir görevde "kötü" yok → **Aşama B'ye geç** (bu varyantla).
2. Seviye 1 en fazla bir görevde → **scorer başarısız** (Aşama A, bu kurulumla).
3. Diğer durumlar → kullanıcıyla yorumlanır.

Ek kurallar:
- **Görevler arası:** `from_<görev>` varyantları için Seviye 1 tablosu raporlanır. Karar kuralı yoktur, yorumlanır.
- **Önceden kabul edilen yorum:** Aşama B'ye geçen bir varyant "basit kurallara denk" ise Aşama B'de
  walks_high/ppr_high da GNN'e karşı ayrı kol olarak koşulur.

**Aşama B (bu ön-kaydın kapsamı dışında, tasarım notu):** GNN üç kolda:
- (i) tam train, kenar eklemesi yok;
- (ii) kalan train, kenar eklemesi yok;
- (iii) kalan train + dondurulmuş scorer'ın kenarları.

(iii) − (ii) scorer'ın katkısını, (iii) − (i) "scorer için veri ayırmaya değer mi?" sorusunu ölçer. Ayrı bir
ön-kayıtla, eşit bütçe ve ≥5 seed.

## 8. Overfit ve leakage önlemleri

- Scorer label'ları yalnızca dilimden. Probe ve GNN dilimi görmez. Aradaki Δ boşluğu label pencerelerinin
  örtüşmesini engeller. Eval'in başlangıcı, bütün scorer'ların gördüğü label pencerelerinden sonradır (§1).
- Bütün öznitelikler G_<t ve < t satırlardan (D0 ile aynı kural; perturbation testleri).
- Scorer küçük (φ ~20 boyut, tek gizli katman). Early stopping dilim içi zamansal holdout'la. Hiçbir ayar
  tuning edilmez.
- Scorer GNN/probe ile birlikte eğitilmez; dondurulur, head atılır.
- Kazançlar her zaman aynı sayıda rastgele adaya ve basit kurallara karşı ölçülür.

## 9. Bilinen sınırlar

- **driver-top3'te veri az:** train 1.353 satır (1994–2004). Dilim ~400, kalan ~950 satır; probe eval'i daha da
  küçük. top3 sonuçları geniş CI'larla gelecek. Ortak scorer bunu kısmen dengeler.
- E'nin L'ye itilmesi (§1) dnf/position'da eval'i 1995 sonrasına kaydırır. Eval örneği azalır.
- Dilim en erken dönem: dnf/position'da 1950–1970'ler. Scorer eski dönem F1'inden öğrenir (dağılım kayması).
- Probe bir GNN değildir. Aşama A yalnızca seçimin bilgi taşıyıp taşımadığını ölçer.
- Softmax ile eğitilen scorer, kullanımda top-m ile seçer (eğitim–kullanım farkı).
- rel-stack'te `posts` tablosu 2 FK'li olduğu için bu tanımla "bridge" sayılır. rel-stack'e geçerken ayrıca ele
  alınacak.
- Çok sayıda karşılaştırma var. CI'lar karşılaştırma başına; düzeltme yok, sonuçlar buna göre okunur.
