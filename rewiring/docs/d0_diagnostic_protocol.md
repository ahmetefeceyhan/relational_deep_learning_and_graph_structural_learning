# D0 tanı deneyi: proxy target görev alakasını yakalıyor mu? (ön-kayıt)

**Durum:** Hiçbir ölçüm yapılmadan yazıldı (2026-11-26). Karar kuralları koşudan sonra değişmez. Değişiklik
gerekirse ayrı bir ek olarak, gerekçesiyle ve "sonuç görüldükten sonra" notuyla eklenir.

**Neden:** Seçenek D (`docs/rewiring_criterion_literature.md` §5–§6, §9) görev label'ı görmeyen bir edge
scorer'ı bir **proxy target** ile eğitmeyi öneriyor. Scorer'a emek vermeden önce iki şeyi görmek istiyoruz:

1. Proxy target'a göre "faydalı" olan aday kenar seçimleri, görev label'ına göre de faydalı mı?
2. Hangi yapısal ölçütler (PPR, walk count, recency, degree) gerçekten faydalı komşu seçiyor?

GNN ve scorer eğitilmez. Yalnızca düşük kapasiteli, sabit ayarlı bir **probe** model kullanılır.

## 1. Kurulum

**Veri ve görevler** (`configs/diagnostic/d0.yaml`):
- rel-f1: driver-top3, driver-dnf, driver-position.
- rel-stack: user-engagement, user-badge.
- rel-avito, rel-amazon, rel-hm **dokunulmaz** (D'nin nihai değerlendirmesi için held-out).

**Örnekler:** Görevin **train** tablosundaki `(u, t)` satırları; sabit seed'le en fazla `n_samples` satır.
- Bir örneğin proxy'si hesaplanabilmesi için `t + Δ ≤ val_timestamp` olmalı. Örnekler buna göre süzülür.
- Val ve test tablolarına hiç dokunulmaz.

**Causal graf G_<t:** `build_homogeneous_graph(get_db())` grafının, zamanı **< t** olan satırlarla sınırlanmış
hâli.
- Zaman sütunu olmayan tablolar statik sayılır; her zaman görünür.
- Zaman sütunu boş (NaT) olan satırlar hiçbir zaman görünmez (muhafazakâr).
- Bir kenar, iki ucu da görünürse vardır.
- Her örnek kendi t'sinin grafını görür. Cheng & Luo'nun `input_time = t − 1` kuralıyla aynı.

**Aday kenarlar C_k(u, t), k ∈ {2, 3}:** G_<t'de u'dan tam k adımlık bir walk ile ulaşılan düğümler.
- u ve u'nun 1-hop komşuları hariç.
- |C| > `cand_cap` ise sabit seed'le düzgün alt-örneklenir.

**Ölçütler** (her aday v için, yalnızca G_<t'den):

| Ad | Tanım |
|---|---|
| `ppr` | Truncated PPR. `π = Σ_{l=0..k} α(1−α)^l · e_u P_t^l`, `P_t = D_t⁻¹ A_t`, α config'te |
| `walks` | `(A_t^k)[u, v]`: u'dan v'ye k adımlık walk sayısı (çok yolla desteklenme) |
| `recency` | `t − time(v)`. Küçük olan daha yeni; statik düğümler en sonda |
| `deg` | v'nin G_<t'deki derecesi |

ER bu tanıya girmez. ER'nin görev alakasıyla ilişkisi ER tanısında ölçüldü ve çıkmadı.

**Seçim kuralları** (her örnek için `m` aday seçilir; |C| < m ise hepsi):

| Kural | Seçim |
|---|---|
| `random` | Kontrol: sabit seed'le rastgele |
| `ppr_high` | En yüksek `ppr` |
| `walks_high` | En yüksek `walks` |
| `recent` | En küçük `recency` |
| `deg_high` | En yüksek `deg` |
| `deg_low` | En düşük `deg` |

**Target'lar:**
- *task*: train tablosundaki label `y(u, t)`.
- *proxy*: `log1p(#{u'ya FK ile bağlı, zamanı [t, t+Δ) aralığında olan satırlar})`. Bütün zaman sütunlu
  tablolar ve u'nun tablosuna giden bütün FK sütunları sayılır.
  - Birincil Δ = 90 gün. Robustness Δ = 365 gün (kendi örnek süzmesiyle).
  - Proxy, görev tanımına bakılmadan ve her veritabanında aynı kuralla üretilir.

**Probe girdisi:**
- *base*: u'nun kendi satırının sayısal sütunları, u'nun G_<t'deki derecesi ve geçmiş aktivitesi
  (`log1p` aynı sayım, `[t − Δ, t)` penceresinde).
- *komşu bloğu*: seçilen aday düğümler için, her tablo T için seçilen v sayısı ve T'nin her sayısal sütununun
  ortalaması (seçilen yoksa NaN).
- Sütun düzeni veri seti başına sabit. PK ve FK sütunları hariç.

**Probe:** `HistGradientBoosting` (binary label → classifier, diğerleri → regressor). Ayarlar config'te sabit; hiç
tuning yapılmaz.
- Fit: örnek zamanlarının `split_quantile` quantile'ından önceki t'ler.
- Eval: sonraki t'ler. Hepsi val_timestamp'ten önce.
- Metrik: binary için AUROC, diğerleri için Spearman ρ (tahmin, target).

## 2. Ölçümler

- **G(r) = metrik(base + r bloğu) − metrik(base + random bloğu)**. Aynı sayıda aday, farklı seçim.
  - %95 CI: eval örnekleri üzerinde entity düzeyinde cluster bootstrap. Tahminler sabit; refit yok.
  - Her (veri seti × görev × k × target) için ayrı.
- Betimsel ölçümler:
  - metrik(base), metrik(base + random): komşu bilgisi işe yarıyor mu?
  - Probe'un fit ve eval metriği arasındaki fark (overfit göstergesi).
  - Spearman(proxy, task label): proxy–görev örtüşmesi.
  - Kural sıralarının task ve proxy arasındaki Spearman'ı.

## 3. Karar kuralları (ön-kayıtlı)

**Kural sinyali:** G_task(r) CI > 0 ise "r görev için faydalı". CI < 0 ise "zararlı". Diğer durumda "ayırt
edilemez".

**Proxy uyumu**, her (veri seti × görev × k) için, birincil Δ ile:
- **"çelişkili":** görev için anlamlı (CI 0'ı dışlayan) bir kuralın proxy'de anlamlı ve **ters** işaretli olması.
- **"uyumlu":** çelişki yok, görev için anlamlı en az bir kural var ve bu kuralların en az yarısı proxy'de de aynı
  işaretle anlamlı.
- **"belirsiz":** diğer durumlar (görev için anlamlı kural yoksa dahil).

**Birleşik sonuç:**
1. Hiç "çelişkili" yok VE iki veri setinin her birinde en az bir "uyumlu" var → **D'ye devam**: proxy, görev
   faydasının makul bir vekili.
2. "Çelişkili" sayısı "uyumlu" sayısından fazla → **D zayıf**: proxy'yi değiştir (ön-kayıtlı yeni tanı) ya da
   C/E'ye kay.
3. Diğer durumlar → kullanıcıyla birlikte yorumlanır.

**Ölçüt seçimi** (D'nin girdileri için): bir ölçüt, iki veri setinin en az birinde, en az bir görevde, iki k'nin
ikisinde de "faydalı" ise D'nin girdisi olarak önceliklendirilir. Faydalı çıkmayan ölçütler girdiden çıkarılmaz.
Scorer onları kendisi ağırlıklandırır; ama "bunu seçmek fayda getirir" iddiası kurulamaz.

## 4. Overfit'e karşı tasarım

Kullanıcının endişesi: train'de GNN ve scorer birlikte overfit olur, validation'da patlar.

Bu tanıda alınan önlemler:
- Probe düşük kapasiteli. Ayarı sabit, tuning yok.
- Fit/eval ayrımı zamansal ve val'den önce.
- Kazanç her zaman aynı sayıda **rastgele** komşuya karşı ölçülüyor. "Daha fazla bilgi" ile "doğru bilgi"
  birbirinden ayrılıyor.
- Probe'un fit ve eval arasındaki farkı raporlanıyor.

D'nin kendisi için (bu tanının kapsamı dışında, tasarım şartı olarak not):
- Scorer, task GNN'iyle **birlikte eğitilmez**. Önce proxy ile eğitilip dondurulur; task GNN'i dondurulmuş
  scorer'ın kenarlarıyla eğitilir. İkisi birbirine uyum sağlayamaz.
- Scorer'ın early stopping'i task val'ine değil, **proxy'nin kendi zamansal holdout'una** göre yapılır.
- Scorer girdileri düşük boyutlu (çift başına birkaç skor + path type). Kenar bütçesi sabit.
- Her task'ta "aynı bütçeyle rastgele kenar" ve "tek kural (ör. ppr_high)" kontrolleri raporlanır. Öğrenilmiş
  scorer bunları geçmiyorsa fayda iddia edilmez.

## 5. Bilinen sınırlar

- Probe, mean aggregation ile tek katmanlı bir özet. GNN'in göreceği bilginin tamamı değil.
- Metin ve kategorik sütunlar probe'a girmiyor (sayısal sütunlar).
- Feature similarity (type-wise kNN) bu tanıda yok. Aday kümesi k-hop ve aynı tipten adaylar k ≤ 3'te nadir. Ayrı
  bir tanı gerekir.
- Örnekler görevlerin train tablolarından geliyor. Hangi (u, t)'lerin seçildiği görevden etkileniyor. Scorer
  eğitiminde örnekler görevden bağımsız seçilecek.
- rel-stack alt-örneklendi (`n_samples`).

## 6. Ek — 2026-11-26 (duman testinden SONRA, gerçek koşudan ÖNCE): random kontrolü

Duman testi (`results/_smoke/d0/`, rel-f1, görev başına 600 örnek, n_boot 50) yalnızca hattın çalıştığını
doğrulamak için koşuldu; sayıları yorumlanmadı ve karar girdisi değildir.

Görülen sorun: `random` kontrolü **tek** bir rastgele çekiliş. Referansın kendisi çekiliş gürültüsü taşıyor ve
bootstrap CI bu gürültüyü kapsamıyor. Bu nedenle:
- `random` referansı `n_random = 5` bağımsız çekilişe çıkarıldı. Her çekiliş için ayrı probe fit edilir.
- Referans metriği, 5 çekilişin metriklerinin ortalamasıdır. Bootstrap'ta da her örneklemede aynı ortalama
  alınır.
- "Komşu kazancı" da aynı ortalamayla hesaplanır: ortalama(random) − base.

Bu değişiklik yalnızca kontrolün gürültüsünü azaltır. Karar kuralları (§3), örnek boyutları, ölçütler ve seed'ler
değişmedi.
