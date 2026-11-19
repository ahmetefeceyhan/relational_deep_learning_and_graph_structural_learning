# Nullable / dangling foreign key: problem tanımı ve literatür taraması

**Tarih:** 2026-11-16 · **Durum:** tarama tamamlandı; **karar ve düzeltme §10'da** (S1, flag yok).
İlgili: `week1_notes.md` §3 (ilk tanım), `bug_nan_gradient.md` §4 (footer taraması), `legacy/tasks/kapanis.md` §4.

## 1. Sorular

1. Sorun tam olarak nedir? Hangi veri setlerinde, hangi sütunlarda, ne oranda görülüyor?
2. NULL FK'ler nereden geliyor? Hepsi aynı anlama mı geliyor?
3. RelBench bu sorunla karşılaşmıyor mu? Karşılaşıyorsa nasıl çözüyor?
4. Biz neden karşılaşıyoruz?
5. Literatürde ve diğer RDL kütüphanelerinde hangi çözümler kullanılmış?

## 2. Yöntem

- **Kod incelemesi:** kurulu RelBench 3.0.1 (`relbench/modeling/graph.py`, `relbench/base/dataset.py`,
  `relbench/load.py`), RelBench v1 dönemi kodu (GitHub, commit `f4fdd49f`, 2024-07), 4DBInfer
  (`awslabs/multi-table-benchmark`), ReDeLEx (`jakubpeleska/ReDeLEx`), RelGNN (`snap-stanford/RelGNN`).
- **Veri ölçümü:** HF Hub'daki `stanford-star/relbench-v1` parquet footer istatistikleri (6 veri seti; veri
  indirilmedi). rel-stack için yalnızca FK sütunları okunup satır düzeyinde desen çıkarıldı. rel-f1'de
  `get_db()` sonrası dtype ve NULL sayısı yerelde ölçüldü. Betik: oturum scratchpad'i (depoya girmedi).
- **GitHub issue taraması:** `stanford-star/relbench`, terimler: dangling, foreign key, nan, null, fkey.
- **Literatür:** RDL (Fey vd. 2023), RelBench, 4DBInfer, ReDeLEx, Cvitkovic (2020), Cheng & Luo (2026),
  Huang vd. (2026), Cohen-Shapira (2026), W3C Direct Mapping, eksik veri literatürü (GRAPE, MIM, Josse vd.).
  Altı makalenin PDF'inde `null|dangling|missing key|referential` araması yapıldı.

## 3. Problem tanımı

### 3.1 Belirti ve mekanizma

`solvers/effective_resistance.py:77` (`build_homogeneous_graph`) ve `rewiring/shortcut_injection.py:95`
(`build_typed_adjacency`) FK sütununu doğrudan `to_numpy(dtype=np.int64)` ile çeviriyor.

- RelBench 3 parquet'leri pandas metadata'sında FK sütunlarını **`Int64` (nullable)** olarak saklıyor
  (rel-stack ve rel-avito'da doğrulandı). `pd.read_parquet` bu tipi geri yüklüyor. rel-f1'de `get_db()`
  sonrası tüm FK'ler `Int64` (ölçüldü).
- `Int64` + `<NA>` → `ValueError: cannot convert to 'int64'-dtype NumPy array with missing values`.
  Bu, legacy V4 rel-stack çöküşüyle birebir aynı mesaj.
- `week1_notes.md` §3'te not edilen sessiz bozulma yolu (`float64`+`NaN` → çöp int) şu anki yükleme
  yolunda **tetiklenmiyor**, çünkü sütunlar `Int64` geliyor. Ancak bir ara adım sütunu `float`'a
  çevirirse (ör. `merge`, `fillna`, elle `astype`) tetiklenir. Düzeltmenin bu yolu da kapatması gerekir.

### 3.2 Ölçüm: hangi veri setlerinde NULL FK var?

Kaynak: HF parquet footer'ları (ham veri, `upto(test_timestamp)` öncesi).

| Veri seti | NULL içeren FK | Oran |
|---|---|---|
| **rel-stack** | `votes.UserId` | %99,60 |
| | `posts.ParentId` | %51,13 |
| | `postLinks.PostId` / `RelatedPostId` | %19,74 / %2,23 |
| | `votes.PostId` | %8,60 |
| | `postHistory.UserId` | %6,20 |
| | `comments.UserId` | %1,61 |
| | `posts.OwnerUserId` | %1,45 |
| **rel-avito** | `SearchInfo.UserID` | %1,27 |
| | `VisitStream.UserID` / `AdID` | %0,44 / %0,24 |
| | `AdsInfo.LocationID` | %0,42 |
| | `PhoneRequestsStream.UserID` / `AdID` | %0,41 / %0,24 |
| | `AdsInfo.CategoryID`, `SearchStream.SearchID/AdID`, `SearchInfo.LocationID` | <%0,01 (32 / 14 / 3 / 2 satır) |
| rel-f1, rel-trial, rel-amazon, rel-hm | — | %0 |

Hiçbir veri setinde aralık dışı FK değeri yok (footer max < ebeveyn satır sayısı).

**Yeni bulgu: rel-avito da etkileniyor.** Legacy'de rel-avito kaynak kısıtı nedeniyle kapsam dışıydı.
Yeni çalışmanın ana veri setleri arasında olduğu için mevcut kod rel-avito'da da çökecek.

### 3.3 rel-stack'te satır düzeyinde desenler

| Tablo | Tüm FK'leri NULL (izole düğüm) | En az bir FK'si NULL |
|---|---|---|
| votes (1.673.836) | **143.651 (%8,58)** | %99,62 |
| postLinks (103.969) | 1.267 (%1,22) | %20,75 |
| posts (415.913) | 3.486 (%0,84)\* | %51,74 |
| comments, postHistory | 0 | %1,61 / %6,20 |

\* Bu post'ların çocukları (yorum, oy) olduğu için graf içinde izole değiller.

### 3.4 NULL'ların kaynağı: dört farklı anlam

Tek bir NULL işareti en az dört farklı durumu temsil ediyor. Codd (1990) bu ayrımı "applicable"
(değer var ama bilinmiyor) ve "inapplicable" (değer kavramsal olarak yok) olarak yapmıştı. SQL bu
ayrımı benimsemedi; tek bir NULL tutuyor.

| Tür | Örnek | Kanıt | Anlam |
|---|---|---|---|
| **A. Yapısal / uygulanamaz** | `posts.ParentId` | NULL ⇔ PostTypeId ≠ 2. 203.244 cevabın hepsinde dolu, cevap olmayanların hepsinde boş (ölçüldü). | "Ebeveyn yok." Bilgi zaten `PostTypeId` özniteliğinde var. |
| **B. Tasarım gereği anonimleştirme** | `votes.UserId` | Yalnızca VoteTypeId ∈ {8, 5} satırlarında dolu (6.703 + 54; ölçüldü). Stack Exchange dökümü oy veren kullanıcıyı anonimleştiriyor (Ozar, 2018). | "Ebeveyn var ama gizlenmiş." Eksiklik rastgele değil, oy tipine bağlı (MNAR). |
| **C. Dökümde olmayan ebeveyn → reindex sırasında NULL** | `votes.PostId`, muhtemelen `OwnerUserId`, `comments/postHistory.UserId`, rel-avito FK'leri | RelBench v1 `reindex_pkeys_and_fkeys` FK'leri `merge(how="left")` ile yeniden indeksliyor; PK tablosunda olmayan değer NA oluyor. `votes.PostId` NULL'larının en büyük grubu VoteTypeId 10 (55.267 satır). | "Ebeveyn vardı ama veride yok" (silinmiş post/kullanıcı, alt örnekleme). **Çıkarım:** VoteTypeId 10'un "deletion" olduğu Stack Exchange şemasından bilinen bir kod; bu oturumda birincil kaynaktan doğrulanamadı. rel-avito'daki nedenin alt örnekleme olduğu da doğrulanmadı. |
| **D. Zamansal kesme sonrası dangling** | Teorik olarak her veri seti | `Dataset.validate_and_correct_db`: `upto(test_timestamp)` sonrası ebeveyn satır sayısını aşan FK'leri `None` yapıyor. Docstring: *"Removing rows after test_timestamp can result in dangling foreign keys."* | "Ebeveyn gelecekte." rel-f1'de 0 satır (ölçüldü). Diğer veri setlerinde ölçülmedi. |

Sonuç: "NULL FK'yi nasıl ele alalım?" sorusunun tek bir doğru cevabı olmayabilir. A türü ek bilgi
taşımıyor, B türü bilgilendirici olabilir, C türü veri kaybı, D türü ise sızıntıyı önleyen bir mekanizma.

## 4. RelBench neden karşılaşmıyor?

**Karşılaşıyor ve bilerek çözüyor.** Hatta NULL FK'yi kendisi de üretiyor (tür C ve D):

1. **Üretim:** v1'de reindex sırasındaki left merge eşleşmeyen FK'yi NA yapıyor. v1 ve v3'te
   `validate_and_correct_db` zamansal kesmeden sonra dangling FK'yi açıkça `None` yapıyor. Yorumdaki
   ifade: *"dangling foreign keys (represented as None)"*.
2. **Tüketim:** `make_pkey_fkey_graph`, kenar kurmadan önce maske uyguluyor:
   ```python
   mask = ~pkey_index.isna()                  # "Filter out dangling foreign keys"
   pkey_index = pkey_index[mask].astype(int)
   fkey_index = fkey_index[mask]
   assert (pkey_index < len(parent)).all()    # "Ensure no dangling fkeys"
   ```
   NULL FK'li satır düğüm olarak kalıyor, yalnızca o FK'nin kenarı (ve ters kenarı) kurulmuyor.
   Bu kod v1 döneminden (2024-07, commit `f4fdd49f`) beri değişmeden duruyor.
3. **Issue taraması:** `stanford-star/relbench`'te NULL veya dangling FK'nin graf kurulumunu
   bozduğuna dair bir issue yok. İlgili olanlar:
   - #63: `AcceptedAnswerId` ham Id olarak kalmış ve reindex edilmemiş (FK işaretlenmediği için).
   - #80: `AcceptedAnswerId` FK yapılmış.
   - #373: tamamen NaN sütunlar düşürülmüş.

   Bunlar sorunun komşusu, kendisi değil.

Dolayısıyla RelBench'in V0 yolu (`make_pkey_fkey_graph`) NULL'ları sessizce ve tutarlı biçimde ele
alıyor. Legacy V0'ın rel-stack'te sorunsuz koşmasının nedeni bu (0,9061 ± 0,0006).

## 5. Biz neden karşılaşıyoruz?

1. Legacy, ER ve shortcut hattı için **ikinci, bağımsız bir graf kurulumu** yazdı (homojen graf +
   tipli komşuluk). Bu kurulum `make_pkey_fkey_graph`'taki maskeyi taşımadı ve FK'yi koşulsuz `int64`'e
   çevirdi.
2. Geliştirme ve doğrulama yalnızca rel-f1'de yapıldı. rel-f1'de NULL FK sıfır olduğu için hata
   görünmedi.
3. rel-avito legacy'de kapsam dışıydı. rel-stack'te ise V4 çöktü ve kapanışta düzeltilmeden bırakıldı.
4. Yeni çalışma bu kodu (`solvers/`, `rewiring/`) taşıdı. Kapsamda hem rel-stack hem rel-avito var.

Yani sorun bir veri hatası değil, **RelBench'in graf kurulum sözleşmesinden ayrılan paralel bir kurulum**
hatası. Aynı ayrılık, ER grafıyla GNN grafının kenar kümelerinin farklı olmasına da yol açabilirdi.
Bu durum rel-f1'de oluşmuyor, NULL'lu veri setlerinde oluşurdu.

## 6. Literatürde ve pratikte bulunan çözümler

| # | Strateji | Kim kullanıyor | Not |
|---|---|---|---|
| **S1** | **Kenarı atla, satırı (düğümü) koru** | RelBench `make_pkey_fkey_graph` (§4). ReDeLEx: NA anahtar dangling kalır, graf RelBench üzerinden kurulur (`redelex/db/utils.py`: *"a missing key must stay dangling"*). W3C Direct Mapping (2012, normatif): *"a reference triple for each … foreign keys where none of the column values is NULL"*. | RDL formalizminde bir satırın FK'leri bir **küme** olarak tanımlanıyor (Fey vd., 2023, §2): K_v ⊆ {p_v′}. Kenar kümesi E = {(v₁,v₂) : p_v₂ ∈ K_v₁ ∨ …}. NULL FK, K_v'nin eksik bir elemanı olur, dolayısıyla tanım gereği kenar oluşmaz. Fiili standart bu. |
| **S2** | **Satırın tamamını kenar olarak düşür** | 4DBInfer "relation-table-as-edge" (R2NE) kipi: köprü tablo satırı iki FK arasında kenar olur. FK'lerden biri NA (−1) ise kenar tamamen atılır (`er_graph_construction.py`: *"Filter out NA keys"*). | Köprü satırı düğüm olmadığı için tek uçlu bilgi kaybolur. Atomic route (Hafta 7–8) için doğrudan emsal. |
| **S3** | **Yer tutucu ebeveyn düğümü** | 4DBInfer `KeyMapping`: FK'de geçip PK tablosunda olmayan değerler PK tablosuna yeni satır olarak eklenir. Satırın diğer sütunları NULL olur. Gerçek NA ise −1'e eşlenir ve kenar kurulmaz. | Yalnızca **değeri bilinen ama ebeveyni eksik** (tür C, değer korunmuşsa) durum için. RelBench'te değer reindex sırasında zaten kaybolduğu için doğrudan uygulanamaz. |
| **S4** | **Eksiklik göstergesi (missing indicator)** | FK'ler için uygulayan bir RDL çalışması **bulunamadı**. Öznitelik düzeyinde: Cvitkovic (2020) eksik değer için ikili bayrak ekliyor; Van Ness vd. (2022) bilgilendirici eksiklikte göstergenin performansı artırdığını, bilgilendirici olmayan eksiklikte asimptotik olarak zarar vermediğini gösteriyor; Josse vd. (2019/2024) MIA ile benzer sonuç. Projede sayısal sütunlar için zaten var (`data/missing.py`). | B türü (MNAR) NULL'lar için gerekçeli. RelBench'ten sapma olur (Karar D1, tek değişken kuralı). |
| **S5** | **Eksik bağlantıyı tahmin et (imputation)** | GRAPE (You vd., 2020) eksik değeri bipartit grafta kenar tahmini olarak ele alıyor. FK'ye uygulanan RDL örneği bulunamadı. | Anonimleştirilmiş veya silinmiş ebeveyni tahmin etmek hem gürültü hem sızıntı riski taşır. Bu proje için uygun görünmüyor. |
| **S6** | **Satırı tamamen sil** | Açık bir RDL örneği bulunamadı. | Diğer FK'lerin taşıdığı bilgiyi de siler. rel-stack `votes` tablosunun %99,6'sı giderdi. |

**RelGNN (atomic route) için not:** RelGNN kendi grafını kurmuyor, RelBench'in kenarlarını
kullanıyor. Bu yüzden S1'i miras alıyor. `dim-fact-dim` mesajında (`relgnn_conv.py`) fact satırının
NULL olan tarafındaki `edge_aggr` boş kalıyor. Bu durumda o tarafın katkısı boş toplama oluyor (PyG
sum/mean → 0) ve satır düşmüyor (kod okumasından çıkarım, koşturulmadı). 4DBInfer'in R2NE yaklaşımı (S2)
ise aynı satırı düşürüyor. Atomic route tasarımında bu iki davranıştan birinin seçilmesi gerekecek.

## 7. Bulunamayanlar / boşluk

- NULL veya dangling FK'nin RDL'de temsil, performans ya da yanlılık açısından analiz edildiği bir
  çalışma bulunamadı. RDL (2023), 4DBInfer (2024), ReDeLEx (2025), Cheng & Luo (2026, ICML, legacy'nin
  dayandığı makale), Huang vd. (2026) ve Cohen-Shapira (2026) metinlerinde konu geçmiyor. Konu yalnızca
  kod düzeyinde ve sessizce çözülmüş.
- Cohen-Shapira (2026) FK'lerin anlamının yalnızca yapısal bağlantıyla sınırlı kaldığını tartışıyor;
  NULL'a değinmiyor. Huang vd. (2026) şemadaki her FK bağlantısının grafta eksiksiz yer alması gerektiğini
  ("full-resolution") savunuyor. NULL FK bir bağlantı olmadığı için S1 bu ilkeyle uyumlu (çıkarım).
- Tür C/D NULL'ların hangi model farkına yol açtığını ölçen bir çalışma da bulunamadı.

## 8. Proje için çıkarımlar (karar değil, karar girdisi)

1. **Tutarlılık argümanı:** ER/shortcut grafı ile GNN grafı aynı kenar kümesine dayanmalı. Aksi halde
   "enjeksiyonun etkisi" ile "graf kurulum farkının etkisi" karışır (confound). S1, RelBench ile birebir
   aynı kenar kümesini verir. Alternatifler hem ER hem GNN tarafında aynı anda uygulanmak zorundadır.
2. **İzole düğümler:** S1 altında rel-stack'te 143.651 vote ve 1.267 postLink satırının hiç kenarı
   kalmıyor. Bu durum RelBench V0'da da böyle. GNN tarafında zararsız (seed'den erişilemezler). ER tarafında
   ise ayrı bileşen oluşturuyorlar. `effective_resistance.py` en büyük bağlı bileşenle
   (`largest_connected_component`) çalıştığı için bu düğümler skorlamaya girmez. Düzeltmede bileşen
   sayısı raporlanmalı.
3. **Atomic route (Hafta 7–8):** `postLinks` (%20,75 tek uçlu) bir köprü tablo. S1 (RelGNN davranışı) ile
   S2 (4DBInfer davranışı) arasındaki seçim o haftada verilmeli. Şimdiki düzeltme bu seçimi önceden
   kilitlememeli.
4. **Gösterge (S4):** B türü (`votes.UserId`) için anlamlı olabilir. Ancak RelBench'ten sapma demek ve ayrı
   bir değişken olarak ele alınmalı. Nullable-FK düzeltmesiyle aynı işte yapılmamalı.
5. **Savunmacı kontrol:** Hangi strateji seçilirse seçilsin, FK dönüşümü dtype'tan bağımsız olmalı
   (`Int64`/NA ve `float64`/NaN). Ayrıca aralık kontrolü yapmalı (`0 ≤ fk < len(parent)`, RelBench'teki
   `assert`'in karşılığı). Regresyon testi gerçek rel-stack/rel-avito desenlerini (tek uçlu ve tamamen
   NULL satır) içermeli.
6. **Ölçülmesi gerekenler:** tür D'nin (zamansal dangling) rel-stack ve rel-avito'da kaç satır ürettiği,
   yani `get_db()` sonrası NULL sayıları. Rakamlar bu belgedeki ham footer değerlerinden farklı olabilir.

## 9. Şeytanın avukatı / sınırlılıklar

- **"S1 bilgi kaybettirir":** Doğru, NULL'un varlığı grafta kayboluyor. Ancak A türü için bilgi zaten
  `PostTypeId`'de var. B ve C türleri için kayıp gerçek ama RelBench V0 da aynı kaybı yaşıyor. Bu yüzden
  karşılaştırma adil. Ek bilgi isteniyorsa bunu S4 sağlar, S1'in yerine geçmez.
- **"Literatür sessizse karar keyfi olur":** Kısmen doğru. Normatif dayanak W3C Direct Mapping ve RDL'nin
  küme formalizmi; pratikteki dayanak RelBench ve ReDeLEx. Hakemli, deneysel bir karşılaştırma yok.
- **Arama sınırları:** GitHub kod araması API hız sınırına takıldı. RelGNN araması tamamlandı, RelGT
  kodu ayrıca incelenmedi (RelBench grafını kullandığı varsayıldı, doğrulanmadı). Stack Exchange şema
  belgesi (meta.stackexchange #2677) erişilemedi. VoteTypeId anlamları birincil kaynaktan doğrulanmadı.
  Kumo / Griffin gibi ticari veya kapalı sistemler incelenmedi.
- **Yapay zekâ kullanımı:** Bu tarama Claude Code (Claude Opus 5.5) ile yapıldı. Kod okumaları, ölçümler
  ve alıntılar yukarıda kaynaklarıyla verildi. Alıntılar doğrudan kaynak metinden ya da koddan alındı.

## 10. Karar ve düzeltme (2026-11-16)

**Karar (kullanıcı):** S1. NULL FK'nin kenarı kurulmaz, satır düğüm olarak kalır. Eksiklik flag'i
**eklenmedi**. Gerekçeler:
- **Flag'lerin çoğu gereksiz:** rel-stack'teki en büyük iki NULL kaynağı başka sütunların birebir
  fonksiyonu. `posts.ParentId` NULL ⇔ `PostTypeId ≠ 2`. `votes.UserId` NULL ⇔ `VoteTypeId ∉ {5, 8}`
  (6.757/6.757 satır; ölçüldü).
- **Silinmiş kullanıcının kimliği zaten kısmen korunuyor:** NULL `OwnerUserId`'li 6.014 post'un 6.010'unda
  `OwnerDisplayName` dolu (2.246 farklı isim). NULL `comments.UserId`'nin 12.773/12.775'inde
  `UserDisplayName` dolu. `postHistory`'de bu oran daha düşük (26.901/92.119). Bu sütunlar metin özniteliği
  olarak modele giriyor.
- **Flag sızıntı riski taşıyor:** NULL döküm anındaki durumu yansıtıyor (ör. hesabın sonradan silinmesi).
  Flag bu gelecek bilgiyi açık bir özniteliğe çevirirdi.
- **Ham değeri geri getirmek pahalı:** C türünde ham Id RelBench parquet'lerinde yok. Kaynaktan yeniden
  kurulum gerekir ve RelBench ile karşılaştırılabilirlik kaybolur.

**Kod:**
- `src/rewiring/data/fkeys.py::valid_fkey_pairs` dtype'tan bağımsız çalışır (`Int64`/NA, `float64`/NaN,
  `object`/None). NULL'ları atlar. Tam sayı olmayan veya aralık dışı FK'de `ValueError` verir; bu,
  RelBench'teki `assert`'in karşılığı.
- `build_homogeneous_graph` (`solvers/effective_resistance.py`) ve `build_typed_adjacency`
  (`rewiring/shortcut_injection.py`) bu fonksiyonu kullanıyor. `model.py` ve V0 yolu değişmedi.
- Testler: `tests/test_fkeys.py` (12). RelBench `make_pkey_fkey_graph` kenar kümesiyle eşitlik (`Int64`
  ve `float64`), izole satır, tipli komşuluk–homojen graf tutarlılığı, `validate_and_correct_db`'nin
  ürettiği `None`. Düzeltmeden önce 5 test başarısızdı: `Int64`'te `ValueError`, `float64`'te sessiz
  çöp id.

**Gerçek veride doğrulama** (yalnızca anahtar ve zaman sütunları; `upto(test_timestamp)` +
`validate_and_correct_db`, yani `get_db()` ile aynı adımlar):

| Veri seti | Düğüm | Yönlü kenar | RelBench ile birebir | LCC dışı düğüm (bileşen) |
|---|---|---|---|---|
| rel-f1 | 74.063 | 338.842 | ✔ | 74 (75) |
| rel-stack | 4.247.264 | 11.625.774 | ✔ | 396.954 (288.590) |
| rel-avito | 20.679.117 | 86.108.942 | ✔ | 46.536 (46.532) |

`get_db()` sonrası NULL sayıları (§8.6'daki açık soru):
- **rel-stack:** `votes.UserId` 1.312.694 · `posts.ParentId` 166.538 · `votes.PostId` 118.045 ·
  `postHistory.UserId` 75.337 · `postLinks.PostId` 16.166 · `comments.UserId` 11.679 ·
  `posts.OwnerUserId` 5.245 · `postLinks.RelatedPostId` 1.749 · `comments.PostId` 5.
  Zamansal dangling (D) yalnızca üç sütunda var: `votes.PostId` 64, `posts.OwnerUserId` 27,
  `comments.PostId` 5.
- **rel-avito:** NULL'ların hepsi ham veriden geliyor (D türü = 0). En büyükleri `SearchInfo.UserID`
  25.254, `AdsInfo.LocationID` 24.750 ve `VisitStream.UserID` 23.151.

**Yeni açık uç (düzeltmeden bağımsız):** rel-stack'te en büyük bağlı bileşenin dışında 169.999 kullanıcı
ve 86.901 rozet kalıyor. Bunlar yalnızca rozetle bağlı küçük "kullanıcı + rozet" bileşenleri; NULL'larla
ilgisi yok. ER yalnızca en büyük bileşende hesaplandığı için bu kullanıcılar shortcut skorlamasına girmez.
Oysa kullanıcı düzeyindeki görevlerde seed olabilirler. Hafta 3–4 çözücü tasarımında ele alınmalı.

## Kaynaklar

- Codd, E. F. (1990). *The Relational Model for Database Management: Version 2*. Addison-Wesley. (İkincil: [Null (SQL), Wikipedia](https://en.wikipedia.org/wiki/Null_(SQL)))
- Cheng, Y., & Luo, S. (2026). What makes a desired graph for relational deep learning? *ICML 2026*. [arXiv:2606.08491](https://arxiv.org/abs/2606.08491)
- Cohen-Shapira, N. (2026). Beyond foreign-key connectivity: Semantic relationship representation for relational deep learning. [arXiv:2611.14706](https://arxiv.org/abs/2611.14706)
- Cvitkovic, M. (2020). Supervised learning on relational databases with graph neural networks. [arXiv:2002.02046](https://arxiv.org/abs/2002.02046)
- Fey, M., Hu, W., Huang, K., Lenssen, J. E., vd. (2023). Relational deep learning: Graph representation learning on relational databases. [arXiv:2312.04615](https://arxiv.org/abs/2312.04615)
- Huang, Y., Sun, Q., Li, J., & Fu, X. (2026). Is fixing schema graphs necessary? Full-resolution graph structure learning for relational deep learning. [arXiv:2605.21475](https://arxiv.org/abs/2605.21475)
- Josse, J., Chen, J. M., Prost, N., Varoquaux, G., & Scornet, E. (2024). On the consistency of supervised learning with missing values. *Statistical Papers, 65*(9), 5447–5479. [arXiv:1902.06931](https://arxiv.org/abs/1902.06931)
- Ozar, B. (2018). A gentle introduction to the Stack Overflow schema. [brentozar.com](https://www.brentozar.com/archive/2018/02/gentle-introduction-stack-overflow-schema/)
- Peleška, J., & Šír, G. (2025). REDELEX: A framework for relational deep learning exploration. [arXiv:2506.22199](https://arxiv.org/abs/2506.22199) · kod: [jakubpeleska/ReDeLEx](https://github.com/jakubpeleska/ReDeLEx)
- RelBench kodu ve issue'ları: [stanford-star/relbench](https://github.com/stanford-star/relbench) (#63, #80, #373)
- RelGNN kodu: [snap-stanford/RelGNN](https://github.com/snap-stanford/RelGNN) (`examples/atomic_routes.py`, `examples/relgnn_conv.py`)
- Van Ness, M., Bosschieter, T. M., Halpin-Gregorio, R., & Udell, M. (2022). The missing indicator method: From low to high dimensions. [arXiv:2211.09259](https://arxiv.org/abs/2211.09259)
- W3C (2012). *A Direct Mapping of Relational Data to RDF* (W3C Recommendation), §2.1, §3. [w3.org/TR/rdb-direct-mapping](https://www.w3.org/TR/rdb-direct-mapping/)
- Wang, M., Gan, Q., Wipf, D., Cai, Z., vd. (2024). 4DBInfer: A 4D benchmarking toolbox for graph-centric predictive modeling on relational DBs. *NeurIPS 2024 Datasets & Benchmarks*. [arXiv:2404.18209](https://arxiv.org/abs/2404.18209) · kod: [awslabs/multi-table-benchmark](https://github.com/awslabs/multi-table-benchmark)
- You, J., Ma, X., Ding, D. Y., Kochenderfer, M., & Leskovec, J. (2020). Handling missing data with graph representation learning. *NeurIPS 2020*. [arXiv:2010.16418](https://arxiv.org/abs/2010.16418)
