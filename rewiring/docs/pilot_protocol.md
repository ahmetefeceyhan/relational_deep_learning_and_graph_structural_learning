# Pilot Protokolü — Hiperparametrelerin test tabanlı sabitlenmesi (ön-kayıt)

Durum: **ön-kayıt, 2026-10-28.** Bu belge pilot koşulardan ÖNCE yazılmıştır; seçim kuralları
pilot sonuçları görüldükten sonra değiştirilmez. Değişiklik gerekirse yeni bir tarihli bölüm
eklenir, eski metin silinmez.

## 1. Amaç ve ilke

Ana deneylerdeki eğitim sabitleri (bs, lr, epoch, fanout, channels, aggr, temporal strategy)
**sezgiyle veya literatürden doğrudan alınmaz**; V0 baseline üzerinde, her görev için ayrı ayrı,
önceden yazılmış bir karar kuralıyla pilot testten seçilir. Literatür değerleri (RelBench,
RelGT) yalnızca aday kümelerinin merkezini belirler.

PDF planından sapma: planda sabit verilen bs=256/1024 ve lr=1e-4 (RelGT makalesinden gelir)
burada **aday** olarak grid'e girer, doğrudan sabitlenmez.

## 2. Ayarlanmayan (tasarım gereği sabit) öğeler

| Öğe | Değer | Neden ayarlanmıyor |
|---|---|---|
| `num_layers` | 2 | Deneyin yapısını belirler: rewiring'in erişim kazancı katman sayısına bağlıdır (2 katmanda 3-hop yol erişilemez). Ayarlanırsa ölçülen şey değişir. |
| Backbone ailesi | SAGE ve RelGT (ikisi de) | Seçilecek bir değer değil, deney faktörüdür. Her backbone kendi pilotunu ayrı alır (RelGT pilotu, backbone Hafta 7–8'de hazır olunca). |
| Optimizer | Adam, schedule yok | RelBench referans uygulaması. |
| Model seçimi | Her koşuda best-val epoch | RelBench referans uygulaması; tüm varyantlara aynı kural. |

## 3. Kapsam

- **Model:** V0 (rewiring yok). Ayar yalnızca baseline'da yapılır → karşılaştırma yöntemimizin
  aleyhine (muhafazakâr) yanlıdır; bu bilinçli kabul edilir. Yönteme özgü parametreler (λ, λ_k)
  Faz 2'de ayrıca taranır.
- **Görev düzeyi:** Her görev için ayrı pilot. Bir görevin pilotu koşulamıyorsa (bkz. §7)
  sabitler, en benzer görevin (aynı görev tipi, en yakın train boyutu) pilot sonucundan
  gerekçeli çıkarımla belirlenir ve sonuç tablosunda **"çıkarım"** olarak işaretlenir;
  test edilenler **"test"** olarak.
- **Seed'ler:** Pilot seed'leri **101–105**; ana deney seed'lerinden ayrıdır.
- **Split:** Yalnızca validation. Pilot sürücüsü test metriğini hesaplamaz.

## 4. Sıra (beklenen etki büyükten küçüğe) ve aday kümeleri

Koordinat inişi: her blok sabitlendikten sonra sonraki bloklarda o değer sabit tutulur.
Güçlü etkileşen bs ve lr tek blokta birlikte taranır.

| Blok | Parametre | Adaylar | Koşu / görev |
|---|---|---|---|
| 1 | bs × lr | bs ∈ {128, 256, 512, 1024} × lr ∈ {1e-4, 5e-4, 1e-3, 5e-3} | 16 × 5 = 80 |
| 1b | epoch sayısı | Blok 1 koşularının epoch-başı val eğrisinden (ek koşu yok) | 0 |
| 2 | fanout (`num_neighbors`, FK başına) | {32, 64, 128, 256} | 20 |
| 3 | `channels` | {64, 128, 256} | 15 |
| 4 | `aggr` | {sum, mean} | 10 |
| 5 | `temporal_strategy` | {uniform, last} | 10 |

Blok 1'de varsayılan (henüz ayarlanmamış) değerler: fanout 128, channels 128, aggr sum,
temporal uniform (RelBench).

## 5. Karar kuralı

Her blokta, her aday için 5 pilot seed'inin best-val metriği alınır (yönü görev metriğine göre:
AUROC/MAP yüksek, MAE düşük daha iyi).

1. `a*` = ortalaması en iyi aday.
2. Her diğer aday `c` için seed-eşli fark `d_c = metric(a*) − metric(c)` (iyileşme yönünde),
   `SE_c = sd(d_c) / √5`.
3. `mean(d_c) ≤ SE_c` olan adaylar `a*` ile **eşit** sayılır. Eşitler kümesi = {a*} ∪ {eşitler}.
4. Eşitler kümesinden **en ucuz** olan seçilir. Maliyet = seçilen epoch'a kadar ölçülen ortalama
   eğitim süresi (duvar saati); eşitse tepe bellek; o da eşitse en iyi ortalama.

**Epoch (Blok 1b):** seçilen (bs, lr) için, her E üst sınırında "E'ye kadar görülen en iyi val"
seed ortalaması hesaplanır; aynı kural uygulanır (aday = E değerleri, maliyet = E). Yani en iyi
E'den 1 SE'den fazla geride olmayan en küçük E seçilir.

**Pilot eğitim üst sınırı:** epoch ≤ 100 ve toplam optimizer adımı ≤ 20.000, hangisi önce gelirse.
(Bu bir meta-parametredir; seçilen E üst sınıra denk gelirse sınır o görev için genişletilip
blok tekrarlanır ve bu not edilir.)

**Adım bütçesi eşitliği (confound kontrolü):** ana deneyde aynı görevin tüm varyantları aynı
(bs, epoch, `max_steps_per_epoch`) ile koşar; böylece optimizer adım sayısı görev içinde birebir
eşittir. Görevler arası adım farkı adalet sorunu değildir.

### 5a. Düzeltme — 2026-10-28 (pilot koşuları başlamadan önce, uygulama sırasında)

§5'teki epoch kuralı "her E üst sınırında E'ye kadar görülen en iyi val" üzerinden tanımlanmıştı.
Kod testinde bunun hatalı olduğu görüldü: bu seri her seed için monotondur, seed-eşli farklar hiç
negatif olmaz ve 1-SE kuralı gürültünün maksimumunu yakalayan her ek epoch'u anlamlı sayarak
sistematik olarak en uzun eğitimi seçer (iyimserlik yanlılığı). **Yeni kural:** aday E'nin skoru,
**epoch E'deki val değeridir** (klasik 1-SE early-stopping); maliyet = E; en iyi ortalama E'den
1 SE'den fazla geride olmayan en küçük E seçilir. Aday E'ler 1..(en kısa eğri uzunluğu).
Ana deneyde model seçimi değişmez: E epoch eğitilir, best-val epoch'u kullanılır. Hiçbir pilot
sonucu görülmeden yapılmıştır.

**Netleştirme (aynı gün):** blok adaylarının maliyeti = seed'lerin best-val epoch'una kadar
birikmiş eğitim süresinin ortalaması (duvar saati, val hariç).

## 6. Bellek probu

Her konfigürasyon tam koşudan önce tek bir forward+backward ile tepe bellek açısından ölçülür.
Lokal sınırı aşan konfigürasyon "lokalde koşulamaz" diye kaydedilir ve kiralık donanım
aşamasına ertelenir; o bloğun kararı ertelenen adaylar koşulana kadar verilmez (adaylar
sessizce düşürülmez).

## 7. Donanım

- **Pilot:** Windows makinesi (Ryzen 5 2600X, RX 9060 XT 16 GB, native Windows ROCm 7.2.1;
  ayrıntı `legacy/results/env_setup.md`). Linux gerekmez.
- **Geliştirme / testler:** Apple M2 16 GB (yalnızca kod, pytest, kısa duman testleri).
- **Kiralık donanım:** yalnızca son aşama ve lokalde koşulamayan pilotlar (büyük olasılıkla
  rel-amazon, rel-hm).

## 8. Çıktılar

`results/pilot/<dataset>/<task>/block<N>.json` — seed başı epoch-başı val eğrileri, süre,
tepe bellek, karar kuralının ara değerleri ve seçilen değer. Yazıldıktan sonra dondurulur.
Seçilen değerler `configs/` altına görev başına aktarılır.

## 9. Ek — 2026-11-04 (pilot koşuları başlamadan önce): eksik değer yöntemi

Pilot ve ana deney, baseline dahil tüm varyantlarda `data.missing.strategy: median_mode_mask` ile koşar
(`docs/missing_values.md`). Duman testi dışında hiçbir pilot sonucu üretilmemiştir; seçim kuralları değişmez.

## 10. Ek — 2026-11-16 (pilot koşuları başlamadan önce): donanım düzeltmesi

§7'deki pilot makinesinin GPU'su **RX 9060 XT 8 GB**'tır (16 GB değil; torch `total_memory` = 8,54 GB,
`docs/windows_env_report.md`). Bellek probu eşiği aynı kalır (`probe_max_device_mem_frac: 0.85` × cihaz toplamı).
Pilottan önce en ağır aday köşesi (bs ∈ {512, 1024} × fanout ∈ {128, 256} × channels ∈ {128, 256}) ayrı bir
ölçümle (`configs/pilot_memprobe.yaml`, seed 1, val/test skoru kullanılmaz) sınanır. Hepsi sığarsa aday kümeleri
değişmez. Sığmayan varsa aday kümesine dair karar, hiçbir pilot sonucu görülmeden bu bölüme ek olarak yazılır.
GPU koşuları bit-bit deterministik değildir (aynı yapılandırmada 1e-5 mertebesinde val farkı); seçim kuralı etkilenmez.

### 10a. Düzeltme — 2026-11-16 (pilot koşuları başlamadan önce): bs aday kümesi

§10'daki ölçüm (`docs/windows_pilot_report.md`, `docs/windows_memprobe/`) sonucu: bs=1024 ile channels=256
(8,6 ve 9,1 GB) 7,26 GB eşiğini aşıyor; sığan bs=1024 adayları da bs=512'nin 7–20 katı adım süresi gösteriyor
(muhtemelen GPU belleğinin sistem belleğine taşması). Bu, §5'teki duvar-saati maliyetini donanım yüzünden bozar.
Ayrıca driver-top3'te (~1,35 bin train satırı) bs=1024 epoch başına 2 adım, yani neredeyse tam batch'tir.

**Değişiklik:** rel-f1 pilotunda Blok 1 bs adayları **{128, 256, 512}** (16 yerine 12 aday, 60 koşu/görev). Diğer
bloklar ve tüm kurallar aynıdır. bs=1024, kiralık donanımda koşacak veri setlerinin pilotlarında aday olarak kalır;
o pilotların aday kümeleri koşudan önce ayrıca yazılır. Karar yalnızca bellek/süre ölçümüne dayanır; hiçbir pilot
skoru görülmeden yapılmıştır.

## 11. Ek — 2026-11-21 (rel-f1 pilot sonuçları görüldükten SONRA): ana deneyde epoch bütçesi

**Durum:** bu ek, rel-f1 pilotunun üç görevi tamamlanıp skorları incelendikten sonra yazılmıştır
(post-hoc). Pilotun kendi kararları (`decision.json`, 1-SE ile seçilen E dahil) değişmez; ek yalnızca
ana deneyin Blok 1b çıktısını nasıl kullandığını tanımlar.

**Değişiklik:** ana deneyde `train.epochs` = Blok 1b'nin **`best_by_mean`** değeri (seçilen bs×lr için
seed ortalaması en iyi olan epoch); 1-SE ile seçilen "en ucuz eşit" E kullanılmaz. Model seçimi değişmez:
E epoch eğitilir, best-val epoch'u kullanılır (§2). Kural tüm görevlere aynı uygulanır.

**Gerekçe (skor değerlerinden bağımsız):**
1. §5'teki "eşitlerden en ucuz" kuralı pilotun maliyetini düşürmek için tasarlandı. Ana deneyde E bir üst
   sınırdır; aşırı uyumu zaten best-val seçimi engeller, bütçeyi kısmanın getirisi yoktur.
2. Pilot yalnızca V0 üzerinde yapılır (§3). Faz 2 varyantları (L0/VIB kapıları, öğrenilebilir şablon
   kapıları) daha yavaş yakınsayabilir; kısa bir bütçe bu varyantları sistematik olarak cezalandırır.
   Adım bütçesi eşitliği (§5) korunur: aynı görevin tüm varyantları aynı E ile koşar.
3. Tetikleyici gözlem: driver-top3'te 1-SE E=3 seçti; epoch başına 11 adım (bs=128, ~1,35 bin satır),
   yani toplam 33 optimizer adımı.

**rel-f1 sonucu:**

| Görev | 1-SE E (pilot) | `best_by_mean` E (ana deney) |
|---|---|---|
| driver-top3 | 3 | 6 |
| driver-dnf | 13 | 19 |
| driver-position | 19 | 21 |

Diğer sabitler pilot kararlarından değiştirilmeden alınır: `configs/rel-f1/<görev>.yaml`.

**Bilinen sınırlama (değiştirilmedi):** `temporal_strategy` en son blokta (b5) seçildi ve üç görevde de
pilotun en büyük etkisini verdi (`last`, uniform'a karşı top3 +0,084 AUROC). b1–b4 kararları uniform
altında alındı; koordinat inişinin sıra varsayımı (§4) rel-f1'de tutmadı. Kararlar olduğu gibi dondurulur.

## 12. Ek — 2026-11-23 (rel-f1 sonuçları görüldükten sonra, diğer veri setlerinin pilotlarından ÖNCE): blok sırası

**Durum:** rel-f1 pilotunun sonuçlarına dayanır (post-hoc rel-f1 için), ama rel-f1 dışındaki hiçbir veri setinde
pilot koşusu yapılmadan yazılmıştır (o veri setleri için ön-kayıt). rel-f1 yeniden koşulmaz; kararları §4 sırasıyla
alınmış olarak kalır (§11'deki sınırlama notu).

**Gözlem:** §4'teki sıra "beklenen etki büyükten küçüğe" ilkesine dayanıyordu ve `temporal_strategy` en küçük etki
sanılıp sona konmuştu. rel-f1'in üç görevinde de en büyük etki bu bloktan geldi (`last`; top3 +0,084 AUROC,
dnf +0,023 AUROC, position −0,036 NMAE). Önceki bloklar uniform altında seçildi.

**Değişiklik (rel-f1 dışındaki tüm veri setleri, `configs/pilot_v2.yaml`):**

| Blok | Parametre | Adaylar |
|---|---|---|
| 1 | `temporal_strategy` | {uniform, last} |
| 2 | bs × lr (+ epoch, eski 1b kuralı) | bs ∈ {128, 256, 512, 1024} × lr ∈ {1e-4, 5e-4, 1e-3, 5e-3} |
| 3 | fanout | {32, 64, 128, 256} |
| 4 | `channels` | {64, 128, 256} |
| 5 | `aggr` | {sum, mean} |

- Blok 1'in taban değerleri RelBench `examples/gnn_entity.py` varsayılanlarıdır: bs 512, lr 0,005, fanout 128,
  channels 128, aggr sum. Epoch henüz seçilmediği için Blok 1 `train.max_epochs` ile koşar; skor, seed başı
  best-val'dir (§5, Blok 1'deki ile aynı). Epoch seçimi Blok 2'nin eğrilerinden yapılır; ana deneyde §11 geçerlidir.
- Karar kuralı (§5, §5a), seed'ler, eğitim sınırları ve bellek kapısı (§6, §10) değişmez. bs aday kümesi her veri
  setinde bellek ölçümüne tabidir; sığmayan aday sessizce düşürülmez, karar o veri setinin pilotundan önce bu
  belgeye ek olarak yazılır (§10a'daki gibi).
- Sonuç tablolarında rel-f1'in farklı sırayla ayarlandığı belirtilir.

**Gerekçe:** §4'ün kendi ilkesi (en büyük etki önce) ve koordinat inişinde baskın bir parametrenin, diğerlerinin
seçildiği tabanı belirlemesi gerektiği. Maliyet: tek bir 2 adaylı blok (10 koşu); bs×lr ile birlikte grid'e almak
(24 aday) en pahalı bloğu iki katına çıkarırdı.

### 12a. Ek — 2026-11-24 (rel-trial pilot koşuları başlamadan önce): rel-trial bellek kapısı

**Durum:** rel-trial'da hiçbir pilot koşusu yapılmadan yazılmıştır (ön-kayıt). Yalnızca bellek ve süre ölçümüne
dayanır. Ölçümün 2 adımlık skorları kullanılmamıştır.

**Ölçüm** (`configs/pilot_memprobe_v2.yaml`, `docs/windows_memprobe_rel-trial/`, `docs/windows_week2_report.md` §B):
en ağır köşenin (bs ∈ {512, 1024} × fanout ∈ {128, 256} × channels ∈ {128, 256}) 8 adayının hepsi study-outcome ve
site-success'te sığdı. Tepe GPU belleği 0,88–3,91 GB, eşik 0,85 × 8,54 = 7,26 GB.

**Karar:** rel-trial'da §12'deki aday kümeleri **değişmez**; bs=1024 dahil. study-adverse ölçülmedi. study-outcome
ile aynı varlık tablosunu (`studies`) ve aynı grafı kullanır. Her koşunun kendi bellek probu (§6) yine uygulanır.
Sığmayan çıkarsa blok §6'ya göre ertelenir.

**Süre (bilgi; seçim kurallarını değiştirmez):** probe adım süreleriyle §5 üst sınırları altında (100 epoch / 20.000
adım; erken durdurma yok), taban yapılandırmada seed başına tahmin: study-outcome ~12 dk, site-success ~80–120 dk.
Görev başına ~135 koşu. site-success'in lokal maliyeti (~8–9 gün) ayrıca karara bağlanacak ve bu karar o görevin
koşusundan önce buraya ek olarak yazılacak. study-outcome ve study-adverse lokalde koşar.

### 12b. Ek — 2026-11-25 (site-success pilotu başlamadan önce): site-success zamanlaması

**Karar (kullanıcı):** site-success pilotu şimdi lokalde **koşulmaz**. Kiralık donanıma geçmeden önce, lokalde
koşabilen görevlerle deney hattının her adımı uçtan uca doğrulanır. Her şey uygunsa site-success, kiralık
donanımda diğer büyük görevlerle (rel-amazon, rel-hm) birlikte koşulur. Pilot protokolü (§5 karar kuralı, aday
kümeleri, üst sınırlar) site-success için değişmez; yalnızca koşunun zamanı ve donanımı değişir. Donanım değişikliği
§10'daki ilkeye tabidir: kiralık donanımda her koşunun kendi bellek probu (§6) yeniden uygulanır.
