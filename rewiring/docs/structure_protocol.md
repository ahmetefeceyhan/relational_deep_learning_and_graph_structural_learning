# Yapı deneyi — filtreleme, görev güdümlü kenar ekleme ve atomic route (ön-kayıt)

**Durum:** Hiçbir ana ölçüm yapılmadan yazıldı (2026-12-23). Karar kuralları koşudan sonra değişmez. Değişiklik
gerekirse ayrı bir ek olarak, gerekçesiyle ve "sonuç görüldükten önce / sonra" notuyla eklenir.

**Neden:** Projenin ana hipotezi henüz test edilmedi. Aşama B yalnızca kendi edge scorer'ımızı, yalnızca rel-f1'de
sınadı. Legacy'nin H1 reddi de kanıt sayılmaz: `legacy/experiments/temporal_sampler.py:89`'da `rewiring/`'de 2026-12-01'de
düzeltilen sampler yön hatası duruyor (2-hop bilgisi tohuma ulaşmıyor).

## 1. Soru ve hipotez

**H:** Aynı eğitim bütçesiyle, türevlenebilir filtreleme (L0 + VIB), görev gradyanıyla öğrenilen kenar şablonları ve
atomic route mesajları birlikte, düz şema grafı üzerindeki HeteroGraphSAGE'i (V0) geçer.

Kapsam: rel-f1 (driver-top3, driver-dnf, driver-position) ve rel-trial (study-outcome, study-adverse).
Kapsam dışı (gelecek çalışma): RelGT, diğer veri setleri, site-success, yoğunluk sweep'i, ölçeklenebilir ER çözücü.

## 2. Kollar

| Kol | Kapılar + VIB | Şablonlar | Atomic route |
|---|---|---|---|
| `v0` | – | – | – |
| `filter` | ✓ | – | – |
| `atomic` | – | – | ✓ (kapısız) |
| `cl` | ✓ | ✓ | – |
| `full` | ✓ | ✓ | ✓ (rota başına Hard-Concrete kapı) |

- `cl`, Cheng & Luo'nun yöntemidir (bizim uyarlamamız, `cheng_luo_baseline.md` §2). Katkımız değildir.
- Bizim eklediğimiz: atomic route ile birleşim ve eşit bütçeli, ön-kayıtlı karşılaştırma.
- `v0` aynı sürücüyle koşar. Bütün ekler kapalıyken model V0'ın aynısıdır
  (`test_v0_arm_equals_v0_model_through_efficient_path`). `results/v0/rel-f1` yalnızca betimsel karşılaştırma içindir.

## 3. Atomic route tanımı

Rota kataloğu RelGNN'in resmî kodundaki "dim-fact-dim" rotalarıdır: iki ya da daha çok FK'si olan her tabloda, her
sıralı FK çifti için `src → mid → dst`. Mesaj: `FUSE(h_mid, h_src) = W₁h_mid + W₂h_src`, sonra `mid → dst` kenarlarıyla
dst'ye toplanır. rel-f1'de 18 rota var.

RelGNN'den farklar:
1. Son toplama attention değil, V0'ın `aggr`'ıdır. Attention yeni hiperparametre (başlık sayısı) getirir.
2. Mesaj V0'ın mesajlarına eklenir, onların yerine geçmez. Böylece `atomic − v0` tek değişkenli bir farktır.
3. Örneklenen alt-graf V0 ile aynıdır. Rota yeni düğüm getirmez, yalnızca 2 adımlık bilgiyi tek katmanda taşır.

Bu yüzden `atomic` sonucu "RelGNN'in sonucu" olarak raporlanmaz.

## 4. Bütçe ve seed'ler

- lr, batch size, epoch, max_steps, channels, aggr, fanout ve sampler bütün kollarda aynı `configs/<veri seti>/<görev>.yaml`'dan
  gelir. Bu değerler V0 pilotuyla seçildi; bu V0'ı kayırabilir ve raporda belirtilir.
- Optimizer adım sayısı kollar arasında eşittir; analiz bunu denetler ve eşit değilse durur.
- Model seçimi val metriğiyledir. Kapılı kollarda epoch ile birlikte kapı eşiği de seçilir (6 değer, C&L'nin
  yöntemi). Bu ek seçim serbestliği raporda belirtilir.
- Yöntem hiperparametreleri: C&L'nin yayınlanan varsayılanları, weight_decay 0 (V0 ile aynı optimizer). Bizim verimizde
  ayarlanmadı.
- Seed: rel-f1 ve study-outcome'da 10 (1–10), study-adverse'te 5 (1–5; 83 epoch olduğu için). Her koşu ayrı süreçte.

## 5. Ölçüm ve istatistik

- Metrik: sınıflandırmada test ROC-AUC, regresyonda test MAE (farklarda işaret çevrilir; pozitif = daha iyi).
- Farklar seed eşleştirmelidir: ortalama, %95 CI, iki yönlü eşleştirilmiş t-test.
- **Birincil:** `full − v0`, 5 görev, Bonferroni k = 5, ölçüt p × 5 < 0.01.
- **İkincil:** `cl − v0`, `atomic − v0`, `filter − v0`, `full − cl`, `full − atomic`; k = 5 × 5 = 25, ölçüt p × 25 < 0.01.
  Etkinin hangi parçadan geldiğini gösterir, karar vermez.
- Wilcoxon p'si ve pozitif seed sayısı betimsel olarak kaydedilir.

## 6. Karar kuralları

Her görev için `full − v0`: anlamlı ve pozitif → **"yararlı"**; anlamlı ve negatif → **"zararlı"**; değilse **"fark yok"**.

Birleşik (5 görev de tamamsa):
1. En az iki görevde "yararlı", hiçbirinde "zararlı" değil → **hipotez destekleniyor** (bu iki veri seti, bu bütçe).
2. Hiçbir görevde "yararlı" değil → **hipotez desteklenmiyor**.
3. Diğer durumlar → karışık; görev bazında raporlanır.

Teslim tarihine kadar study-adverse bitmezse birleşik karar verilmez. Tamamlanan görevler tek tek, aynı ölçütlerle
(k = 5 kalır) raporlanır.

## 7. Sızıntı ve sağlık denetimleri

- Şablonlar ve rotalar yalnızca tohumun örneklenmiş alt-grafındaki düğümleri kullanır. Tohum zamanından sonraki bir
  düğüm görülürse koşu hata verir (`TemplateFields`).
- Sonlu olmayan kayıp ya da tahmin, aralık dışı tahmin veya art arda 3 epoch bit bit aynı val skoru → sonuç `_invalid/`
  altına yazılır, koşu tekrarlanır. İstisna: bütün kapılar kapanınca AUROC'un tam 0.5'te kalması yöntemin meşru
  sonucudur, geçersiz sayılmaz.

## 8. Bilinen sınırlar

- 10 seed'de birincil ölçüt için fark, farkların std'sinin yaklaşık 1,4 katı olmalı; 5 seed'de yaklaşık 3,2 katı.
  "Fark yok", "etki yok" demek değildir.
- rel-f1 test kümeleri küçüktür. Seed'ler arası değişim test örneklemesinden gelen belirsizliği içermez.
- İki veri seti; sonuç diğer şemalara genellenmez.

## 9. Ek — study-outcome'da uzun bütçe (keşif)

**Not: ana sonuç görüldükten sonra yazıldı (2026-12-27), bu ekin koşularından önce.** §1–8'deki kurallar ve birleşik
karar ("hipotez desteklenmiyor") değişmez. Bu ekin sonucu raporda "keşif" etiketiyle verilir.

**Neden:** Ana koşuda study-outcome 120 adımdı ve seçilen modellerde bütün kapılar açıktı. Kapı logit'i 2,0'dan başlar;
Adam bir adımda logit'i en çok yaklaşık lr kadar oynatır. Değerlendirmede bir kapının eşik 0,86'da kapanması için logit
~0,18, eşik 0,5'te kapanması için 2,0 inmelidir. Ana koşuda lr × adım = 0,12 idi: 0,5–0,86 eşiklerinde
hiçbir kapı kapanamazdı, 0,9'da ise hepsi baştan kapalıdır (sigmoid(2) = 0,88). Kapılar arasında seçim yoktu; bu
görevde `filter`, `cl` ve `full`, kapıların seçim yapması sınanmadan V0'dan kötü çıktı.

**Soru:** Kapılara kapanacak kadar adım verilince `full` ve `filter` hâlâ V0'dan kötü mü?

**Tasarım:** Ana koşudan tek hesap farkı epoch: 10 → 240 (2880 adım, lr × adım = 2,88). Değer, kapıların ana koşuda
gerçekten kapandığı driver-dnf'ye (2,93) eşitlendi. Beş kol, seed 1–10, aynı lr, batch size ve sampler; bütçe kollar
arasında eşit. Sıcaklık azaltımı ve warmup toplam adıma göre ölçeklenir (kod aynı). En iyi epoch val ile seçilir, bu
yüzden V0 da uzun eğitimden zarar görmez. Donma denetimi 2 yerine 10 aynı epoch'a izin verir: kapıların çoğu kapanınca
AUROC birkaç epoch meşru olarak aynı kalabilir. Config: `configs/structure/rel-trial_outcome_long.yaml`.

**İstatistik:** §5 ile aynı testler; birincil `full − v0` (k = 1), ikincil 5 fark (k = 5), ölçüt p × k < 0.01.

**Okuma (`full − v0`):**
1. Anlamlı ve negatif → zarar kısa eğitimle açıklanmıyor.
2. Anlamlı değil → uzun bütçede zarar gösterilemedi. "Zarar yok" ya da "yararlı" denmez.
3. Anlamlı ve pozitif → doğrulama gerektiren bir bulgu. Ana kararı değiştirmez; gelecek çalışmaya yazılır.

Seçilen modellerde açık şablon, rota ve kanal oranı birlikte raporlanır. Hepsi hâlâ açıksa val, kapıların kapandığı
modelleri tercih etmemiş demektir; bu da ayrıca yazılır. Başka görevde ya da bütçede ek koşu yapılırsa ayrı ek gerekir.
