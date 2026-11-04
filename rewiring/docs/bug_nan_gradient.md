# NaN-gradyan hatası (sayısal encoder) — kök neden analizi

**Durum:** tanı 2026-10-29. Düzeltme 2026-11-04: `docs/missing_values.md` (medyan/mod + gösterge). Aşağıdaki metin tanı anının kaydıdır.
**Ortam:** torch 2.13.0, pytorch-frame 0.3.0, relbench 3.0.1, torch_geometric 2.8.0.post1, macOS (CPU + MPS).
**İlk görüldüğü yer:** pilot duman testi, rel-f1/driver-top3 (`docs/week1_notes.md` §4a).

## 1. Özet

- **Kod hatası, deney düzeneği hatası değil.** Kök neden pytorch-frame'de: `na_strategy=None` iken
  `LinearEncoder` NaN girdiyi ağırlıkla çarpıyor, NaN'ı ancak *sonra* `nan_to_num` ile 0'lıyor. Geri
  yayılımda `NaN · 0 = NaN` → o sütunun ağırlık satırının gradyanı NaN olur.
- **Taşıyıcı:** RelBench `HeteroEncoder` sayısal sütunlar için `LinearEncoder`'ı `na_strategy`
  vermeden kullanıyor; bizim `backbones/model.py` RelBench'in birebir kopyası (legacy ile `diff` aynı).
- **Sonuç:** NaN içeren her sayısal sütunun ağırlık satırı, NaN'lı bir satır batch'e girdiği ilk adımda
  kalıcı olarak NaN olur. O andan sonra sütunun **tüm** satırları (dolu olanlar dahil) sıfır vektör
  üretir; sütun modelden sessizce düşer. Kayıp sonlu kalır, hata ya da uyarı çıkmaz.
- **Bizim kodumuzun payı:** pilot worker'ın eski ıraksama ölçütü bu NaN'ı "ıraksama" saydığı için tüm
  koşular yanlışlıkla ıraksamış göründü (giderildi). MPS float64 ayrı ve ortama özgü bir sorun.

## 2. Mekanizma

Kaynaklar `.venv/lib/python3.12/site-packages/` altında.

1. **Materialization:** torch_frame eksik sayısal değeri `TensorFrame` içinde `NaN` olarak bırakır (tasarım gereği).
2. **RelBench varsayılanı** (`relbench/modeling/nn.py:18-24`): `numerical → (LinearEncoder, {})`, yani `na_strategy=None`.
3. **`StypeEncoder.forward`** (`torch_frame/nn/encoder/stype_encoder.py`): `na_forward` hiçbir şey yapmaz
   (strateji yok) → `encode_forward` → `x = torch.nan_to_num(x, nan=0)`.
4. **`LinearEncoder.encode_forward`** (`stype_encoder.py:421-434`):
   `feat = (feat - mean) / std`, `x = einsum("ij,jk->ijk", feat, W) + b`. NaN hücre → `x[i, j, :]` NaN.
5. **Geri yayılım:** `nan_to_num`, NaN konumlarına 0 gradyan geçirir. Ama
   `∂L/∂W[j,k] = Σ_i feat[i,j] · g[i,j,k]` toplamında NaN satır `NaN · 0 = NaN` verir ve bütün
   `W[j,:]` satırı NaN olur. `bias` gradyanı sonlu kalır, çünkü içinde `feat` çarpanı yok.
6. **Optimizer:** Adam'ın `exp_avg` / `exp_avg_sq` değerleri NaN olur ve `W[j,:]` adımdan sonra NaN kalır.
   Bu geri dönüşsüzdür. rel-f1 ölçümünde `results` için `exp_avg` içinde 512 NaN var
   (4 sütun × 128 kanal). 128, torch_frame ResNet'in iç kanal sayısıdır
   (`_DEFAULT_TORCH_FRAME_MODEL_KWARGS`); pilotun `channels` değeri değildir.
7. **Sonraki ileri geçişler:** `W[j]` NaN olduğu için sütunun her satırı NaN üretir, `nan_to_num`
   sonrası bias dahil hepsi 0 olur. Sütun j artık hiçbir satır için bilgi taşımaz.

**Belgelenen ile gerçekleşen davranış:** pytorch-frame belgesi `na_strategy=None` için "NaN kategorisine
öğrenilmeyen sıfır embedding" der. Bu davranış yalnızca **ilk** ileri geçişte geçerli. İlk optimizer
adımından sonra sıfır embedding NaN hücrelerle sınırlı kalmaz, sütunun tamamına yayılır.

**Neden tüm modele yayılmıyor:** kodda (legacy dahil) gradyan kırpma yok ve Adam eleman bazında
çalışıyor; diğer parametrelerin gradyanı sonlu. **Uyarı (sentetik testle doğrulandı):**
`clip_grad_norm_` eklenirse toplam norm NaN olur, kırpma katsayısı da NaN olur ve **tüm** parametreler
NaN'a döner; kayıp da NaN olur. Yani ileride kırpma eklemek bu sessiz hatayı görünür bir çöküşe çevirir.

**Diğer stype'lar (kaynak okuması):**
- `categorical`: NaN → `-1` → `padding_idx=0`. Güvenli, tasarıma uygun.
- `timestamp`: NaT → `-1`. `TimestampEncoder` bunu maskelemez, yıl/ay değeri gibi kodlar. NaN oluşmaz
  ama kodlama sessizce anlamsızlaşır. rel-f1'de NaT yok; diğer veri setlerinde kontrol edilmedi.
- `embedding` (metin): rel-f1'de eksik değer yok.

## 3. Gerçek veriyle doğrulama (rel-f1, CPU)

NaN içeren sayısal sütunlar. Diğer 7 tablonun sayısal sütunlarında NaN yok.

| Tablo.sütun | NaN | Oran |
|---|---|---|
| results.fastestLap | 18 222 / 20 323 | %89.7 |
| results.rank | 18 222 | %89.7 |
| results.milliseconds | 15 954 | %78.5 |
| results.position | 9 914 | %48.8 |
| results.number | 6 | %0.03 |
| circuits.alt | 3 / 77 | %3.9 |

driver-top3, bs=512, lr=0.005, L=2, fanout 16:
- Adım 0'dan itibaren `encoder.encoders.results.encoder.encoder_dict.numerical.weight` içinde
  **fastestLap, milliseconds, position, rank** satırları NaN. Kayıp sonlu (0.91 → 0.52 → 0.45).
- Bu dört sütunun çıktısı **tamamen sıfır**, dolu satırlar dahil. Örneğin bir batch'te `position`
  sütununun 7 044 satırından 3 714'ü dolu olduğu halde hepsi 0.
- Duman testi günlükleri (`results/_smoke/rel-f1/driver-top3`): tamamlanan 11 koşunun hepsinde aynı
  parametre için `nonfinite_grads` olayı kayıtlı.
- Sentetik minimal örnek (2 sütun, tek NaN hücre) aynı davranışı veriyor: bkz. §9.

## 4. Tetiklenme senaryoları

**Gerekli koşullar (üçü birlikte):** (a) `numerical` stype'lı bir sütunda en az bir NaN olmalı;
(b) bu NaN'lı satırlardan biri örneklenen alt grafa girmeli; (c) o tablonun encoder'ı gradyan almalı,
yani tablo alıcı alanda (receptive field) bulunmalı. Üçü sağlandığında sütun **o optimizer adımında**
ölür. Yüksek NaN oranlı sütunlarda bu pratikte her zaman ilk adımdır.

**Tetiklenmeyi etkilemeyenler:** lr, optimizer türü (Adam ve SGD ikisinde de NaN·x), kanal sayısı,
aggr, temporal strategy (duman testinde `uniform` ve `last` ikisinde de görüldü), cihaz. CPU ve MPS
ölçüldü; CUDA/ROCm IEEE aritmetiği gereği aynı davranmalı, doğrulanmadı.

**Etkileyenler:**

| Görev | L | fanout | batch/epoch | Ölen sütunlar (batch'e girdiği batch sayısı) |
|---|---|---|---|---|
| driver-top3 | 2 | 16 / 128 | 3 | fastestLap, milliseconds, position, rank (3/3) |
| driver-top3 | 3 | 16 | 3 | + number (1/3) |
| driver-dnf | 2 | 16 / 128 | 23 | 4 sütun (23/23) + number (17–18/23) |
| driver-dnf | 3 | 16 | 23 | 5 sütun (23/23) |
| driver-position | 2 | 16 / 128 | 15 | 4 sütun (15/15) + number (11–13/15) |
| driver-position | 3 | 16 | 15 | 5 sütun (15/15) |

- **Görev ve zaman penceresi:** driver-top3'te L=2 iken `number` NaN'ları örneklenmiyor;
  driver-dnf ve driver-position'da örnekleniyor.
- **Derinlik / fanout:** derinlik arttıkça ölen sütun kümesi genişliyor.
- **circuits.alt** L=3'te bile hiçbir batch'e girmedi. Bu yüzden rel-f1 görevlerinde gizli (latent)
  kalıyor. Nedeni doğrulanmadı; olasılıkla NaN'lı üç devre ilgili zaman penceresinde örneklenmiyor.
- **Seed ve batch sırası:** seyrek NaN'lı bir sütunun (`number`, 6 satır) hangi adımda öleceği seed'e
  bağlı. Seed'ler arasında modelin kullandığı girdi kümesi farklılaşıyor.
- **Alıcı alanı değiştiren müdahaleler** (shortcut/rewiring, atomic route, fanout/L sweep) hangi
  sütunların öleceğini değiştirir. Bu, varyantlar arasında gizli bir confound oluşturabilir (çıkarım).

**Diğer veri setleri:** HF'deki parquet footer null sayılarından okundu, veri indirilmedi.
stype ataması doğrulanmadı; pkey/fkey sütunları özellik değildir.
- **rel-trial:** `outcome_analyses` (param_value %32, dispersion_value %81, p_value %18, ci_* %29–37),
  `reported_event_totals` (subjects_affected/at_risk %16), `studies` (number_of_arms %24,
  number_of_groups %86, enrollment <%0.5). **Tetiklenmesi beklenir.**
- **rel-avito:** `SearchStream.HistCTR` %51 (`IsClick` %53, görevle ilişkili/gizli olabilir),
  `AdsInfo.Price` <%0.5. **Tetiklenmesi beklenir.**
- **rel-hm:** `customer` FN %65, Active %66, age %1. FN ve Active ikili oldukları için `categorical`
  önerilebilir; o durumda güvenliler. `age` büyük olasılıkla tetikler.
- **rel-amazon:** sayısal fiziksel sütunlarda NULL yok, büyük olasılıkla tetiklenmez.
- **rel-stack:** NULL'lar yalnızca FK sütunlarında (comments/postHistory.UserId, postLinks.PostId /
  RelatedPostId, posts.OwnerUserId / ParentId, `votes.UserId` %100). Bu hatayla ilgisi yok;
  **nullable-FK hatasıyla** (`week1_notes.md` §3) ilgili. `votes.UserId`'nin tamamen NULL olması o
  hata için yeni bilgi.

## 5. Etki

- rel-f1 `results` tablosunun 10 sayısal sütunundan driver-top3'te 4'ü, driver-dnf ve driver-position'da
  5'i ilk adımdan itibaren yok sayılıyor.
- Kaybolan sütunlar görev açısından en anlamlı olanlar. `position` ya da `milliseconds` alanının NaN
  olması sürücünün yarışı bitirmediği (sınıflandırılmadığı) anlamına gelir; bu, driver-dnf için doğrudan
  geçmiş-DNF sinyalidir. Temporal sampler yalnızca seed_time öncesindeki satırları verdiği için bu sinyal
  sızıntı değil, meşrudur. Belgelenen davranış (NaN hücre → 0, dolu hücre → öğrenilmiş değer) eksiklik
  bilgisini korurdu. Hata hem değeri hem eksiklik göstergesini siliyor.
- **Ölçülmedi:** AUROC/MAE'ye nicel etki. Bunun için düzeltilmiş encoder'la aynı seed'lerde karşılaştırma
  gerekir; planlama işi.
- **Legacy:** `model.py` birebir aynı, kırpma yok, relbench 3.0.1 → legacy V0–V5 rel-f1 koşularında da
  aynı sütunların ölü olması beklenir. Windows/ROCm makinesindeki pytorch-frame sürümü kayıtlı değil
  (`legacy/results/env_setup.md` önce yanlış paketi, "torch_frame 1.7.5"i, gösteriyor).
  **Olasılığı yüksek, doğrulanmadı.** Hata varyantların hepsine ortak olduğu için H1 reddini büyük
  olasılıkla değiştirmez. Ama mutlak skorları etkiler; alıcı alanı değişen varyantlarda ölü sütun kümesi
  de farklılaşmış olabilir.
- **RelBench yayınlanmış GNN baseline'ları** aynı varsayılan encoder'la üretildi; muhtemelen onlar da bu
  davranışı içeriyor. Düzeltme yapmak RelBench referansından sapmak demek ve Karar D1 ("RelBench'ten
  birebir kopya") ile gerilim yaratır.

## 6. Sınıflandırma — kod hatası mı, deney düzeneği mi?

| Katman | Tür | Kaynak | Durum |
|---|---|---|---|
| `NaN·0` gradyanı → sütunun sessizce ölmesi | **Kod hatası (kütüphane)** | pytorch-frame 0.3.0; upstream `master`'da kod aynı (2026-10-29), bilinen issue bulunamadı | açık |
| Sayısal encoder'ın `na_strategy` olmadan kullanılması | Kütüphane varsayılanı | RelBench `HeteroEncoder` → bizim `model.py` (birebir kopya) | açık, karar gerekiyor |
| Tüm koşuların "ıraksadı" sayılması | **Kod hatası (bizim)** | pilot worker'ın eski ölçütü: toplam grad normu NaN | giderildi (ölçüt artık sonlu olmayan *kayıp*) |
| Hangi sütunun ne zaman öldüğü | Deney düzeneğine bağlı | görev, L, fanout, seed, sampler | — |
| MPS float64 | Ortam (geliştirme makinesi) | `drivers.y` float64: görev hedefi int64, transform float64'e çeviriyor; MPS float64 desteklemiyor | worker'da yalnızca MPS'te float32'ye çevriliyor |

## 7. Yan bulgular

- Worker'ın kaydettiği `grad_norm`, NaN'lı parametreleri hesaba katmıyor; değer kısmi bir normdur
  (yalnızca ölçüm, eğitimi etkilemez).
- `nonfinite_grads` olayı yalnızca parametre adını kaydediyor; **hangi sütunların** öldüğünü kaydetmiyor.
- `progress.md` 2026-10-28 (2) kaydı "düzeltilmiş hâliyle duman testi yeniden koşulmadı" diyor; günlükler
  bunu düzeltiyor:
  - `pilot_worker.py` son kez 19:52:11'de değişti ve oturum da 19:52:11'de başladı.
  - 12 koşudan 11'i `done`, `diverged=false`.
  - Son koşu (`b5_temporal/templast/seed2`) `make_graph` aşamasında kesildi; `state.json` hâlâ `running`.
  - Sonuç: düzeltilmiş ölçüt koştu ama duman testi tamamlanmadı. Koşu sırasında git çalışma ağacı da
    kirliydi.

## 8. Planlamaya taşınacak açık sorular (çözüm değil)

1. Düzeltilecek mi? Düzeltilecekse nerede: `na_strategy` (MEAN/ZEROS), NaN'ı encode öncesi maskelemek,
   ayrı bir eksiklik-göstergesi sütunu? Baseline'ın RelBench'ten sapması nasıl raporlanacak (Karar D1)?
2. Nicel etki: hatalı ve düzeltilmiş encoder, rel-f1'in 3 görevinde ve aynı seed'lerde karşılaştırılmalı.
3. Ön-kayıtlı pilot protokolü (`docs/pilot_protocol.md`) hangi encoder'la koşulacak? Seçim hatalı
   encoder'la yapılırsa sonra düzeltmek seçilen hiperparametreleri geçersiz kılar mı?
4. Legacy dondurulmuş arşiv (yeniden koşulmaz). Bu bulgu yalnızca not olarak mı eklenecek?
5. Upstream'e (pytorch-frame, RelBench) issue açılacak mı?
6. Diğer veri setlerinde stype ataması ve NaT varlığı gerçek veriyle doğrulanmalı.
7. Gradyan kırpma ileride eklenecekse bu hata önce çözülmeli (§2 uyarısı).

## 9. Minimal yeniden üretim

```python
import torch, torch_frame
from torch_frame.nn import LinearEncoder
from torch_frame.data.stats import StatType
enc = LinearEncoder(out_channels=4, stype=torch_frame.numerical,
                    stats_list=[{StatType.MEAN: 0.0, StatType.STD: 1.0}] * 2)
x = torch.tensor([[1.0, 2.0], [float("nan"), 3.0], [0.5, 1.0]])   # sütun 0'da tek NaN
enc(x).sum().backward()
print(torch.isfinite(enc.weight.grad).all(1))   # tensor([False, True])
```

rel-f1 üzerinde: graf kurulup `Model` ile bir Adam adımı atıldıktan sonra
`~torch.isfinite(model.encoder.encoders["results"].encoder.encoder_dict["numerical"].weight).any(1)`
ifadesi fastestLap, milliseconds, position ve rank satırları için `True` döner.
