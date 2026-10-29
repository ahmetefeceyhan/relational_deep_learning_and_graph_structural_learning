# Hafta 1 — Kod kurulumu, confound kontrolleri, rel-stack hatası

Durum: **kod legacy'den kopyalandı; hiçbir düzeltme/sabitleme yapılmadı.**

## 1. Kopyalananlar (legacy/experiments → rewiring)

| Kaynak | Hedef | Değişiklik |
|---|---|---|
| `temporal_sampler.py` | `src/rewiring/data/` | yok (birebir) |
| `text_embedder.py` | `src/rewiring/data/` | yok |
| `model.py` | `src/rewiring/backbones/` | yok |
| `device.py` | `src/rewiring/training/` | yok |
| `effective_resistance.py` | `src/rewiring/solvers/` | yok (hata yeri, bkz. §3) |
| `shortcut_injection.py` | `src/rewiring/rewiring/` | yalnızca import yolu (`rewiring.solvers.effective_resistance`) |
| `run_baseline.py` | `scripts/` | sabitler env/modül düzeyinden → `configs/baseline.yaml`; importlar paket yoluna çevrildi; eğitim/model mantığı aynı |

`pip install -e rewiring/` ile kurulur. `shortcut_scoring.py`, `anchor_utils.py`, `run_single_seed.py`,
`pause_control.py`, `run_multi_dataset.py` henüz taşınmadı (Hafta 1 kapsamı dışı).
`run_baseline.py` henüz **koşturulmadı** (taşıma sonrası doğrulama yapılmadı; yalnızca derleme + config okuma denendi).

## 2. Batch size / lr standardizasyonu — YAPILMADI

Hedef: bs=256 (küçük/orta) / 1024 (büyük), lr=1e-4, tüm baseline koşularında.
Şu an `configs/baseline.yaml` yalnızca **legacy değerlerini** taşır (lr=0.005, bs=512); değerler
koddan değil yalnızca config'ten okunur. **Gelecek iş:** değerleri sabitlemek, optimizer-adım
bütçesinin (adım = ⌈N_train / bs⌉ × epoch, `max_steps_per_epoch` tavanı dahil) varyantlar arası eşit
olduğunu doğrulamak ve bunu koşudan önce `docs/`'a ön-kayıt olarak yazmak.

## 3. rel-stack nullable-FK hatası — YALNIZCA TANIM

**Belirti (legacy `kapanis.md` §4):** rel-stack V4 koşusu
`ValueError: cannot convert to 'int64'-dtype NumPy array with missing values` ile düştü.
V0 baseline rel-stack'te sorunsuz koştu (0.9061 ± 0.0006).

**Şüpheli satırlar (aynı desen, iki yerde):**
- `src/rewiring/solvers/effective_resistance.py:77` — `build_homogeneous_graph`:
  `table.df[fkey_col].to_numpy(dtype=np.int64)`
- `src/rewiring/rewiring/shortcut_injection.py:95` — `build_typed_adjacency`: aynı çağrı.

Legacy kapanış raporu yalnızca ikincisini anıyordu; ilki de aynı hatayı taşıyor ve graf kurulumunda
daha önce tetiklenir (shortcut_injection ER grafını da kullanır).

**Mekanizma:** RelBench'te boş (NULL) bir foreign key, pandas'ta nullable `Int64` veya `float64`+`NaN`
olarak durur. rel-f1'in tüm FK'ları doludur, bu yüzden hata hiç görülmedi. V0 yolu bu fonksiyonlara
girmez (PyG `make_pkey_fkey_graph` NULL'ları kendi işler), bu yüzden baseline etkilenmedi.

**Küçük deneyle doğrulananlar (pandas, rel-stack verisi olmadan):**
- `Int64` + `<NA>` → birebir aynı `ValueError` mesajı.
- `float64` + `NaN` → hata **vermez**, `RuntimeWarning: invalid value encountered in cast` ile
  `NaN`'ı sessizce çöp (çok büyük negatif) int'e çevirir → `parent_offset + çöp` ile **yanlış/aralık
  dışı düğüm id'si**. Yani FK sütununun dtype'ına bağlı olarak hata ya gürültülü ya **sessiz
  bozulma**dır; düzeltme ikisini de kapsamalı.

**Doğrulanmayan:** hatanın rel-stack'te hangi tablo/sütunda çıktığı, kaç satırın NULL FK taşıdığı
ve gerçek dtype'ı — rel-stack verisiyle yeniden üretilmedi.

**Açık tasarım sorusu (düzeltme aşamasında karara bağlanacak):** NULL FK'lı satırlar için kenar
atlanmalı mı (PyG'nin davranışıyla tutarlı olan budur), yoksa başka bir temsil mi gerekir?

## 4. Pilot duman testinde bulunanlar (2026-10-28) — ÇÖZÜLMEDİ

**(a) NaN gradyan — `results` sayısal encoder'ı.** rel-f1/driver-top3'te ilk adımda
`encoder.encoders.results.encoder.encoder_dict.numerical.weight` gradyanı NaN (CPU ve MPS'te
aynı; cihaza özgü değil). Mekanizma: RelBench `HeteroEncoder` sayısal sütunlar için
`torch_frame.nn.LinearEncoder`'ı `na_strategy=None` ile kullanıyor; torch_frame
`stype_encoder.py:171` ileri yönde `torch.nan_to_num(x, nan=0)` uyguluyor → çıktı ve kayıp sonlu,
ama ağırlık gradyanı NaN·0 = NaN. Adam ilk adımda bu ağırlıkları NaN yapar; sonrasında o tablonun
sayısal sütunları (nan_to_num sayesinde) sessizce sıfır katkı verir. **Muhtemelen legacy V0 dahil
tüm koşularda yaşandı; doğrulanmadı.** Pilot worker'da ıraksama artık yalnızca sonlu olmayan
KAYIP ile tanımlanıyor, NaN-gradyanlı parametreler `nonfinite_grads` olayı olarak kaydediliyor
(ilk duman testinde gradyan normu NaN olduğu için tüm koşular yanlışlıkla "ıraksadı" sayılmıştı).
Karar bekleyen: düzeltilecek mi (ör. `na_strategy`), düzeltilirse baseline RelBench'ten sapar.
Ayrıntılı kök neden analizi (2026-10-29): `docs/bug_nan_gradient.md`. Not: yalnızca weight değil,
NaN'lı her sütunun ağırlık satırı kalıcı olarak NaN oluyor ve sütun tamamen düşüyor.

**(b) MPS float64.** Batch'te float64 tensör var; MPS desteklemiyor. Worker'da yalnızca MPS'te
float32'ye çevriliyor (ROCm/CUDA davranışı değişmedi).
