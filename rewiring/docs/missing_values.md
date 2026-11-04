# Eksik değer yöntemi: medyan/mod doldurma + eksiklik göstergesi

**Karar:** 2026-11-04, danışman yanıtı üzerine. Hata tanısı: `bug_nan_gradient.md`.
**Kod:** `src/rewiring/data/missing.py`. **Config:** `data.missing.strategy`.

Danışmanın tarifi: null'ı doğal işleyemeyen modellerde sayısalda medyan, kategorikte mod ile doldurma
ve eksiklik göstergesi; doldurma değerleri global veriden hesaplanmaz. GNN encoder'ımız bu sınıfta.
Tarif ağaç modelleri için geçerli değildir: ileride LightGBM/XGBoost baseline'ı eklenirse ona
doldurulmamış veri verilmelidir.

## Uygulanan kurallar

| Kural | Neden |
|---|---|
| Doldurma değeri yalnızca `time_col < dataset.val_timestamp` satırlarından | rel-f1 `fastestLap` medyanı train'de 28, global 36 |
| `time_col`'u olmayan statik tablolarda tüm satırlar | Bu satırları dönemlere ayıracak bilgi yok (ör. `circuits.alt`) |
| Doldurulan sayısal sütunun mean/std'si gözlenmiş train değerlerinden | Doldurulmuş sütundan hesaplansa std büzülür: `fastestLap` 18,12 → 6,23 |
| Gösterge düz 0/1 (mean=0, std=1) | z-skorlansa `number__isna` (6/18469 satır) ≈55 olur |
| Train'de eksiği olmayan sütuna gösterge eklenmez, yalnızca doldurulur | Train'de sabit 0 olan göstergenin ağırlığı öğrenilemez |
| Train'de hiç gözlenen değeri olmayan sütun çıkarılır | Medyan tanımsız |
| Tüm sayısal sütunların mean/std'si train döneminden (eksiği olmayanlar dahil) | Danışmanın global veri uyarısıyla aynı sızıntı türü |
| Train'de sabit sayısal sütun çıkarılır, varsa göstergesi kalır | std=0 iken `std + 1e-6` bölmesi val/test'te 1e6 mertebesinde girdi üretir |
| ±inf eksik sayılır | torch_frame istatistikleri de böyle sayar |
| Görevin gizlediği sütunun göstergesi de gizlenir | Aksi halde gizli sütunun eksiklik örüntüsü sızar |
| Materialize cache'i plan parmak izine göre ayrı dizinde | `materialize` var olan dosyayı içeriğine bakmadan yükler |
| Sütun tipleri sabit seed'li örneklemeyle önerilir, tipler cache parmak izine girer | RelBench önerisi global RNG'ye bağlı; rel-f1'de 3 sütunun tipi seed'e göre değişiyor |
| Girdi `db` değiştirilmez | `shortcut_injection` ham değerleri okumaya devam eder |
| `model.py` değişmez | Karar D1; sapma veri katmanında kalır |

`relbench_default` stratejisi hatalı RelBench davranışını korur; yalnızca köprü koşuları (R0) içindir.

## Bilinen sınırlar (açık)

1. **Kategorik sözlükler global.** `get_db()`'nin tüm satırlarından (test_timestamp'e kadar) kuruluyor.
   Danışmanın uyardığı sızıntıyla aynı türde. Materialize aşamasına müdahale gerektirdiği için ayrı iş.
2. **rel-f1'de eksiklik büyük ölçüde döneme bağlı.** `fastestLap` ve `rank` 2004 öncesinde %100 boş.
   Train döneminde %98, val/test döneminde %5,4 eksik. Bu göstergeler DNF değil dönem bilgisi taşıyabilir
   ve train ile val/test arasında dağılım kayması yaratır. `position` boşluğu ile `statusId != 1` yalnızca
   %70 oranında çakışıyor; `bug_nan_gradient.md` §5'teki "NaN = DNF" yorumu bu kadar genellenemez.
3. **Kapsam dışı stype'lar.** `timestamp`, `embedding`, `text_embedded` ve `multicategorical` sütunlardaki
   eksikler doldurulmaz, `plan.uncovered` ile günlüğe yazılır. rel-f1'de böyle sütun yok; diğer veri setlerinde
   gerçek veriyle kontrol edilmedi.
4. **Canlanan sütunlar sızıntı açısından ilk kez sınanacak.** Ölü sütunlar şimdiye kadar sızıntıyı da
   gizlemiş olabilir. `legacy/tests` içindeki `test_no_leakage` henüz taşınmadı.
5. **Faz 2 L0 kapıları.** Değer ve göstergesi ayrı sütunlar. Kapı sütun başına mı, grup başına mı olacak
   kararı Hafta 5–6'ya kalıyor; `indicator_name()` eşlemeyi veriyor.
6. **Sonuçlara etkisi ölçülmedi.** Hatalı ve düzeltilmiş hattın AUROC/MAE karşılaştırması yapılmadı.
