# Büyük tahmin dosyaları — özet (git'e commitlenmedi)

Faz 6 (2026-09-03/04) çoklu-veri-seti koşusunda üretilen, veri seti boyutu
nedeniyle git'e commitlenmesi pratik olmayan (~2.2-2.7 MB × 10 dosya, ~25 MB
toplam) per-seed tahmin CSV'leri. `.gitignore`'a eklendi, disk üzerinde
`results/_preds/` altında duruyor — silinmedi, yalnızca versiyon kontrolü
dışında.

Her dosya, o (veri seti, görev, seed) üçlüsü için test setindeki her satırın
`(entity_id, timestamp, prediction)` üçlüsünü içerir — `run_baseline.py`'nin
eğitim sonrası test tahminlerinin ham çıktısı.

| Dosya | Satır sayısı | Boyut | Sütunlar |
|---|---|---|---|
| rel-hm__user-churn__seed1.csv | 74,576 | 2,202,121 B | customer_id, timestamp, churn |
| rel-hm__user-churn__seed2.csv | 74,576 | 2,202,436 B | customer_id, timestamp, churn |
| rel-hm__user-churn__seed3.csv | 74,576 | 2,202,613 B | customer_id, timestamp, churn |
| rel-hm__user-churn__seed4.csv | 74,576 | 2,203,720 B | customer_id, timestamp, churn |
| rel-hm__user-churn__seed5.csv | 74,576 | 2,202,759 B | customer_id, timestamp, churn |
| rel-stack__user-engagement__seed1.csv | 88,138 | 2,726,234 B | id, timestamp, contribution |
| rel-stack__user-engagement__seed2.csv | 88,138 | 2,709,182 B | id, timestamp, contribution |
| rel-stack__user-engagement__seed3.csv | 88,138 | 2,694,607 B | id, timestamp, contribution |
| rel-stack__user-engagement__seed4.csv | 88,138 | 2,724,472 B | id, timestamp, contribution |
| rel-stack__user-engagement__seed5.csv | 88,138 | 2,703,044 B | id, timestamp, contribution |

Bu dosyaların özetlediği toplu metrikler (AUROC ortalama±std, eğitim süresi
vb.) zaten `results/multi_dataset.json` ve `results/multi_dataset_table.md`
içinde tam olarak commitlendi — bu dosyalar yalnızca ham/satır-satır tahmin
verisidir, gerekirse aşağıdaki komutla yeniden üretilebilir:

```
python run_single_seed.py --seed <1-5>
```
(`RDL_DATASET`/`RDL_TASK` env değişkenleriyle ilgili veri setine yönlendirilerek,
bkz. `run_multi_dataset.py`'deki `env_for`).

rel-f1 (küçük, 74K düğüm) ve rel-trial (küçük tahmin dosyaları, ~24 KB) için
tahmin dosyaları küçük olduğundan doğrudan commitlendi, bu özete dahil değil.
