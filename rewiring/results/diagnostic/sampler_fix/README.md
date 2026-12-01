# Sampler yön düzeltmesi — kontrol (2026-12-01)

**Hata:** `TemporalHeteroLoader` kenarları frontier -> yeni düğüm saklıyordu; mesajlar tohumdan dışarı
akıyordu. 2 katmanlı modelde 2-hop düğümlerin (rel-f1'de races, constructors) bilgisi tohuma hiç
ulaşmıyordu. Düzeltme: CSC komşuluk; kenar yeni düğüm -> frontier (PyG NeighborLoader ile aynı).

## 1. PyG ile birebir eşitlik (asıl doğrulama)
Sentetik temporal heterojen graf (30 sürücü tohumu, 2 hop), gerçek PyG `NeighborLoader`
(torch_geometric 2.6.1 + pyg-lib 0.4.0, `external/Structural_Optimizer_RDL/.venv`) ile karşılaştırıldı;
düğümler ve kenarlar (batch, global src, global dst) düzeyinde:

| Ayar | Yeni sampler | Eski sampler |
|---|---|---|
| fanout `[-1,-1]`, uniform | tüm düğüm + kenar kümeleri EŞİT | `rev_f2p_raceId` 0/200, `f2p_raceId` 200/0 (ters) |
| fanout `[2,2]`, last (benzersiz zaman) | tüm düğüm + kenar kümeleri EŞİT | aynı ters yön |

PyG'siz regresyon testi: `tests/test_sampler_direction.py` (eski kodda 3/3 başarısız, yenide geçer).

## 2. V0 rel-f1/driver-top3, 3 seed (config: `configs/diagnostic/sampler_fix_{old,new}.yaml`)

| Sampler | seed 1 | seed 2 | seed 3 | test ROC-AUC ort ± std |
|---|---|---|---|---|
| eski | 0.8145 | 0.8135 | 0.8124 | 0.8134 ± 0.0010 |
| yeni | 0.8250 | 0.8040 | 0.7949 | 0.8080 ± 0.0154 |

Sayıların eşit çıkması beklenmez (yeni model 2-hop bilgisini görüyor, rastgele örnekleme de farklı).
Fark seed gürültüsü içinde; driver-top3'te sinyal sürücünün kendi satırlarında (Cheng & Luo, PyG: 0.822).
