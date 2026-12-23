# Bellek açısından verimli ileri geçiş (2026-12-17)

Kod: `src/rewiring/backbones/memory_efficient.py` · test: `tests/test_memory_efficient.py` ·
açma: `configs/stage_b/rel-f1.yaml` → `memory`.

## Sorun

Windows kartı (RX 9060 XT) 8 GB. Aşama B'de kenar eklenen kolların train batch'i ~250K düğüm, ~300K kenar. A100'de
ölçülen tepe ayrılan bellek 7,9 GB. 8 GB kartta taşan kısım Windows'un paylaşılan GPU belleğine (sistem RAM'i) gidiyor,
17 GB RAM'li makine kilitleniyordu (`windows_stage_b_v0_report.md`: 7,2 GB GPU + 8,1 GB paylaşılan, boş RAM ~1 GB).

## Çözüm: aynı hesap, daha az bellek

Hiperparametre, sampler, batch, adım sayısı ve model değişmez. İki uygulama değişikliği:

1. **Katman kırpma.** HeteroGraphSAGE'te düğüm başına işlemler (SAGEConv kök terimi, `LayerNorm(mode="node")`, ReLU)
   satır bağımsızdır. Tahmin yalnızca tohumlardan okunduğu için son katman yalnızca tohumlar, önceki katman yalnızca
   tohumlara kenar gönderen düğümler için hesaplanır. Kırpılan satırlar kayba katkı vermez, gradyanları sıfırdır.
   Head'deki BatchNorm zaten yalnızca tohumları görür.
2. **Encoder checkpoint'i.** torch_frame ResNet encoder aktivasyonları saklanmaz, backward'da yeniden hesaplanır.
   Dropout (p=0.2) maskesi aynı kalsın diye RNG durumu saklanıp geri yüklenir (cihaz RNG'si dahil).

## Düzeltme (2026-12-23, bu kodla üretilmiş sonuç yokken)

Kırpma, batch'te hiç kenarı olmayan bir kenar tipinde (ör. o batch'te seçilmemiş eklenen kenar tipi) kaynak tipi
düşürüyor, böylece o tipin SAGEConv kök terimi hesaba girmiyordu; çıktı `Model.forward`'dan farklıydı. Artık kaynak tip
boş satır kümesiyle kalıyor. Test: `test_edge_type_without_edges_keeps_root_term` (eski kodda başarısız). Depodaki 115
Aşama B sonucunun hiçbiri bu yolla koşulmadı (`meta.stage_b_config.memory` yok).

## Doğrulama

- CPU, sentetik graf, eklenen kenarlı ve kenarsız, 2 ve 3 katman (`tests/test_memory_efficient.py`, 14 test):
  ileri geçiş çıktısı **birebir** aynı. Gradyanlar checkpoint'te birebir. Kırpmada ağırlık gradyanlarının 5/202'sinde
  float32 yuvarlaması kadar fark var (en çok 9e-8 bağıl): satırlar üzerindeki toplam daha kısa dizi üzerinden
  alınıyor. GPU'da scatter'ın kendisi zaten deterministik değil, bu fark onun altında. Geçiş sonrası RNG akışı aynı.
- GPU varsa aynı testler GPU'da da koşar (Windows ön kontrolü); dropout maskesi yanlış geri yüklenseydi gradyanlar
  toleransın çok üstünde ayrışırdı.

## Ölçüm (gerçek rel-f1 batch'i, driver-position seed 1 ilk train batch'i, CPU)

Backward için saklanan tensör belleği (GB):

| kol | düğüm / kenar | önce | kırpma | checkpoint | ikisi |
|---|---|---|---|---|---|
| rest+joint | 253K / 298K | 7,86 | 6,60 | 1,50 | **0,24** |
| full | 29K / 61K | 0,96 | 0,83 | 0,21 | 0,08 |

"Önce" sütunu A100'deki 7,9 GB tepeyle tutuyor. Checkpoint'li backward'da bir tablonun encoder'ı geçici olarak yeniden
hesaplanır. En büyüğü `results` (83K satır, 2,8 GB), yani tepe ~3,5–4,5 GB bekleniyor. İlk Windows koşusunun
`gpu_peak` değeriyle doğrulanacak.

## Koruma

`gpu_mem_fraction: 0.85`: PyTorch ayırıcısı kartın %85'ini geçemez. Geçerse koşu OOM ile düşer, orkestra `BAŞARISIZ`
yazıp sonrakine geçer, makine paylaşılan belleğe taşıp donmaz.

## Analize etkisi

Hesap aynı olduğu için bu ayarla ve ayarsız koşulan sonuçlar (Windows seed 1–5 top3/dnf, Colab A100) aynı deneyin
parçasıdır. Sonuç JSON'unda `meta.stage_b_config.memory` hangi ayarla koşulduğunu kaydeder.
