# GEÇERSİZ SONUÇLAR — hatalı komşu örnekleyiciyle üretildi

**Bu klasördeki sonuçlar kullanılmaz.** Yalnızca kayıt için saklanır; değiştirilmez, yeniden koşulmaz.

- **Ne oldu?** `TemporalHeteroLoader` (`src/rewiring/data/temporal_sampler.py`) kenarları tohumdan dışarı doğru
  saklıyordu (frontier → yeni düğüm). Mesajlar tohuma doğru değil, tohumdan uzağa akıyordu.
  - Sonuç: 2 katmanlı modellerde 2. adımdaki düğümlerin bilgisi tohuma hiç ulaşmadı (rel-f1: races, constructors).
  - Bu klasördeki her GNN koşusu, ayarlanan adım sayısından bağımsız olarak fiilen 1 adımlık bir modeldi.
- **Ne zaman fark edildi?** 2026-11-27 (tanı); 2026-12-01 düzeltildi, commit `1c55e30`.
  - Ayrıntı ve PyG ile birebir eşitlik kontrolü: `results/diagnostic/sampler_fix/README.md`.
- **Neden saklanıyor?** Düzeltilmiş örnekleyiciyle aynı protokolün yeniden koşusu eski adla
  (`results/pilot/`, `results/v0/`, `results/_preds/rel-f1/`) yazılır; bu klasör karşılaştırma ve iz için durur.
  Aynı gün yapılan küçük kontrolde (V0 rel-f1/driver-top3, 3 seed) fark seed gürültüsü içindeydi
  (eski 0.8134 ± 0.0010, yeni 0.8080 ± 0.0154 test ROC-AUC); rewiring/shortcut deneylerinde ise hata sonucu doğrudan etkiler.
- **Yeniden adlandırma:** 2026-12-01, kullanıcı kararı. Eski yollar: `results/pilot/` → `results/pilot_failed_sampler/`,
  `results/v0/` → `results/v0_failed_sampler/`, `results/_preds/rel-f1/` → `results/_preds_failed_sampler/rel-f1/`.
  Bu tarihten önceki belgelerde (ör. `docs/windows_pilot_report.md`, `configs/rel-f1/*.yaml` yorumları, progress.md
  kayıtları) geçen `results/pilot/...` ve `results/v0/...` yolları bu klasörleri kastediyor.
