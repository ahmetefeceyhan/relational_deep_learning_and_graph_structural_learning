# Pilot özeti (tüm görevler)

_Otomatik üretildi: 2026-12-14T22:04:16+03:00_

| Veri seti | Görev | Durum | Bloklar (seçilen / durum) | Güncelleme | Rapor |
|---|---|---|---|---|---|
| rel-f1 | driver-dnf | tamamlandı | b1_bs_lr: `{'batch_size': 256, 'lr': 0.005, 'epochs': 13}`<br>b2_fanout: `{'num_neighbors': 64}`<br>b3_channels: `{'channels': 128}`<br>b4_aggr: `{'aggr': 'sum'}`<br>b5_temporal: `{'temporal_strategy': 'last'}` | 2026-12-12T19:30:29+03:00 | [report](rel-f1/driver-dnf/report.md) |
| rel-f1 | driver-position | tamamlandı | b1_bs_lr: `{'batch_size': 256, 'lr': 0.0005, 'epochs': 18}`<br>b2_fanout: `{'num_neighbors': 64}`<br>b3_channels: `{'channels': 128}`<br>b4_aggr: `{'aggr': 'mean'}`<br>b5_temporal: `{'temporal_strategy': 'uniform'}` | 2026-12-12T19:30:51+03:00 | [report](rel-f1/driver-position/report.md) |
| rel-f1 | driver-top3 | tamamlandı | b1_bs_lr: `{'batch_size': 128, 'lr': 0.001, 'epochs': 3}`<br>b2_fanout: `{'num_neighbors': 64}`<br>b3_channels: `{'channels': 128}`<br>b4_aggr: `{'aggr': 'mean'}`<br>b5_temporal: `{'temporal_strategy': 'last'}` | 2026-12-12T19:30:06+03:00 | [report](rel-f1/driver-top3/report.md) |
| rel-trial | study-adverse | tamamlandı | b1_temporal: `{'temporal_strategy': 'last'}`<br>b2_bs_lr: `{'batch_size': 512, 'lr': 0.005, 'epochs': 49}`<br>b3_fanout: `{'num_neighbors': 64}`<br>b4_channels: `{'channels': 128}`<br>b5_aggr: `{'aggr': 'mean'}` | 2026-12-14T22:04:10+03:00 | [report](rel-trial/study-adverse/report.md) |
| rel-trial | study-outcome | tamamlandı | b1_temporal: `{'temporal_strategy': 'uniform'}`<br>b2_bs_lr: `{'batch_size': 1024, 'lr': 0.001, 'epochs': 8}`<br>b3_fanout: `{'num_neighbors': 32}`<br>b4_channels: `{'channels': 64}`<br>b5_aggr: `{'aggr': 'mean'}` | 2026-12-12T19:31:13+03:00 | [report](rel-trial/study-outcome/report.md) |
