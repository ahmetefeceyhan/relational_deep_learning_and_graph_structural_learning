# Skorlama hattı profili (Hafta 2)

k=3, m=250, anchor sayıları [10, 100, 1000], aşama bütçesi 20 dk, iş zaman aşımı 180 dk.

⚠️ swap = aşama sırasında boş fiziksel RAM 0.5 GB altına indi; o aşamanın süresi diski de ölçer, algoritma maliyeti olarak okunmamalı.

## rel-hm / semantic_topm — durum: `stopped_at_10_anchors`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.9 sn | 3.07 |  |  |
| trim_text |  | 4.2 sn | 2.65 |  |  |
| materialize |  | 3.2 dk | 7.88 |  |  |
| homogeneous_graph |  | 1.5 sn | 7.61 |  |  |
| typed_adjacency |  | 45.7 sn | 10.07 |  | ⚠️ swap (boş fiziksel RAM en az 0.28 GB) |
| embeddings |  | 10.5 dk | 12.28 |  | ⚠️ swap (boş fiziksel RAM en az 0.18 GB) |
| khop_candidates | 10 | 2.2 sn | 10.68 |  |  |
| edge_objects | 10 | 0.5 sn | 10.74 | 438.164 |  |
| type_correlations | 10 | 55.5 sn | 11.69 |  | ⚠️ swap (boş fiziksel RAM en az 0.22 GB) |
| cosine | 10 | 24.2 sn | 11.23 | 438.164 | ⚠️ swap (boş fiziksel RAM en az 0.23 GB) |
| corr_score | 10 | 32.6 dk | 10.84 | 438.164 | ⛔ StageBudgetExceeded (corr_pairs 8.192/438.164; tahmini toplam 29.0 sa) ⚠️ swap (boş fiziksel RAM en az 0.23 GB) |

- Durdu: corr_score/corr_pairs: 1955 sn bütçe aşıldı (8192/438164); tahmini toplam 104567 sn

## rel-hm / er_topm — durum: `job_timeout`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.1 sn | 2.91 |  |  |
| trim_text |  | 3.8 sn | 2.57 |  |  |
| homogeneous_graph |  | 1.0 sn | 3.51 |  |  |
| typed_adjacency |  | 42.6 sn | 10.48 |  | ⚠️ swap (boş fiziksel RAM en az 0.28 GB) |
| er_lcc |  | 20.0 sn | 11.21 |  | ⚠️ swap (boş fiziksel RAM en az 0.33 GB) |
| er_laplacian |  | 6.8 sn | 11.04 |  | ⚠️ swap (boş fiziksel RAM en az 0.25 GB) |
| er_factorize |  | ≥3.0 sa | 7.70 | | ⛔ kapanmadı (job_timeout) |

