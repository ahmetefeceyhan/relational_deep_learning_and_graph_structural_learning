# Skorlama hattı profili (Hafta 2)

k=3, m=250, anchor sayıları [10, 100, 1000], aşama bütçesi 20 dk, iş zaman aşımı 180 dk.

## rel-trial / semantic_topm — durum: `stopped_at_1000_anchors`

Satır: 5.434.924 · düğüm: 5.434.924 · yönlü kenar: 15.335.102

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 6.9 sn | 4.71 |  |  |
| trim_text |  | 17.5 sn | 3.85 |  |  |
| materialize |  | 7.0 dk | 7.14 |  |  |
| homogeneous_graph |  | 0.4 sn | 6.85 |  |  |
| typed_adjacency |  | 10.4 sn | 8.39 |  |  |
| embeddings |  | 6.1 dk | 11.78 |  |  |
| khop_candidates | 10 | 0.3 sn | 9.51 |  |  |
| edge_objects | 10 | 0.1 sn | 9.51 | 36.448 |  |
| type_correlations | 10 | 1.8 sn | 9.57 |  |  |
| cosine | 10 | 0.3 sn | 9.57 | 36.448 |  |
| corr_score | 10 | 0.0 sn | 9.57 | 36.448 |  |
| topm | 10 | 0.0 sn | 9.58 |  |  |
| khop_candidates | 100 | 19.6 sn | 11.59 |  |  |
| edge_objects | 100 | 7.2 sn | 11.59 | 1.178.506 |  |
| type_correlations | 100 | 2.0 sn | 11.53 |  |  |
| cosine | 100 | 8.7 sn | 11.48 | 1.178.506 |  |
| corr_score | 100 | 0.4 sn | 11.29 | 1.178.506 |  |
| topm | 100 | 0.6 sn | 11.43 |  |  |
| khop_candidates | 1000 | 6.0 dk | 11.62 |  |  |
| edge_objects | 1000 | 4.3 dk | 5.93 | 11.909.144 |  |
| type_correlations | 1000 | 9.9 dk | 14.79 |  |  |
| cosine | 1000 | 90.9 sn | 3.75 | 11.909.144 |  |
| corr_score | 1000 | 20.0 dk | 3.92 | 11.909.144 | ⛔ StageBudgetExceeded (corr_pairs 57.344/11.909.144; tahmini toplam 69.4 sa) |

- 10 anchor: 36.448 aday

- 100 anchor: 1.178.506 aday

- Durdu: corr_score/corr_pairs: 1203 sn bütçe aşıldı (57344/11909144); tahmini toplam 249781 sn

## rel-trial / er_topm — durum: `stopped_at_10_anchors`

Satır: 5.434.924 · düğüm: 5.434.924 · yönlü kenar: 15.335.102

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 8.4 sn | 4.51 |  |  |
| trim_text |  | 18.2 sn | 3.82 |  |  |
| homogeneous_graph |  | 0.3 sn | 1.87 |  |  |
| typed_adjacency |  | 10.9 sn | 4.04 |  |  |
| er_lcc |  | 2.7 sn | 4.69 |  |  |
| er_laplacian |  | 1.3 sn | 5.15 |  |  |
| er_factorize |  | 91.4 dk | 10.99 |  |  |
| khop_candidates | 10 | 0.0 sn | 8.77 |  |  |
| edge_objects | 10 | 0.0 sn | 8.77 | 36.448 |  |
| er_score | 10 | 72.9 dk | 8.95 | 36.448 | ⛔ StageBudgetExceeded (er_pairs 4.096/36.448; tahmini toplam 10.8 sa) |

- Durdu: er_score/er_pairs: 4372 sn bütçe aşıldı (4096/36448); tahmini toplam 38902 sn

## rel-hm / semantic_topm — durum: `job_crash`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 10.9 sn | 3.36 |  |  |
| trim_text |  | 4.1 sn | 2.97 |  |  |
| materialize |  | 7.0 dk | 7.92 |  |  |
| homogeneous_graph |  | 1.2 sn | 6.97 |  |  |
| typed_adjacency |  | 49.9 sn | 11.33 |  |  |
| embeddings |  | 4.5 dk | 11.61 |  | ⛔ RuntimeError |
| — | | | | | ⛔ job_crash: aşamalar arasında kesildi |

## rel-hm / er_topm — durum: `job_timeout`

Satır: 16.664.809 · düğüm: 16.664.809 · yönlü kenar: 60.749.148

| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |
|---|---|---|---|---|---|
| load_db |  | 3.5 sn | 2.59 |  |  |
| trim_text |  | 3.7 sn | 2.59 |  |  |
| homogeneous_graph |  | 1.0 sn | 2.95 |  |  |
| typed_adjacency |  | 41.2 sn | 11.88 |  |  |
| er_lcc |  | 13.8 sn | 11.91 |  |  |
| er_laplacian |  | 6.5 sn | 11.64 |  |  |
| er_factorize |  | ≥0.0 sn | 0.00 | | ⛔ kapanmadı (job_timeout) |

