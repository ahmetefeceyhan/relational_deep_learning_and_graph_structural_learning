# ER tanı deneyi — birleşik sonuç

Protokol §4 birleşik kuralı: yalnızca k=2 ve k=3'te ve bütün ölçülen veri setlerinde aynı yönde çıkan sonuç 'tutarlı' sayılır.

Ölçülen veri setleri: rel-f1, rel-stack.

| Veri seti | k | M1 R≈derece | Görev | Karar (R) | Karar (ΔR_tot) | M3 S3 yeterli |
|---|---|---|---|---|---|---|
| rel-f1 | 2 | evet | driver-top3 | ayırt edilemez | ayırt edilemez | False |
| rel-f1 | 2 | evet | driver-dnf | ayırt edilemez | ayırt edilemez | False |
| rel-f1 | 2 | evet | driver-position | ayırt edilemez | ayırt edilemez | False |
| rel-f1 | 3 | evet | driver-top3 | ayırt edilemez | ayırt edilemez | False |
| rel-f1 | 3 | evet | driver-dnf | yüksek ER daha alakasız | yüksek ER daha alakasız | False |
| rel-f1 | 3 | evet | driver-position | ayırt edilemez | ayırt edilemez | False |
| rel-stack | 2 | hayır | user-engagement | ayırt edilemez | ayırt edilemez | False |
| rel-stack | 2 | hayır | user-badge | ayırt edilemez | ayırt edilemez | False |
| rel-stack | 3 | hayır | user-engagement | ayırt edilemez | ayırt edilemez | False |
| rel-stack | 3 | hayır | user-badge | ayırt edilemez | ayırt edilemez | False |

Ölçüt başına görülen kararlar: R: ['ayırt edilemez', 'yüksek ER daha alakasız']; dRtot_nc: ['ayırt edilemez', 'yüksek ER daha alakasız']

Birleşik kural (§4) bu tabloya elle uygulanır ve sonucu progress.md'ye yazılır.
