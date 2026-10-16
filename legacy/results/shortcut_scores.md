# Shortcut Skorlama — Doğrulama (Task 2.2)

Black et al. (ICML 2023) Theorem 4.1: `ΔR_tot = n · B_uv² / (1 + R_uv)`. `R_uv` ve `B_uv²` aynı tek sparse çözümden hesaplanıyor (bkz. `EffectiveResistanceSolver.resistance_and_biharmonic_sq`, Task 2.1 altyapısı).

- Aday çift sayısı: **1107** (807 sürücü-merkezli BFS + 300 rastgele)
- Skor aralığı: [243.704578, 73580.562280], ortalama: 11765.040209, medyan: 12250.805066
- Sıfır/sonsuz skor var mı? HAYIR ✅ (min=243.705, tümü sonlu=True)

## Skor histogramı

```
[243.7046, 3910.5475) | ######################################## 274
[3910.5475, 7577.3903) | ################### 135
[7577.3903, 11244.2332) | ################# 120
[11244.2332, 14911.0761) | ######################## 170
[14911.0761, 18577.9190) | ############################## 208
[18577.9190, 22244.7619) | #################### 142
[22244.7619, 25911.6048) | # 10
[25911.6048, 29578.4477) |  2
[29578.4477, 33245.2905) |  1
[33245.2905, 36912.1334) |  1
[36912.1334, 40578.9763) | ## 18
[40578.9763, 44245.8192) | ### 24
[44245.8192, 47912.6621) |  0
[47912.6621, 51579.5050) |  1
[51579.5050, 55246.3479) |  0
[55246.3479, 58913.1907) |  0
[58913.1907, 62580.0336) |  0
[62580.0336, 66246.8765) |  0
[66246.8765, 69913.7194) |  0
[69913.7194, 73580.5623) |  1
```

## Sağlık kontrolü

**Skor vs. hop-mesafesi** (sürücü-merkezli adaylar, n=807): Pearson korelasyonu **0.1678** (pozitif — beklenen davranış: daha uzak/yapısal olarak izole çiftler daha yüksek skorlanıyor, tam da 'oversquashing'e maruz kalan bölgelere köprü kurma mantığı ✅)

**Skor vs. derece** (`max(derece(u),derece(v))`, tüm adaylar): Pearson korelasyonu **-0.3121** — negatif olması beklenir ve **hata değildir**: ΔR_tot, zaten iyi-bağlı hub'ları güçlendirmeyi değil, R_uv/B_uv'nin büyük olduğu çevresel/az-bağlantılı bölgeler arası köprüleri önceliklendirir (hub'lar zaten herkese yakın, R_uv küçük, yeni kenar toplam direnci pek düşürmez). En yüksek skorlu adaylara bakınca bu net görülüyor (aşağıdaki tablo) — 1950'lerin az yarışmış/çevresel sürücüleri ve takımları arasında kümeleniyor, tam olarak beklenen semantik.

## En yüksek skorlu 10 aday (manuel semantik inceleme için)

| # | Skor | R_uv | B_uv² | Kaynak | u | v |
|---|---|---|---|---|---|---|
| 1 | 73580.5623 | 1.7919 | 2.776462 | anchor:4hop | drivers#652 (Ted Whiteaway) | constructors#135 (Arzani-Volpini) |
| 2 | 48417.4313 | 1.4666 | 1.614095 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#781 (Ken Richardson) |
| 3 | 43959.2916 | 1.2421 | 1.332114 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#777 (Philip Fotheringham-Parker) |
| 4 | 43124.2399 | 1.4536 | 1.430045 | anchor:3hop | drivers#783 (Georges Grignard) | standings#899 (raceId=14, driverId=779) |
| 5 | 43124.2399 | 1.4536 | 1.430045 | anchor:3hop | drivers#783 (Georges Grignard) | standings#896 (raceId=14, driverId=777) |
| 6 | 43113.7452 | 1.1836 | 1.272367 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#775 (Aldo Gordini) |
| 7 | 41848.9838 | 1.0774 | 1.175009 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#789 (Eugène Martin) |
| 8 | 41523.3129 | 1.0174 | 1.132201 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#776 (Joe Kelly) |
| 9 | 41446.9676 | 0.8917 | 1.059715 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#448 (Rodger Ward) |
| 10 | 41398.2810 | 0.8908 | 1.057965 | anchor:4hop | drivers#783 (Georges Grignard) | drivers#529 (Tony Bettenhausen) |
