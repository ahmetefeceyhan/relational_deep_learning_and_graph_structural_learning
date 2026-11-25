# ER tanı deneyi (M1–M3) — ön-kayıt

**Durum:** Hiçbir ölçüm yapılmadan yazıldı (2026-11-25). Karar kuralları koşudan sonra değiştirilmez; değişiklik
gerekirse ayrı bir ek olarak, gerekçesi ve "sonuç görüldükten sonra" notuyla eklenir.

**Neden:** Hafta 3–4 çözücüsüne emek vermeden önce, ER'nin bizim aday kenarlarımızı seçmek için anlamlı bir ölçüt
olup olmadığını görmek (`docs/er_solver_literature.md` §1, §3.4, §6 K0/K4). Model eğitilmez; yalnızca graf ve train
etiketleri kullanılır.

## 1. Sorular

| # | Soru | Ölçüm |
|---|---|---|
| M1 | ER, uç düğümlerin derecesinden fazlasını söylüyor mu? | Adaylarda Spearman ρ(`R_uv`, `1/d_u + 1/d_v`). Aynısı `ΔR_tot` için de raporlanır (karar yalnız `R_uv` için). |
| M2 | Zayıf bağlı (yüksek ER) çiftler görev açısından daha mı alakasız? | Adaylar ER'ye göre 5 eşit dilime ayrılır. Her dilimde, hedef düğüm v'nin tablosundaki her sayısal sütun için Spearman \|ρ\|(sütun değeri_v, anchor u'nun train etiketi). Dilimin alaka skoru = sütunlar üzerinden en büyük \|ρ\|. Tablolar, dilimdeki çift sayısıyla ağırlıklanarak birleştirilir. |
| M3 | Yerel (Rayleigh) hesap uygulanabilir mi? | Çiftin d-hop çevresi (d ∈ {1,2,3}): düğüm sayısı; dışarıyı kesince (üst sınır) ve dışarıyı tek düğüme kısa devre edince (alt sınır) ER; göreli aralık `(üst − alt) / kesin`. |

`R_uv` ve `B²_uv` adayın kendi bağlı bileşeninde kesin olarak hesaplanır (bileşen başına topraklanmış Laplacian).
`ΔR_tot` iki ölçekte raporlanır: `n_c` (adayın bileşen boyutu) ve `n` (tüm graf). LCC dışı adaylar dahildir.

## 2. Veri ve örnekleme

- Veri setleri: rel-f1 ve rel-stack (hub ağırlıklı, büyük, LCC dışında çok düğüm var). Görevler config'te.
- Graf: `build_homogeneous_graph(dataset.get_db())`, yani mevcut skorlama hattıyla aynı, tipsiz, ağırlıksız.
- Anchor'lar: görev varlık tablosundan, sabit seed'le rastgele (`select_anchors`). Adaylar: `find_k_hop_candidates`,
  k ∈ {2, 3}. M1/M2 için k başına en fazla `pairs_per_k` çift, M3 için `m3_pairs` çift, düzgün rastgele örneklenir
  (seed config'te).
- Etiketler **yalnızca train tablosundan**: anchor başına ortalama hedef. val/test'e dokunulmaz.
- M2'de sütunlar: v'nin tablosundaki sayısal sütunlar; birincil anahtar ve yabancı anahtar sütunları hariç
  (bunlar kimlik numarası, anlam taşımaz). Zaman sütunu olan tablolarda, zamanı `val_timestamp`'ten sonra olan
  satırların öznitelikleri kullanılmaz (val/test dönemi bilgisi alakaya girmez).
- Sayısal sütunu olmayan ya da dilimde `min_pairs`'ten az çifti olan tablolar alaka hesabına girmez. Her dilimde
  alakası ölçülebilen çiftlerin oranı (kapsama) raporlanır.
- M3'te `ball_cap` = grafın düğüm sayısının %1'i (`ball_cap_frac`). Yerelliğin tanımı budur: çiftin çevresi grafın
  %1'ini aşıyorsa hesap yerel sayılmaz.
- Kesin ER: bileşen başına; rel-f1'de doğrudan çözücü (splu), rel-stack'in büyük bileşeninde eşlenik gradyan (CG,
  göreli tolerans 1e-8). Sayısal değerler `configs/diagnostic/er.yaml`'da.

## 3. İstatistik

- M2 farkı: `Δ = alaka(Q5, en yüksek ER) − alaka(Q1, en düşük ER)`. %95 güven aralığı anchor düzeyinde küme
  bootstrap'ı ile (aynı anchor'ın çiftleri birlikte örneklenir; `n_boot` config'te).
- Her (veri seti × görev × k × ölçüt) için ayrı raporlanır. Ölçütler: `R_uv`, `ΔR_tot(n_c)`.
- Dilimlerin boyutları eşit olduğu için "en büyük |ρ|" seçiminin yukarı yanlılığı dilimler arasında benzer.

## 4. Karar kuralları (ön-kayıtlı)

**M1:** k=2 adaylarında ρ ≥ 0,90 ise o veri setinde "`R_uv` ≈ derece" denir.

**M2 (her veri seti × görev × k × ölçüt için):**
- Güven aralığının tamamı < 0 → "yüksek ER'li çiftler daha alakasız".
- Güven aralığının tamamı > 0 → "yüksek ER'li çiftler daha alakalı".
- Aksi halde → "ayırt edilemez".

**Birleşik sonuç** (yalnızca k=2 ve k=3'ün ikisinde de aynı yönde çıkan, iki veri setinde de görülen
sonuçlar "tutarlı" sayılır):
1. "Daha alakasız" tutarlıysa: "yüksek ER'yi bağla" stratejisi bizim graflarımızda **reddedilir**. ER, en fazla
   görev-güdümlü kapıların yanında bir yapısal girdi olarak kalır. Çözücüye yalnızca baseline'ı koşturacak
   kadar emek verilir.
2. "Ayırt edilemez" ve M1 "≈ derece" ise: ER bu graflarda bilgi taşımıyor; ölçüt olarak bırakılır, çözücüye
   yalnızca baseline kadar emek verilir.
3. "Daha alakalı" tutarlıysa: ER ölçüt olarak kalır. Hangi ölçütün (`R_uv` / `ΔR_tot`) kullanılacağı, Δ'nın
   hangisinde daha büyük olduğuna bakılarak seçilir. Çözücü seçimi M3'e göre yapılır.
4. Diğer durumlar (karışık): sonuç kullanıcıyla birlikte yorumlanır; otomatik karar yok.

**M3:** d=2'de örneklenen çiftlerin ≥ %90'ında hem çevre ≤ `ball_cap` hem göreli aralık ≤ 0,10 ise, S3 (yerel
çözüm) o veri setinde **tek başına yeterli** sayılır. Değilse, sınırı aşan çiftlerin oranı, hibrit (S3 + hub'lar
için landmark) çözümde kaç çiftin yedek yönteme düşeceğinin tahmini olarak raporlanır.

## 5. Bilinen sınırlar

- M2'deki alaka, tek sütunun anchor etiketiyle ilişkisi; metin/kategorik sütunlar ve sütun bileşimleri
  görülmez. Bu bir alt sınır, öğrenilmiş bir modelin göreceği alakanın tamamı değil.
- Graf `get_db()` ile kurulur (val/test zamanına kadar olan satırlar dahil). Bu, mevcut skorlama hattıyla
  aynıdır. Etiketler train'den geldiği için etiket sızıntısı yoktur; yapı sızıntısı bu tanıda önemsiz sayıldı.
- Etiket, anchor'ın tüm train satırlarının ortalaması. `val_timestamp` öncesindeki öznitelikler bazı train
  satırlarının etiket penceresine düşebilir; bu, alakayı bütün dilimlerde yukarı çekebilir. Karşılaştırma
  dilimler arası olduğu için kabul edildi.
- Model RelBench'te örneklenmiş komşuluk görür. Bütün graf üzerindeki ER, modelin yaşadığı darboğazla birebir
  aynı değildir.
- rel-f1 küçük ve F1'e özgü; bu yüzden rel-stack de ölçülür.

## 6. Ek — 2026-11-25 (rel-f1 sonuçları görüldükten SONRA, rel-stack koşusundan ÖNCE): çözücü

rel-stack'in büyük bileşeninde (~3,85M düğüm) Jacobi ön-koşullu CG'nin çift başına süresi pratik değil. Bu yüzden
CG'ye pyamg cebirsel çok-ızgaralı ön-koşullayıcı eklendi (`solver: amg`). Göreli tolerans aynı (1e-8). Hesaplanan
büyüklük de aynı: kesin ER ve B², sayısal tolerans içinde. Bu değişiklik yalnızca hızı etkiler. Karar kuralları
(§4), örnek boyutları ve seed'ler değişmedi. Doğruluk testi: `tests/test_er_local.py` (yoğun pseudoinverse ile
karşılaştırma, üç yöntem).

**Ek düzeltme (aynı gün, rel-stack koşusundan önce; yalnızca mühendislik):** (1) İlk rel-stack denemesi bellek
yetersizliğinden öldü: bileşen başına n boyutlu eşleme dizisi tutuluyordu (rel-stack'te ~290k bileşen). Bileşen
düğümleri artık tek bir sıralı diziden okunuyor. (2) AMG'nin varsayılan yumuşatmalı kipi 70k komşulu hub'da belleği
patlattı; yumuşatmasız kümeleme (`smooth=None`) kullanılıyor. Prob (k başına 20 çift, `results/_smoke/`): tepe
RSS 4,1 GB, büyük bileşende ~6 sn/çift. Örnek boyutları ve karar kuralları değişmedi.
