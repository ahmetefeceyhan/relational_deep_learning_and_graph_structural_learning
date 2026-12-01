# S1b — Edge scorer, Aşama A, genişletilmiş aday kümesi (rel-f1) — ön-kayıt

**Durum:** Hiçbir S1b ölçümü yapılmadan yazıldı (2026-12-01). S1'in (`docs/s1_scorer_protocol.md`) farkı
olarak yazılır. Burada geçmeyen her şey S1 ile birebir aynıdır: bölmeler, varlık grafı, scorer, probe,
ölçümler, karar kuralları ve leakage önlemleri.

**Bağlam:** Kullanıcının hub kuralı (2026-11-27): hiçbir düğüm bir hub/bridge (≥2 FK) satırına doğrudan
bağlanamaz. Hub üzerinden bağlı gerçek düğümleri (ör. sürücü–yarış, results üzerinden) doğrudan bağlamak
serbesttir. S1 bu çiftleri aday dışı bırakmıştı. Kullanıcı kararı (2026-12-01): beklenen kazançtan bağımsız
olarak bu çiftler de denenir.

## 1. Aday kümesi (tek fark)

C⁺(u, t) = G_<t'de u'nun doğrudan komşuları ∪ S1'deki C(u, t). Yani u'dan 1 veya 2 adımda ulaşılan, görünür
gerçek düğümler; u hariç.

- Doğrudan komşu, varlık grafındaki komşudur: bir bağ satırının (results, qualifying, ...) iki FK'si ya da
  gerçek tablolar arası doğrudan FK (races → circuits) ile bağlıdır.
- Hub/bridge satırının kendisi aday olamaz (S1 ile aynı: graf yalnızca gerçek düğümlerden oluşur).
- |C⁺| > `cand_cap` ise sabit seed'le düzgün alt-örneklenir (S1 ile aynı).

## 2. Ek çift öznitelikleri

S1 §4'teki liste aynen kalır. Sonuna üç öznitelik eklenir:
- doğrudan komşu göstergesi (1/0);
- log1p(doğrudan kenar ağırlığı) = u ile v'yi bağlayan görünür satır sayısı (komşu değilse 0);
- log(1 + doğrudan bağın en son zamanından beri gün) (komşu değilse S1'deki eksik-zaman kuralı).

## 3. Varyantlar, ölçümler, kurallar

- Varyantlar: `own`, `own_25`, `own_50`, `joint`, `from_<görev>` (S1 §5).
- Seçim yöntemleri (`random`, `walks_high`, `ppr_high`, scorer'lar) ve referanslar (`base`, `all`) C⁺ üzerinden
  hesaplanır.
- Karar kuralları S1 §7 ile aynıdır. Kullanıcı kararıyla Aşama B'de S1b scorer'ları **sonuçtan bağımsız
  olarak** koşulur (`docs/stage_b_protocol.md`, Ek 1). Aşama A sonucu yalnızca raporlanır ve yorumlanır.

## 4. Bilinen sınırlar (S1'e ek)

- Doğrudan komşular 2 katmanlı GNN'de zaten hub üzerinden 2 adımda görülür. Eklenen kenar bu bilgiyi tek
  adıma indirir (kısayol); yeni bilgi getirmez.
- Probe'da (S1 §6) doğrudan komşuların özeti base'te yoktur. Bu yüzden probe kazancı GNN kazancını
  abartabilir.
- C⁺ büyüktür (bir sürücü yüzlerce yarışa katılmış olabilir). `cand_cap` alt-örneklemesi S1'den daha sık
  devreye girer.
