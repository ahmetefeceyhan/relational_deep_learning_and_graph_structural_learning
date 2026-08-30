# Şema Grafı Hop Dağılımı — kaynak tablo: `drivers`

## Min-hop mesafe tablosu (şema-seviyesi BFS)

| Tablo | Hop |
|---|---|
| drivers | 0 |
| qualifying | 1 |
| results | 1 |
| standings | 1 |
| constructors | 2 |
| races | 2 |
| circuits ⭐ | 3 |
| constructor_results | 3 |
| constructor_standings | 3 |

**`circuits` mesafesi: 3 hop**
✅ **Tezin ön koşulu doğrulandı: circuits tam olarak 3-hop'ta.**

## Hop seviyesi başına erişilebilen tablo sayısı (şema-seviyesi)

| Hop | Yeni tablo sayısı | Tablolar |
|---|---|---|
| 1 | 3 | qualifying, results, standings |
| 2 | 2 | constructors, races |
| 3 | 3 | circuits, constructor_results, constructor_standings |

## Örnek-seviyesi ortalama aday sayısı tahmini (kümülatif fan-out, b^k'nin gerçek rakamı)

| Hop (k) | Tahmini ortalama aday düğüm sayısı |
|---|---|
| 1 | 61.3 |
| 2 | 37.6 |
| 3 | 816.1 |
