# Gelecek çalışma — şimdilik kapsam dışı bırakılan fikirler

Ana deneyin parçası değildir; protokole girmez. Her madde: fikir, neden şimdi değil, nerede ele alınabilir.

## 1. Zaman-ağırlıklı komşu örnekleme (2026-11-23)

**Fikir:** Sampler, seed başına fanout kadar komşuyu uniform (tüm geçmişten rastgele) ya da `last` (en yeni)
yerine zaman farkına göre azalan olasılıkla seçsin, ör. `p ∝ exp(−Δt / τ)`. Ya da komşuluğun tamamı alınıp eski
satırların etkisi ağırlıkla küçültülsün.

**Neden akla geldi:** rel-f1 pilotunda `last`, uniform'a göre üç görevin üçünde de pilotun en büyük etkisini verdi
(`docs/pilot_protocol.md` §11–§12). `last` sert bir kesim: 32. en yeni satırdan eski hiçbir şey görülmüyor.

**Neden şimdi değil:**
- Komşuluğun tamamını almak 2 katmanda çarpımsal büyür. rel-f1'de belki taşınır; rel-hm/rel-amazon'daki
  hub düğümlerde (binlerce işlemli müşteri, milyonlarca bağlantılı ürün) belleğe sığmaz. Ana deney tüm veri
  setlerinde aynı yöntemi kullanmalı.
- Ağırlıklı örnekleme ucuz (uniform ile aynı maliyet) ama pilotla seçilmemiş yeni bir hiperparametre (τ) getirir.
- "Hangi geçmiş bilgi ne kadar önemli" sorusu Faz 2'deki filtreleme kapılarının ve "temporal continuity"
  şablonunun öğrenmesi beklenen şeyle örtüşür. Baseline sampler'ına elle konursa kazancın kaynağı karışır.
- Model, gördüğü komşular arasında eski satırları zaten ayırt edebiliyor: `backbones/model.py` göreli zaman
  kodlaması (`HeteroTemporalEncoder`, `rel_time`) ekliyor. Sınırlayan, hangi komşuların görüldüğü.

**Nerede ele alınabilir:** Faz 2 "öğrenilebilir zamansal filtreleme" bileşeni olarak (τ'nun ya da örnekleme
dağılımının görev gradyanıyla öğrenilmesi), ya da makalede ayrı bir ablasyon. Profesörle konuşulacak.
