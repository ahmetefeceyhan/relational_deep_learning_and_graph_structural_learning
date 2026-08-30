# Feasibility Deneyi — Görev Listesi

> Detaylar: [`plan.md`](./plan.md)
> **Karar noktası Faz 3 sonunda.** Faz 4 opsiyonel.
>
> **Koşu makinesi:** Ryzen 5 2600X · RX 9060 XT (gfx1200, ROCm) · 16 GB RAM · bol disk
> **Geliştirme:** M2 (kod + ≤500 düğümlü testler) — cihaz seçimi parametrik olmalı

---

## Faz 0: Ortam ve Veri (1 gün)

- [ ] **0.1** Hedef makinede ROCm + PyG kur, `rel-f1` indir *(yalnızca hedef makinede yapılabilir — henüz koşulmadı)*
  - Wheel: [`Looong01/pyg-rocm-build`](https://github.com/Looong01/pyg-rocm-build) (torch 2.13 / ROCm 7.14)
  - 🚩 **GPU sağlık kontrolü zorunlu:** `python experiments/device.py` çalıştır — `torch.cuda.is_available()` + `get_device_name()` + `rocm-smi` — sessiz CPU düşüşü en sinsi tuzak
  - ⏱️ 3 saat limiti; `torch_sparse` takılırsa onsuz devam etmeyi dene
  - `experiments/device.py` yazıldı (M2'de test edildi, MPS'de çalışıyor) — hedef makinede aynı script `cuda`/ROCm'i otomatik seçecek
- [x] **0.2** Şema grafını doğrula — `drivers`'tan min-hop tablosu, **`circuits` 3-hop'ta mı?**, k=1..4 aday sayıları ✅ **TAMAMLANDI (M2, 2026-08-28)**
  - Sonuç: `circuits` tam 3-hop'ta; k=3'te aday sayısı 816'ya patlıyor (k=2: 37.6) → sinyal güçlü, **devam**
  - `experiments/schema_analysis.py` + `results/hop_distribution.md`
  - ⚠️ relbench API değişti: `load_dataset("stanford-star/relbench-v1/rel-f1")` kullanılıyor (bkz. plan.md Task 0.1 notu)
  - 🚩 3-hop'ta bilgi yoksa **DUR** kuralı tetiklenmedi

### ✅ Checkpoint A
- [x] Veri yükleniyor, şema doğrulandı, 3-hop'ta gerçekten bilgi var
- [ ] **İnsan onayı alındı** *(0.1 hedef makinede koşulmadan Checkpoint A tam kapanmaz)*

---

## Faz 1: Baseline (1 gün)

- [ ] **1.1** RelBench resmi GNN baseline — `driver-top3`, 5 seed, AUROC ort±std
  - 🚩 Yayınlanmış skordan >0.05 saparsa **durup nedenini bul**
  - Tek koşu süresini kaydet (sonraki fazların bütçesi)

---

## Faz 2: ER Skorlama ⚠️ EN YÜKSEK RİSK (1.5 gün)

- [ ] **2.1** KESİN effective resistance — sparse Cholesky/LU çözücü (`Lx=b`, `L⁺` hiç dense materyalize edilmez) — bellek <8 GB, <30 dk
  - Doğrulama: ≤500 düğümlü alt-grafta naif hesapla **tam eşleşme** (rtol<1e-6, yaklaşıklık testi değil)
  - ⚠️ **Plan B kararı en geç 3. gün:** çözücü çok yavaşsa disk-memmap blok hesabına (RAM yerine disk), o da yetmezse JL+kesinleştirme hibritine (top-K'yı kesinleştir) veya PPR proxy'sine geç
- [ ] **2.2** Biharmonik mesafe + shortcut skoru `ΔR_tot = n·B_uv²/(1+R_uv)`
  - Skor histogramı + en iyi 10 shortcut'ın manuel semantik incelemesi

### ✅ Checkpoint B
- [ ] ER (veya proxy) doğrulandı, skorlar anlamlı, baseline hazır
- [ ] **İnsan onayı: ana deneye geç?**

---

## Faz 3: ANA DENEY (2 gün)

- [ ] **3.1** Shortcut enjeksiyon fonksiyonu — k∈{2,3}, filtre∈{none, er_topm, semantic_topm, hybrid_topm}
  - Kenarda **yol çokluğu + ilişki-tipi kompozisyonu** kodlanmalı
  - **Semantik skor (D7):** kosinüs benzerliği + hedefle korelasyon, ikisi normalize edilip birleştirilir; ağırlık ayarı sonraya
  - 🚨 **Sızıntı testi zorunlu:** korelasyon **yalnızca eğitim penceresinden** hesaplanmalı — val/test etiketi sızarsa tüm kazanç sahte
  - Birim test: `k=2, filtre=none` ≡ Cheng & Luo Denklem 7
- [ ] **3.2** Varyant matrisi — 6 varyant × 5 seed = 30 koşu

  | # | Varyant | k | Filtre | Amaç |
  |---|---|---|---|---|
  | V0 | Baseline | — | — | Referans |
  | V1 | Cheng & Luo taklidi | 2 | none | **Rakip** |
  | V2 | Naif derinleştirme | 3 | none | **H2 kontrolü** |
  | V3 | ER-filtreli | 3 | er_topm | Topolojik katkı |
  | V4 | Semantik-filtreli | 3 | semantic_topm | Semantik katkı |
  | V5 | **Hibrit** | 3 | hybrid_topm | **Ana iddia** |

  - İstatistiksel kontrol: V5 vs V1 farkı std'lere göre anlamlı mı?
- [ ] **3.3** Ters-U eğrisi — `m ∈ {50,100,250,500,1000}`, V2 vs V5
  - Makalenin en güçlü figürü

---

## ★ KARAR NOKTASI

- [ ] Karar tablosunu uygula (plan.md §Karar Noktası) ve kararı yaz

| Gözlem | Karar |
|---|---|
| V5 > V1 **ve** V5 > V2 | **TAM GAZ** → Faz 4 + makale |
| V5 > V1 ama V5 ≈ V2 | **PİVOT** → katkıyı "değişken derinlik"e kur |
| V5 ≈ V1 ≈ V0 | **GENİŞLET** → 2. görev/veri seti; orada da düzse DUR |
| V5 < V1 | **DUR** → skorlama kriteri yanlış olabilir |

---

## Faz 4: Flatten + Tek Katman (1.5 gün) — OPSİYONEL

- [ ] **4.1** Tam yıldız-graf indirgeme + tek katmanlı attention
  - AUROC **ve çıkarım süresi** karşılaştırması; O(b^k)→O(m) ölçülmüş rakamlarla
  - ⚠️ L boyutunda — başlarken 2 alt göreve böl (graf inşası / model)
  - Başarısız olursa makale yine yazılır, "tek katman" iddiası düşer

---

## Faz 5: Rapor (0.5 gün)

- [ ] **5.1** `results/FEASIBILITY_REPORT.md` — H1–H4 için ✅/❌/⚠️, tablolar, figürler
  - **Negatif bulgular ve sınırlamalar açıkça yazılmalı**
  - Hedef venue önerisi

### ✅ Checkpoint C
- [ ] Tüm hipotezler cevaplandı, karar gerekçelendirildi
- [ ] **İnsan onayı: makale yazımına geç?**

---

## Hipotezler (Takip Tablosu)

| # | Hipotez | Durum |
|---|---|---|
| H1 | Seçilmiş k=3 shortcut'lar hem baseline'ı hem filtresiz k=2'yi geçer | ⬜ |
| H2 | Kazanç k'dan değil **seçim**den gelir (V5 > V2) | ⬜ |
| H3 | Filtreli versiyonda ters-U tepesi daha geç gelir | ⬜ |
| H4 | Tek katman + flatten ≈ veya > k-katmanlı GNN | ⬜ |

---

## Açık Sorular (plan.md §8)

- [ ] Faz 4 bu turda mı, tam çalışmaya mı ertelensin?
- [ ] İkinci veri seti baştan mı planlansın, R4 tetiklenirse mi eklensin? (öneri: tetiklenirse)
- [ ] Hedef venue: KDD/CIKM vs TMLR (feasibility'yi değiştirmez, sonrasını belirler)

### ✅ Karara bağlandı
- **Semantik filtre:** kosinüs + korelasyon hibriti (feasibility); öğrenilebilir skorlayıcı → tam çalışma. Ağırlık ayarı sonraya.
- **Donanım:** Ryzen 5 2600X / RX 9060 XT / ROCm; kod M2'de yazılabilir.
