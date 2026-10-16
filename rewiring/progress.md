# progress.md — Haftalık İlerleme Takibi

Her haftalık plan işi bittikten sonra güncellenir (kural: kök `CLAUDE.md`). Her kayıt: tarih,
yapılan iş, bu haftanın kalanında yapılacaklar, açık uçlar, ilgili commit.

## 12 Haftalık Plan (genel şema)

| Hafta | Faz | Başlık | Durum |
|---|---|---|---|
| 1–2 | 1 | Codebase Standardization, Bug Fixes & Profiling | 🟡 Hafta 1 başladı |
| 3–4 | 1 | Scalable O(\|V\|) Resistance & ANN Solver | ⬜ |
| 5–6 | 2 | Differentiable Column/Table Filtering (L0 + VIB) | ⬜ |
| 7–8 | 2 | RELGNN Atomic Route & Template Injection Module | ⬜ |
| 9–10 | 3 | Full RelBench Benchmark & Density Sweeps | ⬜ |
| 11–12 | 3 | Statistical Verification, Ablations & Paper Writing | ⬜ |

### Ay 1 — Pipeline Engineering, Bug Remediation & Scalable Solvers
- **Hafta 1: Codebase Setup & Confound Control Fixes**
  - [~] Reusable PyG pipeline + saf-PyTorch neighbor sampler entegrasyonu
  - [ ] Batch size (256/1024) ve lr (1e-4) standardizasyonu tüm baseline koşularında
  - [ ] rel-stack nullable FK `int64` cast hatasının düzeltilmesi
- **Hafta 2: Performance Profiling**
  - [ ] rel-trial (5.4M) ve rel-hm (16.7M) skorlama hattının profili: aday madenciliği mi, öznitelik gömme mi >4 sa darboğazı?
- **Hafta 3–4: Scalable O(\|V\|) Structural Solver**
  - [ ] Localized Subgraph Resistance Solver + FAISS tabanlı ANN (kNN) indeksleyici (Cholesky yerine)
  - [ ] rel-trial skorlama süresi >4 sa → <15 dk doğrulaması

### Ay 2 — Dual Structural Optimizer & SOTA Backbones
- **Hafta 5–6: Differentiable Information Filtering**
  - [ ] Kolon (g_Ti) ve tablo (s_Ti) için Hard-Concrete L0 kapıları
  - [ ] VIB sıkıştırma katmanı
  - [ ] rel-f1 ve rel-trial toy görevlerinde filtreleme davranışı doğrulaması
- **Hafta 7–8: Schema Rewiring & Atomic Route Integration**
  - [ ] RELGNN şema ayrıştırıcı: köprü/hub düğümleri üzerinde atomic route çıkarımı
  - [ ] Türevlenebilir mesaj füzyonu FUSE(h_mid, h_src) + öğrenilebilir şablon kapıları g_k
  - [ ] RelGT backbone (5-elemanlı tokenization: feature, type, hop, time, GNN-PE)

### Ay 3 — Benchmarking, İstatistik, Makale
- **Hafta 9–10: Benchmark & Density Sweeps**
  - [ ] 5 seed × 5 veri seti (rel-f1, rel-avito, rel-trial, rel-amazon, rel-hm)
  - [ ] Filtreleme gücü × enjeksiyon yoğunluğu 2B log-grid sweep
- **Hafta 11: İstatistiksel anlamlılık & ablasyon**
  - [ ] Paired t-test (p<0.01), %95 GA
  - [ ] Ablasyon: Full / No Filtering / No Injection / No VIB / Base GNN / RelGT
- **Hafta 12: Makale & paketleme**
  - [ ] NeurIPS/ICLR formatında taslak
  - [ ] Açık kaynak paket (çözücü, atomic route parser, ön-kayıtlı confound doğrulama çerçevesi)

Gösterim: `[ ]` yapılmadı · `[~]` kısmen · `[x]` bitti.

---

## Kayıtlar (en yeni üstte)

### Hafta 1 — 2026-10-16 · Codebase Setup (kısmen)

**Yapılan**
- Legacy çalışma `legacy/`'ye taşındı (git mv); yeni `rewiring/` iskeleti kuruldu (`src/rewiring/{data,solvers,filtering,rewiring,backbones,training,eval}`, `scripts`, `configs`, `tests`, `results`, `docs`, `paper`).
- Legacy'den kopyalandı: `temporal_sampler`, `text_embedder`, `model`, `device`, `effective_resistance`, `shortcut_injection`, `run_baseline` (ayrıntı ve değişiklikler: `docs/week1_notes.md` §1).
- `run_baseline.py` hiperparametreleri `configs/baseline.yaml`'dan okuyacak şekilde ayarlandı (env değişkeni/kod sabiti yok).
- rel-stack nullable-FK hatası **yalnızca tanımlandı**: `solvers/effective_resistance.py:77` ve `rewiring/shortcut_injection.py:95` (`docs/week1_notes.md` §3). Pandas ile mekanizma doğrulandı: `Int64`+NA → `ValueError`; `float64`+NaN → sessiz çöp id.

**Hafta 1'in kalanı / sıradaki**
- bs (256/1024) ve lr (1e-4) değerlerini `configs/baseline.yaml`'da sabitlemek + adım bütçesi eşitliğini doğrulayıp ön-kayıt yazmak.
- rel-stack nullable-FK düzeltmesi (NULL FK'lı satırlar için kenar atlama vs. alternatif — karar bekliyor) + test.
- `run_baseline.py`'yi taşıma sonrası rel-f1'de koşturup legacy sonucuyla (V0 ≈ 0.7994 ± 0.019, bs=512/lr=0.005 ayarında) tutarlılığını doğrulamak.

**Açık uçlar**
- `run_baseline.py` taşıma sonrası henüz koşturulmadı.
- Legacy kodu `.cache`'i artık `legacy/.cache`'te arıyor (kök `.cache` ortak, `rewiring` onu kullanır).
- rel-stack hatasının gerçek veriyle yeniden üretimi yapılmadı.

**Commit:** initial commit (bkz. `git log`).
