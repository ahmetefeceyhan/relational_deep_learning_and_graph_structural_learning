# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Depo yapısı

İki bağımsız çalışma alanı var; hangisinde çalıştığını her zaman netleştir:

| Dizin | Durum | Not |
|---|---|---|
| `legacy/` | **Kapatılmış, dondurulmuş arşiv** | ER-güdümlü k-hop shortcut deneyi (H1 reddedildi). Kendi `legacy/CLAUDE.md`'si var. `legacy/results/*.json` dokunulmaz kayıtlardır; kapanmış fazları "düzeltme"ye veya yeniden koşmaya çalışma. |
| `rewiring/` | **Aktif çalışma** (profesörle ortak) | Legacy'nin akademik zemine oturtulmuş devamı. Henüz iskelet aşamasında — kod yok. |
| `requirements.txt`, `.venv/` | Kökte, ortak | |

Legacy içinde reification (`attribute_promotion.py`, `reification_plan.md`, `test_reification.py`) denemesi
vardır; **bu yönde çalışma yapılmayacak**, yeni çalışmanın parçası değildir.

## Yeni çalışma: `rewiring/`

**Hipotez (özet):** Legacy'deki negatif sonuç (V0/V1/V5 0.005 AUROC bandında) dört teorik eksiğe bağlandı:
(1) tip-körü, ağırlıksız Reff sezgisi şema semantiğini görmüyor; (2) statik offline kenar enjeksiyonu
görev gradyanından yoksun; (3) filtrelenmemiş gürültülü 3NF grafa kenar eklemek gürültüyü hızlandırıyor;
(4) yalnızca naif HeteroGraphSAGE üzerinde denendi. Yeni çalışma bunları dört bileşenle ele alır:

1. **Ortak türevlenebilir filtreleme + görev-güdümlü rewiring** — kolon/tablo düzeyinde Hard-Concrete L0
   kapıları + VIB; enjeksiyon şablonları (type-wise kNN, two-hop, behavioral similarity, temporal
   continuity) her biri öğrenilebilir kapı `g_k` ile.
2. **Atomic route rewiring (RELGNN)** — köprü (2 FK) / hub (3+ FK) tablolarını `src→mid→dst` bileşik
   mesajlaşmayla tek adımda işleme.
3. **Backbone sinerjisi** — HeteroGraphSAGE'in yanında RelGT (5-elemanlı tokenization, local-global attention).
4. **Ölçeklenebilir çözücü + hata giderme** — Cholesky yerine O(|V|) yerel/ANN yaklaşımı; rel-stack
   nullable-FK NaN bug'ı; rel-trial/rel-hm darboğaz profili.

**Protokol (koşudan önce sabitlenir, post-hoc değişmez):** batch size ve optimizer-adım bütçesi tüm
varyantlarda eşit (bs=256 küçük/orta, 1024 büyük veri setleri); kenar/sparsity bütçeleri normalize;
≥5 seed, ortalama ± std + %95 GA; paired t-test / Wilcoxon + Bonferroni, iddia için p<0.01;
filtreleme gücü ve enjeksiyon yoğunluğu için log-grid sweep. Veri setleri: rel-f1, rel-avito, rel-trial,
rel-amazon, rel-hm (+ rel-stack düzeltilirse). 12 haftalık plan Faz 1 (altyapı/çözücü) → Faz 2
(filtreleme, atomic route, backbone) → Faz 3 (benchmark, istatistik, makale).

### Dizin şeması

```
rewiring/
  src/rewiring/        # kurulabilir paket (import: `from rewiring.solvers import ...`)
    data/              # graf kurulumu, temporal sampler, text embedder, skor cache
    solvers/           # ölçeklenebilir direnç / ANN (Cholesky'nin yerine)
    filtering/         # Hard-Concrete L0 kapıları + VIB
    rewiring/          # atomic route ayrıştırıcı, enjeksiyon şablonları, öğrenilebilir kapılar
    backbones/         # HeteroGraphSAGE (referans), RelGT
    training/          # eğitim döngüsü, cihaz seçimi, süreç izolasyonu/pause
    eval/              # istatistik testleri, sweep toplama, tablo üretimi
  scripts/             # deney sürücüleri (run_*.py), ince katman
  configs/             # deney config'leri (ön-kayıtlı protokol değerleri burada)
  tests/               # pytest
  results/             # üretilen JSON/MD; bir kez yazıldıktan sonra dondurulur
  docs/                # plan, ön-kayıt (karar tabloları), toplantı notları
  paper/               # makale kaynakları
```

### Legacy'den kod taşıma

Kod başlangıçta legacy'den **adım adım** kopyalanır (toplu kopya yok). Legacy'de script'ler düz modül
adıyla birbirini import eder ve `__file__` göreli yollar kullanır; `rewiring/`'e taşırken bunlar
paket importlarına çevrilir. Beklenen eşleme:

| Legacy (`legacy/experiments/`) | Hedef |
|---|---|
| `model.py`, `text_embedder.py` | `src/rewiring/backbones/`, `src/rewiring/data/` (RelBench'ten birebir kopya; Karar D1) |
| `temporal_sampler.py`, `anchor_utils.py` | `src/rewiring/data/` |
| `effective_resistance.py`, `shortcut_scoring.py` | `src/rewiring/solvers/` (baseline/doğrulama referansı olarak) |
| `shortcut_injection.py`, `graph_with_shortcuts.py` | `src/rewiring/rewiring/` |
| `device.py`, `pause_control.py`, `run_single_seed.py` | `src/rewiring/training/` |
| `run_*.py`, `verify_confounds.py`, `warm_score_cache.py` | `scripts/` |
| `legacy/tests/test_er.py`, `test_injection.py` | `tests/` (sızıntı testi `test_no_leakage` korunur) |

Legacy'den **korunması gereken dersler** (ayrıntı: `legacy/CLAUDE.md`): her seed ayrı OS sürecinde
koşar (bellek birikimi); `pip install pytorch-frame` (`torch_frame` değil); semantik korelasyon
yalnızca train tablosundan hesaplanır (sızıntı); `model.py` RelBench kopyasıdır, gerekmedikçe
değiştirilmez; her fazda tek değişken değişir; tek seed'e güvenilmez.

**Uzun koşular her zaman bağımsız bir PowerShell/terminal penceresinde başlatılır**: komutu kullanıcı kendi açtığı
pencerede başlatır, Claude Code'un (arka plan) komutu olarak başlatılmaz. Claude Code'un bellek baskısı koruması
kendi başlattığı süreçleri öldürebiliyor (Hafta 2 Windows profili yarıda kesildi). Ajan komutu hazırlar, kullanıcıya
verir ve çıktı dosyalarını yalnızca okuyarak izler. Windows runbook'ları bu kuralı açıkça içerir.

### Zorunlu iş akışı (haftalık plandaki her iş için)

1. **Takip:** Haftalık plandaki bir iş bittiğinde `rewiring/progress.md`'yi güncelle: haftanın tarihi,
   yapılan iş, haftanın kalanında yapılacaklar, açık uçlar; üstteki plan şemasındaki `[ ]/[~]/[x]`
   işaretlerini de güncelle. Durum/ilerleme notları **CLAUDE.md'ye değil** `progress.md`'ye yazılır;
   CLAUDE.md kalıcı rehberdir. Ayrıntılı teknik notlar `rewiring/docs/` altına gider.
2. **Commit:** Her iş sonrası commit at (iş + `progress.md` güncellemesi aynı commit'te). Düzeltme ile
   sabitleme gibi ayrı işler ayrı commit olur; mesajda hafta numarası yer alsın (örn. `Hafta 1: ...`).
3. **Kapsam disiplini:** Kullanıcı yalnızca "tanımla" dediyse düzeltme yapma; "sabitleme" ayrı iş olarak
   istenmedikçe değer sabitleme. Hiperparametreler yalnızca `rewiring/configs/*.yaml`'dan okunur
   (env değişkeni yok, kodda sabit yok).

### Komutlar

```bash
.venv/bin/pip install -e rewiring/        # paketi kur (import: `rewiring.*`)
cd rewiring && ../.venv/bin/python scripts/run_baseline.py [--config configs/baseline.yaml]
```

Güncel durum ve açık işler: `rewiring/progress.md`. Legacy komutları `legacy/CLAUDE.md`'de
(`cd legacy/experiments && python ...`; testler `cd legacy && pytest tests/`). Legacy artık
`.cache` kökünü `legacy/.cache` olarak arar (kök `.cache` eski konumda kaldı) — legacy'yi yeniden
koşacaksan cache'i oraya taşı/symlink'le; `rewiring` ortak kök `.cache`'i config ile kullanır.
