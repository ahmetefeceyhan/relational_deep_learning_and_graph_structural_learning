# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Konum:** bu dosya `legacy/` altındadır; aşağıdaki `experiments/`, `tests/`, `tasks/`, `results/` yolları `legacy/`'ye göredir. Testler `legacy/` dizininden, script'ler `legacy/experiments/` dizininden koşulur. Yeni çalışma için kök `CLAUDE.md`'ye bakın. `attribute_promotion.py`, `tasks/reification_plan.md`, `tests/test_reification.py` terk edilmiş reification denemesidir (yürütülmeyecek).

## Durum: çalışma sonlandırıldı (2026-09-05)

Bu bir **kapatılmış feasibility deneyinin arşividir**, aktif geliştirme deposu değil.
Ana hipotez (H1) reddedildi ve `tasks/plan.md` §0'daki gate ("bu doğrulanmazsa makale
yazılmaz") tetiklendi. **Yeni iş başlamadan önce `tasks/kapanis.md` okunmalı** — nihai
sonuç tabloları, sonlandırma gerekçesi ve bilinen açık uçlar (rel-stack NaN bug'ı,
rel-trial/rel-hm profillenmemiş darboğazı, koşulmamış m-sweep) orada.

Kullanıcı yeni bir deney açmak isterse: mevcut kod yeniden kullanılabilir altyapıdır
(bkz. kapanis.md §6), ama kapatılmış fazların sonuçlarını "düzeltmeye" veya yeniden
koşmaya çalışma — `results/` altındaki JSON'lar dondurulmuş kayıtlardır.

## Ne test edildi

RelBench'te, effective resistance (topolojik) + semantik skorla **seçilmiş** k=3
shortcut kenarları grafa ön-işlemede (offline) enjekte edilirse, GNN performansı
(a) shortcut'sız baseline'ı ve (b) Cheng & Luo'nun filtresiz k=2 mekanizmasını geçer mi?
Cevap: hayır — üç varyant da 0.005 AUROC içinde, seed-içi std ~0.02.

## Komutlar

Tüm script'ler `experiments/` içinden çalıştırılır (birbirlerini düz modül adıyla
import ederler; `sys.path` kurulumu yoktur, o dizinde olmak zorunludur):

```bash
cd experiments

python device.py                      # GPU/MPS/CPU sağlık kontrolü (sessiz CPU düşüşü tuzağı)
python run_baseline.py                # V0, 5 seed -> results/baseline.json
python run_variants.py                # V0-V5 matrisi -> results/variants.json (+ partial resume)
python verify_confounds.py            # Faz 3.5 confound doğrulama -> results/confound_check.json
python run_multi_dataset.py           # Faz 6 çoklu veri seti -> results/multi_dataset.json

# tek seed, izole süreçte (bellek birikimi çözümü — aşağıya bak)
python run_single_seed.py --seed 5 --batch-size 16 --k 3 --filter hybrid_topm --m 30584

# skor cache'ini ayrı süreçte ısıt (zaman aşımlı)
python warm_score_cache.py --k 3 --filter hybrid_topm --m 250
```

Testler (`legacy/` dizininden; ağ erişimi gerektirir, rel-f1 indirilir/cache'ten okunur):

```bash
pytest tests/                              # tümü
pytest tests/test_er.py -k naive           # tek test
pytest tests/test_injection.py::test_no_leakage   # sızıntı testi — dokunulan kodda mutlaka koş
```

### Ortam değişkenleri

`RDL_DATASET` (vars. `rel-f1`), `RDL_TASK` (vars. `driver-top3`), `RDL_NUM_NEIGHBORS`,
`RDL_TEXT_DIM` (GloVe 300d'yi blok-ortalamayla küçültür), `RDL_MAX_TEXT_LEN`,
`RDL_MIN_FREE_RAM_GB`. `run_multi_dataset.py` bunları alt süreçlere kendisi geçirir;
tek başına koşarken elle set edilir.

### Duraklatma

`results/PAUSE` dosyasının **varlığı** koşuyu duraklatır (`pause_control.py`, aktif alt
süreç ağacını `psutil.suspend()` ile askıya alır — öldürmez, ilerleme kaybolmaz). Silmek
devam ettirir.

## Mimari

Veri akışı, alttan üste:

1. **`effective_resistance.py`** — RelBench'in tüm tablolarını **tek bir homojen
   (tip-körü) yönsüz grafa** birleştirir (`build_homogeneous_graph`: her satır bir düğüm,
   her FK iki yönlü kenar). Bu graf, GNN'in gördüğü topolojiyle aynıdır.
   `EffectiveResistanceSolver` R_uv'yi **grounded Laplacian** indirgemesi + tek seferlik
   `scipy.sparse.linalg.splu` faktörizasyonuyla **kesin** hesaplar — L⁺ asla dense
   materyalize edilmez (74K² float64 ≈ 44 GB) ve ε regularizasyonu **yoktur**.
2. **`shortcut_scoring.py`** — aynı `splu` çözümünden biharmonik mesafeyi ve Black et al.
   ICML 2023 Teorem 4.1'in `ΔR_tot` skorunu türetir (ek çözüm maliyeti yok).
3. **`shortcut_injection.py`** — merkezi giriş noktası: `inject_shortcuts(k, filtre, m)`.
   Tüm V1-V5 varyantları bu tek fonksiyonun parametrelendirilmesidir. Filtreler:
   `none` (k=2'de tam olarak Cheng & Luo Eq.7 — rakibin adil temsili), `er_topm`,
   `semantic_topm`, `hybrid_topm`. Global düğüm id uzayında `ShortcutEdge` listesi döner.
4. **`graph_with_shortcuts.py`** — bu kenarları `HeteroData`'ya `('src', 'shortcut_k{k}_to_{dst}', dst)`
   edge_type'larıyla yazar. `model.py` **değiştirilmez** — HeteroGraphSAGE `edge_types`'ı
   kurulumda dinamik okur.
5. **`model.py` / `text_embedder.py`** — snap-stanford/relbench `examples/`'ından **birebir
   kopya** (Karar D1). Model tarafında kendi kodumuzu yazmıyoruz; makul bir istisna
   dışında değiştirilmemeli (text_embedder'a eklenen `out_dim` gibi).
6. **`run_*.py`** — deney sürücüleri; `results/*.json` + `results/*_table.md` üretir.

### Kararlar (D1-D8)

`tasks/plan.md` §Kararlar tablosunda numaralandırılmıştır ve kod docstring'lerinde
"Karar D3" gibi referans verilir. En sık çarpanlar: **D1** resmi RelBench modelini
kopyala/değiştirme; **D3** ER kesin hesaplanır, yaklaşıklık yok; **D5** her fazda tek
değişken değişir; **D6** 5 sabit seed, ortalama ± std (bu görevde varyans yüksek — tek
seed'e asla güvenme); **D8** cihaz seçimi parametrik, CUDA'ya özel çağrı yazılmaz.

## Bu depoya özgü tuzaklar

- **`temporal_sampler.py` neden var:** PyG'nin `NeighborLoader`'ı `pyg-lib`/`torch-sparse`
  C++ uzantılarını zorunlu kılar; hedef makinenin ROCm Windows torch derlemesi bunları
  linkleyemiyor. `TemporalHeteroLoader` yalnızca **örnekleme adımını** saf PyTorch'ta
  yeniden üretir (ayrık alt-graf, seed'in kendi `seed_time`'ına göre zaman kısıtı,
  uniform örnekleme). C++ örnekleyiciyle bit-bit aynı RNG akışını üretmez; istatistiksel
  semantik eşdeğerdir.
- **Her seed ayrı OS sürecinde koşar.** Aynı süreçte 5 seed art arda koşunca 5. seed'de
  RAM/commit tükenip süreç donuyordu; `gc.collect()` + `empty_cache()` çözmedi. İzole
  süreç garantili çözüm (`run_single_seed.py` + `RESULT_JSON:` satırının stdout'tan
  ayrıştırılması). Bu deseni bozma.
- **Skor cache'i anchor kümesine bağlıdır.** Cache anahtarı `(k, filtre, anchor kümesi)`
  hash'idir. `run_single_seed.py` ve `warm_score_cache.py` **aynı** `--max-anchors` /
  `--anchor-seed` ile çağrılmalı, aksi halde her koşuda ~3 saatlik yeniden puanlama
  tetiklenir. Top-m kesme puanlamadan **sonra** geldiği için `m`'i büyütmek puanlama
  maliyetini artırmaz.
- **Sızıntı koruması:** `shortcut_injection`'ın semantik korelasyonu YALNIZCA
  `task.get_table("train")`'den hesaplanır. `tests/test_injection.py::test_no_leakage`
  bunu bekler.
- **batch_size bir confound'dur, hiperparametre değil.** Faz 3.2'nin görünen +0.018
  kazancının neredeyse tamamı V1'in bs=16 (~850 gradyan adımı) ile diğerlerinin bs=512
  (~30 adım) arasındaki 28× optimizasyon bütçesi farkından geliyordu. Varyant
  karşılaştırırken batch_size ve kenar bütçesi eşitlenmeden sonuç yorumlanamaz.
- **Yorum tabloları koşudan önce sabitlenir.** `verify_confounds.py`'nin karar kuralları
  `tasks/plan.md`'ye koşudan önce yazıldı (post-hoc rasyonalizasyona karşı). Yeni bir
  karar koşusu eklenirse aynı desen izlenmeli.
- **`pip install torch_frame` YANLIŞ paketi kurar** (PyPI ad çakışması, alakasız bir
  paket — `torch_frame.data` yok). Doğrusu `pytorch-frame`; import adı `torch_frame`.
- 16 GB RAM kısıtı bağlayıcıydı. `run_multi_dataset.py` içinde çok katmanlı RAM bekçileri
  var (fiziksel + pagefile, alt-süreç içi kendi kendini durdurma, batch/epoch seviyesi
  kontroller). Bunlar bilimsel soruya katkı sağlamaz ama koşuları ayakta tutar.

## Belgeler

- `tasks/kapanis.md` — nihai kapanış raporu (önce bunu oku)
- `tasks/plan.md` — orijinal deney planı, kararlar tablosu, faz gate'leri
- `tasks/progress.md` — ayrıntılı seyir defteri
- `results/*.md` — insan-okunur sonuç tabloları (`variants_table.md`,
  `confound_check.md`, `multi_dataset_table.md`, `er_validation.md`)
- `literatur_bulgulari.md` — literatür notları
