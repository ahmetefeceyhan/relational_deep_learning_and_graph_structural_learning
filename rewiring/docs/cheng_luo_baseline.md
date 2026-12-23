# Cheng & Luo (ICML 2026) baseline'ı — tasarım ve uyarlamalar

**Güncelleme (2026-12-23):** §5'teki kararlar kapandı, config'ler kilitlendi. Ana deney `docs/structure_protocol.md`'dir:
bu yöntem orada `cl` ve `filter` kollarıdır; `cl_templates_only` koşulmaz. Sürücü `scripts/run_structure.py`, config'ler
`configs/structure/*.yaml` oldu (aşağıdaki eski adların yerine). Kararlar: rel-f1 + rel-trial (2 görev), weight_decay 0,
şablon conv'unda V0'ın aggr'ı, C&L varsayılanları, seed sayısı protokolde.

**Durum (2026-12-15):** Kod yazıldı ve test edildi. Config **taslak** (`status: draft`). §5'teki açık kararlar
kapanmadan ve config kilitlenmeden ana koşu yapılmaz; sürücü bunu kendisi engeller (çıkış 5). Bu belge ölçüm
yapılmadan yazıldı. Smoke koşularının sonuçları hiçbir karara girmez.

Kaynak kod: `github.com/cy623/Structural_Optimizer_RDL`, commit 030b07c (yerel kopya `external/`, gitignore'da).
Konumlandırma: `docs/rewiring_criterion_literature.md` §9. Planın 1. bileşeni (L0 + VIB + dört şablon + g_k)
burada **baseline** olarak yer alır, katkı değildir.

## 1. Dosyalar

| Dosya | İçerik |
|---|---|
| `src/rewiring/filtering/gates.py` | `HardConcrete`, `TypeVIB`: C&L ile birebir. `anneal_tau` adım bazlıdır (§2.3). |
| `src/rewiring/rewiring/templates.py` | Dört şablonun kenar üreticileri (C&L ile birebir). Bizim pipeline için `fk_fields` ve `TemplateFields`. |
| `src/rewiring/backbones/structural_optimizer.py` | V0 gövdesi + kapılar + VIB + şablon mesajları. |
| `scripts/run_cheng_luo.py` | Sürücü: süreç izolasyonu, devam etme, eşik seçimi ve `--analyse`. |
| `configs/cheng_luo/{rel-f1,rel-trial}.yaml` | C&L hiperparametreleri ve kollar. **Taslak.** |
| `configs/cheng_luo/rel-f1_smoke.yaml` | Hat testi. |
| `tests/test_cheng_luo.py` | 17 test (§6). |

## 2. Yayınlanan koddan farklar ve gerekçeleri

1. **Gövde V0'dır.** RelBench `HeteroEncoder` + `HeteroTemporalEncoder` + `HeteroGraphSAGE` + `MLP` head, V0
   config'inin `channels`, `aggr` ve `num_layers` değerleriyle kurulur.
   - C&L'nin kendi gövdesindeki farklar: SAGE `aggr=sum` zorunlu, son katmanda ReLU yok, ResNet encoder'ı
     kendi kopyası.
   - Gerekçe: tek değişken ilkesi. Kapılar, VIB ve şablonlar kapalıyken model V0 ile aynı hesaplamayı yapar.
     `test_off_configuration_equals_v0_model` bunu aynı ağırlıklarla doğrular.
   - Şablon conv'ları da V0'ın `aggr` değerini kullanır (C&L'de sum). Açık karar: §5.4.
2. **Eğitim bütçesi V0'ınkidir.** lr, batch size, epoch ve `max_steps_per_epoch` değerleri
   `configs/<veri seti>/<görev>.yaml`'dan gelir. Optimizer Adam'dır.
   - C&L'nin değerleri: 50 epoch, lr 1e-3, wd 0.005, fanout 64.
   - Gerekçe: protokolün eşit bütçe kuralı. Bütün varyantlar aynı adım sayısıyla eğitilir.
3. **Sıcaklık azaltımı adım bazlıdır.** C&L epoch bazlı yapar (5 warmup + 50 epoch). Bizim epoch sayılarımız
   görevden göreve 4 ile 83 arasında değişiyor. Örneğin driver-top3'te 4 epoch var; C&L'nin 5 epoch'luk
   warmup'ı burada hiç bitmezdi. Aynı geometrik formül adım üzerinden uygulanır. `warmup_frac = 0.1`, C&L'deki
   5/50 oranıdır.
4. **Kapı eşiği seçimi C&L ile aynıdır.** Her epoch sonunda val, `gate_thresholds` listesindeki her eşikle
   değerlendirilir. En iyi (epoch, eşik) çifti seçilir. Test bu çiftle bir kez koşulur.
   - Ek seçim boyutu C&L yönteminin parçasıdır, bu yüzden korunur.
   - Raporda belirtilmesi gereken nokta: V0'da yalnızca epoch seçilir.
5. **Regresyon görevleri (driver-position) bizim uyarlamamızdır.** C&L kodu yalnızca binary classification
   destekler. Regresyonda L1 kaybı, V0 ile aynı kırpma ve val nmae ile seçim kullanılır. Bu sonuçlar "C&L'nin
   yöntemi" olarak değil, "C&L'nin bizim uyarlamamız" olarak raporlanır.
6. **FK alanları ve `available` maskesi.**
   - C&L, temporal şablon için `temporal_entity_<i>` alanlarını graf hazırlarken yazar. Bizde `fk_fields`
     aynı alanları `f2p_*` kenarlarından üretir; FK kolon adına göre sıralanır, C&L'deki sırayla aynıdır.
   - `TemplateFields` bu alanları mini-batch'e ekler.
   - Zaman kuralı farklı: C&L `input_time = t − 1` (kesin <) kullanır, bizim sampler ise RelBench gibi
     `time ≤ seed_time` kullanır. Bu V0 ile ortak bir özelliktir ve ayrıca değiştirilmez.
   - `TemplateFields`, tohum zamanından sonraki bir düğüm görürse hata fırlatır (sızıntı denetimi).
7. **Değerlendirme ve ölçüt Aşama B ile aynıdır.** Ölçüt sınıflandırmada AUROC, regresyonda test MAE'dir.
   Skorlar seed eşleştirmeli karşılaştırılır.

Şablon kenarları C&L'deki gibi **tohum alt-grafı içinde** kurulur; global graf hiç kullanılmaz.
`test_templates_stay_inside_seed_subgraph` bunu doğrular.

## 3. Maliyet (smoke, Mac CPU, rel-f1/driver-top3, bs 128)

- rel-f1'de 140 şablon oluşuyor: knn 9, two_hop 92, behavioral 26, temporal 13. Model 10,2M parametre;
  şablonsuz kolda 5,6M.
- 256 test tohumunda kurulan kenarlar:
  - two_hop: yaklaşık 5,2M (tohum başına ~20k)
  - behavioral: 2,0M
  - knn: 0,4M
  - temporal: 0,25M
- Aynı smoke'ta (2 epoch × 3 adım, val'de 256 satır) `cl` kolu 14,9 sn, şablonsuz `cl_filter_only` kolu
  (≈ V0 maliyeti) 4,6 sn sürdü. Yani şablonlu kol
  adım başına **~3×** maliyetli. GPU oranı Windows kontrol koşusunda ölçülmeli.
- Kaba tahmin, V0 süresi × 3:
  - rel-f1 (3 görev × 5 seed, tek kol): birkaç saat.
  - rel-trial study-adverse (83 epoch): asıl darboğaz. Önce bu görevin V0 süresi beklenmeli.

## 4. Kollar

| Kol | Değişen | Soru |
|---|---|---|
| `cl` | — (tam yöntem) | Baseline V0'ı geçiyor mu? |
| `cl_filter_only` | `strategies: none` | Yalnızca kapılar ve VIB ne veriyor? |
| `cl_templates_only` | λ_w = λ_g = β = 0 | Yalnızca şablonlar ne veriyor? |

Karşılaştırmalar: her kol − V0 (seed 1–5 eşleştirmeli; V0 dosyaları `results/v0/...`) ve her ablasyon − `cl`.
Bonferroni k = kol sayısı × görev sayısı. "Anlamlı" eşiği protokoldeki gibi p × k < 0.01.

## 5. Kilitlemeden önce kapanacak kararlar (kullanıcı)

1. **Kapsam:** yalnızca `cl` mi, yoksa iki ablasyon da mı? Ablasyonlar kollar başına maliyeti yaklaşık 2,3 katına
   çıkarır. Zaman kısıtlıysa öneri yalnızca `cl`.
2. **Veri setleri:** rel-f1 (3 görev) + rel-trial (2 görev) mi, yoksa yalnızca rel-f1 mi?
3. **weight_decay:** 0 (V0 ile aynı optimizer) mı, C&L'nin 0,005'i mi? Taslakta 0.
4. **Şablon conv aggr:** V0'ın aggr'ı (taslak) mı, C&L'nin sum'ı mı?
5. **Diğer C&L değerleri:** knn_k 10, recent_k 5, sim_threshold 0,8 (main.py), λ ve β (main.py), eşik listesi.
   Taslakta hepsi yayınlanan kodun varsayılanları.
6. **Seed sayısı:** 5 (V0 ile eşleşik) mi?

Kararlar kapanınca `status: locked` yapılır, ardından Windows talimatı yazılır.

## 6. Testler (`tests/test_cheng_luo.py`)

- **Hard-Concrete:**
  - train'de değerler [0, 1] aralığında, tam 0 ve tam 1 değerleri çıkabiliyor;
  - eval eşik kuralı;
  - L0 monotonluğu ve gradyanı.
- **VIB:** eval'de μ döner, KL ≥ 0.
- **Sıcaklık azaltımı:** uç değerler.
- **Kenar üreticileri:**
  - two_hop kaba kuvvetle birebir;
  - temporal: aynı alt-graf, aynı varlık, kesinlikle daha önce, en fazla m kenar, NULL FK yok sayılır;
  - knn: grup içi, kendine kenar yok, düğüm başına k, doğru komşular;
  - eşikli benzerlik doğru.
- **Katalog:** sayılar doğru, `none` boş katalog verir, bilinmeyen şablon hata verir.
- **FK alanları:** tabloyla birebir.
- **`TemplateFields`:**
  - alanları ekler;
  - gelecek düğüm görürse hata fırlatır.
- **Şablon kenarları:** tohum alt-grafı dışına çıkmaz.
- **V0 eşitliği:** kapalı konfigürasyon V0 ile aynı çıktıyı verir.
- **Tam model:**
  - ileri ve geri geçişte kapı gradyanları akar;
  - eval'de kapalı şablon kurulmaz.
- **Eşik seçimi:** eşitlikte ilk eşik kalır.
