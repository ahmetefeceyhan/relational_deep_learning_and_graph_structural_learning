# İlerleme Günlüğü

> Kronolojik oturum kayıtları. Detaylı görev tanımları [`plan.md`](./plan.md), durum takibi [`todo.md`](./todo.md).

---

## 2026-08-30 — Task 0.1: Hedef makinede ROCm + PyG kurulumu

**Durum:** ✅ Tamamlandı (hedef makine üzerinde, ilk kez koşuldu)

### Yapılanlar

1. **Donanım doğrulaması** — `wmic` ile CPU/GPU/OS bilgisi çekildi: gerçekten hedef makinedeyiz
   (AMD Ryzen 5 2600X, AMD Radeon RX 9060 XT, sürücü 32.0.31041.1004). Ancak işletim sistemi
   **Windows 11 Pro** çıktı — plan Linux varsaymıştı, WSL2 de kurulu değildi (`wsl --list` başarısız).

2. **Plandaki kurulum yolu geçersizdi** — `Looong01/pyg-rocm-build` wheel'leri yalnızca Linux
   için dağıtılıyor. Web araştırmasıyla (`WebSearch`/`WebFetch`) doğrulandı: ROCm 7.2.1 (Ocak 2026)
   itibariyle gfx1200/gfx1201 (RX 9000 serisi) için **native Windows** desteği mevcut,
   resmi wheel'ler `repo.radeon.com` üzerinden dağıtılıyor.

3. **Kullanıcıya karar noktası soruldu** (`AskUserQuestion`) — 4 seçenek sunuldu: native ROCm
   Windows / mevcut torch-directml / WSL2+Linux ROCm / şimdilik CPU. Kullanıcı **native ROCm
   7.2.1 (Windows)** yolunu seçti.

4. **İzole ortam kuruldu** — `.venv` (proje-lokal, `.gitignore`'da zaten bekleniyordu). Global
   Python ortamında çelişkili eski kurulumlar tespit edildi (`torch 2.12.0+cpu`,
   `torch-directml 0.2.5`, `torchaudio 2.6.0+cu118`) — bunlara dokunulmadı.

5. **Blocker: Windows Long Path sınırı** — ROCm SDK wheel'lerinin iç dosya yolları
   (`hipblaslt` içindeki `TensileLibrary_...gfx1200.co`) Windows'un 260 karakter sınırını aştı,
   `pip install` `OSError` ile başarısız oldu. Kullanıcıdan onay alınarak (`AskUserQuestion`)
   admin PowerShell ile `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled=1`
   ayarı açıldı (elevated `Start-Process -Verb RunAs`, UAC onaylı). Sonrasında kurulum sorunsuz
   tamamlandı.

6. **Kurulan paketler (venv içinde):**
   - `rocm-sdk-core/devel/libraries-custom 7.2.1`, `rocm 7.2.1` (~1.4 GB)
   - `torch 2.9.1+rocm7.2.1`, `torchvision 0.24.1+rocm7.2.1`, `torchaudio 2.9.1+rocm7.2.1`
   - `relbench 3.0.1`, `torch_geometric 2.8.0.post1`, `torch_frame 1.7.5`
   - Eksik dolaylı bağımlılık tespit edildi ve eklendi: `tensorboard`
     (`torch_frame.hooks.logger_hook` bunu import ediyor ama paket bağımlılığı olarak
     listelenmemiş)

7. **GPU sağlık kontrolü çalıştırıldı** (`experiments/device.py`, venv içinde):
   - `torch.cuda.is_available()` → `True`
   - `torch.cuda.get_device_name(0)` → `"AMD Radeon RX 9060 XT"`
   - 4096×4096 matmul: CPU 8.61 s → GPU 0.021 s (**~420× hızlanma**) — sessiz CPU düşüşü
     tuzağı (R2b) test edildi ve tetiklenmedi.

8. **`rel-f1` indirildi** (`relbench.load_dataset("stanford-star/relbench-v1/rel-f1")`) —
   9 tablonun tamamı yüklendi: `circuits, constructor_results, constructor_standings,
   constructors, drivers, qualifying, races, results, standings`.

9. **`rocm-smi` yerine Windows alternatifi doğrulandı** — Linux'a özgü `rocm-smi` Windows ROCm
   SDK'sında yok. Yerine `Get-Counter '\GPU Engine(*)\Utilization Percentage'` PowerShell
   komutunun çalıştığı doğrulandı; Task 1.1'de eğitim sırasında GPU kullanımını (>%0)
   göstermek için kullanılacak.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `requirements.txt` | güncellendi | `torch>=2.13` pin'i geçersizdi (PyPI'da bu ROCm wheel'i yok); gerçek kurulum yoluna dair yorum bloğu + eksik `tensorboard`/`torch_geometric`/`torch_frame` eklendi |
| `tasks/todo.md` | güncellendi | Task 0.1 işaretlendi, Checkpoint A notu güncellendi |
| `tasks/plan.md` | güncellendi | Task 0.1 kabul kriterleri işaretlendi, plandan sapma (Windows yolu) belgelendi |
| `experiments/setup.py` | yeni | Kurulum adımlarının kod olarak kaydı (otomatik çalıştırılmak için değil — admin adımı bilinçli olarak elle bırakıldı) |
| `results/env_setup.md` | yeni | Tam bulgular: donanım tablosu, sapma gerekçesi, kabul kriterleri sonuç tablosu, zamanlama |

### Açık kalan

- Task 0.1'in son doğrulama kriteri — "eğitim sırasında GPU kullanımı gözlendi (>%0)" —
  henüz eğitim koşusu olmadığı için ertelendi, **Task 1.1**'de doğrulanacak.
- **Checkpoint A** artık yalnızca insan onayına bağlı; onaylanırsa sıradaki adım
  **Faz 1 / Task 1.1** (RelBench resmi GNN baseline, 5 seed).

---

## 2026-08-31 — Task 1.1: RelBench resmi GNN baseline (`driver-top3`, 5 seed)

**Durum:** ✅ Tamamlandı (hedef makine), sapma incelendi ve kullanıcı onayıyla kabul edildi

### Yapılanlar

1. **Ön kontrol** (deney başlamadan önce disk/süre/bağımlılık listesi çıkarıldı) sırasında
   **gerçek bir kurulum hatası bulundu**: `requirements.txt`'teki `torch_frame>=1.7.5`, PyPI'da
   RelBench'in beklediği pakete değil, tamamen alakasız bir Çince eğitim framework'üne
   (`darknli/Pytorch-Frame`, "torch-frame" adıyla yayınlanmış) karşılık geliyordu. Doğru paket adı
   `pytorch-frame`. Düzeltildi: yanlış paket kaldırıldı, `pytorch-frame==0.3.0` kuruldu,
   `requirements.txt` güncellendi.

2. **Resmi örnek script'ler GitHub'dan çekildi** (`relbench` pip paketi `examples/` klasörünü
   içermiyor): `gnn_entity.py`, `model.py`, `text_embedder.py` (snap-stanford/relbench). Text
   embedder `sentence-transformers` + GloVe 6B-300d modeli gerektiriyor (~480 MB, tek seferlik
   HuggingFace indirmesi) — kuruldu.

3. **Blocker: `NeighborLoader` bu donanımda çalışmadı.** RelBench'in resmi
   `torch_geometric.loader.NeighborLoader`'ı `pyg-lib` veya `torch-sparse` C++ uzantısı
   gerektiriyor (pure-Python fallback yok). Hem PyG'nin resmi hazır CPU wheel'i hem MSVC+hipcc ile
   `/std:c++17` bayrağıyla kaynaktan derleme aynı noktada tıkandı: ROCm 7.2.1 Windows torch
   derlemesi `c10::ValueError::ValueError(SourceLocation,string)` sembolünü export etmiyor
   (muhtemelen AMD'nin derleme sürecinde LTO ile inline edilip düşürülmüş — derleyici bayrağıyla
   düzeltilemeyecek bir ABI uyumsuzluğu).

4. **Kullanıcıya 3 seçenek sunuldu** (`AskUserQuestion`): WSL2+Linux ROCm kurulumu / tam-batch
   eğitim (örnekleme yok) / özel Python örnekleyici. Kullanıcı **özel Python örnekleyici**'yi
   seçti — model/eğitim/değerlendirme kodu resmi kalır (Karar D1 korunur), yalnızca örnekleme
   adımı değişir.

5. **`experiments/temporal_sampler.py` yazıldı** — NeighborLoader'ın semantiğini saf PyTorch ile
   yeniden üretiyor: ayrık (disjoint) alt-graf, tohum-bazlı zaman kesimi (bir düğüm yalnızca
   `time <= seed_time` ise görünür, tüm hoplarda tohumun kendi zamanı sabit kalır), tekdüze
   rastgele fanout sınırlama.
   - **İlk sürüm çok yavaştı:** düğüm-bazlı Python döngüsü (her frontier düğümü için ayrı
     `torch.randperm`/dilimleme çağrısı) 74K'lık grafta 64 dakikada bile tamamlanmadı — CPU
     çekişmesi yüzünden ikinci bir deneme de yanlışlıkla aynı soruna girdi, iki takılı süreç
     `taskkill`/`.Kill()` ile zorla sonlandırıldı.
   - **Vektörize edildi:** tüm frontier düğümlerinin adayları tek seferde (döngüsüz) toplanıp
     grup-bazlı (composite sort) rastgele seçilecek şekilde yeniden yazıldı → 0.85 sn/epoch
     (örnekleme), ~1000× hızlanma.
   - **İkinci bir hata bulundu ve düzeltildi:** geçersiz (zaman kısıtını sağlamayan) adaylara
     verilen sentinel anahtar (2.0) komşu grubun sınırına taşıyordu — bazı düğümler 128 fanout
     sınırının üstüne (212-215'e kadar) çıkabiliyordu. Geçersiz adaylar artık sıralamadan ÖNCE
     filtreleniyor. (Bu düzeltme nihai AUROC'u pratikte değiştirmedi — sapmanın kaynağı bu
     değildi, ama gerçek bir sızıntı-benzeri risk olduğu için düzeltilmesi doğruydu.)
   - `model.py`'nin (resmi kod) doğrudan eriştiği `batch.num_sampled_nodes_dict`/
     `num_sampled_edges_dict` alanları eksikti (`KeyError`, ROCm bağlamında istisna sonrası süreç
     kapanmıyordu) — trivial değerlerle dolduruldu (HeteroGraphSAGE bu değerleri hiç kullanmıyor).

6. **`experiments/run_baseline.py` yazıldı ve çalıştırıldı** — resmi `gnn_entity.py`'nin
   uyarlaması: `dataset=rel-f1, task=driver-top3`, 5 seed (1-5) döngüsü, `results/baseline.json`
   çıktısı. **Sonuç: Test AUROC = 0.7853 ± 0.0233**, ortalama koşu süresi ~26 sn/seed (GPU).

7. **Sapma kontrolü:** Yayınlanmış RelBench leaderboard "GNN" skoru (0.6801, rel-f1/driver-top3)
   ile fark **+0.105** — plan.md'nin ±0.05 kabul eşiğini aşıyor. Üç kontrol yapıldı: (a) zamansal
   sızıntı yok (otomatik doğrulama: her düğümün zamanı kendi tohumunun kesim noktasının altında),
   (b) split/etiket sayıları plan.md §1 ile birebir eşleşiyor (train: 231 poz/1122 neg/1353
   toplam — yanlış veri sürümü değil), (c) fanout-sınır düzeltmesi sonucu değiştirmedi. Kullanıcıya
   3 seçenek sunuldu (kabul edip belgele / seed sayısını artır / resmi hiperparametreleri
   araştır); **kabul edip belgele** seçildi. Bu koşu artık sonraki fazlar için **kendi
   referansımız (V0)** — Faz 3 varyantları mutlak yayınlanmış skora değil bu baseline'a göre
   kıyaslanacak.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `requirements.txt` | güncellendi | `torch_frame`→`pytorch-frame` düzeltmesi (PyPI ad çakışması), `sentence-transformers` eklendi |
| `experiments/model.py` | yeni | Resmi RelBench model kodu (birebir kopya, Karar D1) |
| `experiments/text_embedder.py` | yeni | Resmi GloVe text embedder (birebir kopya) |
| `experiments/temporal_sampler.py` | yeni | NeighborLoader'ın ROCm Windows'ta çalışmayan yerine geçen, saf PyTorch + vektörize zaman-farkındalıklı örnekleyici |
| `experiments/run_baseline.py` | yeni | 5-seed baseline koşu scripti, `results/baseline.json` üretir |
| `results/baseline.json` | yeni | 5 seed sonuçları + sapma kararı (`deviation_decision`) |
| `tasks/plan.md`, `tasks/todo.md` | güncellendi | Task 1.1 işaretlendi, plandan sapma (özel örnekleyici) ve sapma kararı belgelendi |

### Açık kalan

- **Checkpoint B** (Faz 2 — ER skorlama altyapısı) insan onayına bağlı, sıradaki adım
  **Task 2.1** (effective resistance, sparse çözücü).
- `temporal_sampler.py` için ayrı bir birim test dosyası yok (RelBench'in C++ örnekleyicisiyle
  bit-bit karşılaştırma yapılmadı) — doğrulama şu an yalnızca sızıntı kontrolü + fanout kontrolü +
  makul AUROC aralığı ile sınırlı. Faz 3'te shortcut mekanizması bu sampler'ı yeniden kullanacaksa
  gözden geçirilmeli.

### Ek — sapma araştırması (aynı gün, kullanıcı isteğiyle)

Kullanıcı, +0.105 sapmanın "normal mi, bir şey mi yanlış yapıldı" sorusunu sordu ve forum/literatür
taraması istedi. Bulgular:

1. **Canlı leaderboard'un "GNN" girdisinin (issue #380) ekli `gnn-classification.zip`'i indirilip
   incelendi** — `rel-f1__driver-top3.csv` 726 satır, tek bir olasılık sütunu, seed/ensemble
   bilgisi yok. Bu **tek bir koşunun** tahmin dosyası, çoklu-seed ortalaması değil.
2. **Wydmuch et al. 2024** ("Tackling prediction tasks in relational databases with LLMs",
   arXiv:2411.11829) Tablo 1'de RelBench'in RDL/GNN baseline'ını driver-top3 için **75.54** olarak
   listeliyor (LightGBM: 73.93). Aynı makalenin Tablo 4'ü split boyutlarını **train=1353,
   val=588, test=726** olarak veriyor — bizim koşumuzdaki rakamlarla birebir eşleşiyor.
3. **Orijinal RelBench makalesi** (Robinson et al. 2024, arXiv:2407.20060, ar5iv üzerinden
   okundu) RDL'yi driver-top3'te **75.54 ± 0.63** (çoklu-seed) olarak raporluyor — Wydmuch et
   al.'ın alıntıladığı rakamla birebir aynı, ikinci bir bağımsız teyit.
4. Web aramasında ayrıca rastlanan diğer bağımsız çalışmalar da driver-top3'te 0.78-0.90 aralığında
   sayılar bildiriyor (ör. "GNN-from-scratch: 0.816", "rel-HNN-one-t: 0.8685") — hepsi
   leaderboard'un 0.68'inden belirgin şekilde yüksek, bizim 0.7853'ümüzle aynı bölgede.

**Sonuç:** Yanlış bir şey yapılmadı — kullanılan karşılaştırma referansı yanlıştı (tek-koşulu
leaderboard rakamı). Doğru/otoriter referansla (makale) sapma +0.030'a düşüyor, plan.md'nin ±0.05
eşiğinin içinde. `results/baseline.json`, `experiments/run_baseline.py`, `tasks/plan.md`,
`tasks/todo.md` düzeltilmiş referans değeriyle güncellendi.

---

## 2026-08-31 (devam) — Task 2.1: Effective resistance, sparse LU çözücü

**Durum:** ✅ Tamamlandı (hedef makine) — Faz 2'nin "EN YÜKSEK RİSK" işaretli görevi

### Yapılanlar

1. **`experiments/effective_resistance.py` yazıldı.** rel-f1'in 9 tablosu tek bir homojen
   (tip-körü) yönsüz graf olarak birleştirildi (74.063 düğüm — GNN'in kullandığı topolojiyle
   aynı). `R_uv` hesabı için plan.md D3'ün `L+εI` regularizasyonu yerine **"grounded Laplacian"
   indirgemesi** kullanıldı — bir referans düğümün satır/sütunu atılınca kalan matris (bağlı
   grafta) tekil olmayan simetrik pozitif tanımlıdır, epsilon'a hiç gerek kalmıyor. Bu, D3'ün
   "yaklaşıklaştırma yok" şartını epsilon'suz, tam anlamıyla karşılıyor (matematiksel olarak
   `bᵀL⁺b` ile birebir eşdeğer).

2. **Birim test yazıldı** (`tests/test_er.py`, pytest kuruldu) — 500 düğümlük BFS ile toplanmış
   bağlı bir alt-grafta sparse çözücü ile naif referans karşılaştırıldı.
   - **İlk denemede naif referans (`np.linalg.pinv`, SVD-tabanlı) başarısız oldu** — sparse çözücü
     temiz tam sayı sonuçlar (ağaç-mesafesi gibi) verirken SVD ~1e-3 mertebesinde sapıyordu. Kök
     neden araştırıldı: ağaç-benzeri alt-graf yapısı yüksek koşul sayısına yol açıyor, SVD-pinv
     float64'te bile bunu tolere edemiyor — **sparse çözücü doğruydu, SVD referansı hatalıydı.**
     Referans, aynı matematiksel indirgemeyi yoğun `numpy.linalg.solve` ile hesaplayacak şekilde
     düzeltildi (SVD'nin sayısal kırılganlığından bağımsız, hâlâ sparse koddan tamamen ayrı bir
     doğrulama). Sonrasında **4/4 test rtol<1e-6 ile geçti.**

3. **Tam grafda ilk koşu "Factor is exactly singular" hatası verdi.** Araştırıldı: graf tek bir
   bağlı bileşen değil — **75 bileşen**, 73.989 düğümlük bir dev bileşen + **74 izole (derece-0)
   düğüm** (51 sürücü, 12 takım, 11 pist — bu veri setinde hiçbir yarış/sonuç kaydına
   bağlanmamış satırlar, örn. hiç yarışmamış kayıtlı sürücüler). Çözüm: ER hesabı en büyük bağlı
   bileşene kısıtlandı (`largest_connected_component` fonksiyonu eklendi) — izole düğümler zaten
   GNN'in hiçbir k-hop ego-grafında görünmüyor, shortcut adayı olamazlar.

4. **🚩 Plan B tetiklendi (plan.md'nin önceden öngördüğü risk):** düzeltme sonrası tam graf koşusu
   başarılı oldu ama **feci fill-in** ortaya çıktı — SuperLU'nun varsayılan COLAMD sıralamasıyla
   `L_g.nnz`=412.802 iken LU çarpanları `nnz`≈**95 milyon** (460× fill-in, races/drivers/
   constructors gibi çok-yüksek-dereceli hub düğümlerden kaynaklanıyor). Sonuç: faktörizasyon
   317 sn (kabul kriterinin — 30 dk — içinde ama sınırda), **sorgu başına 392 ms** (Task 2.2'de
   binlerce aday skorlanacağı için pratikte kullanılamaz).
   - **Disk-memmap'e (Plan B) geçmeden önce ucuz bir alternatif denendi:** `splu`'nun
     `permc_spec` parametresi `"MMD_AT_PLUS_A"`'ya değiştirildi. Sonuç: fill nnz 860.698'e
     düştü (~110× azalma), faktörizasyon **0.41 sn** (773× hızlanma), sorgu başına **2.07 ms**
     (187× hızlanma) — R_uv sonuçları birebir aynı kaldı (yalnızca performans düzeldi, doğruluk
     etkilenmedi). Disk-memmap'e veya Plan C'ye (Johnson-Lindenstrauss) hiç gerek kalmadı.

5. **`results/er_validation.md` üretildi** — tam bulgular: bağlı bileşen analizi, doğruluk testi
   sonucu, zamanlama/bellek profili, fill-in düzeltmesinin öncesi/sonrası karşılaştırması.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `experiments/effective_resistance.py` | yeni | Homojen graf inşası, grounded-Laplacian ER çözücüsü, en-büyük-bileşen kısıtlaması |
| `tests/test_er.py` | yeni | Sparse vs naif doğruluk testi (rtol<1e-6) + sağlık kontrolleri |
| `results/er_validation.md` | yeni | Doğruluk + zamanlama + bellek raporu, fill-in düzeltmesi notu |
| `requirements.txt` | güncellendi | `pytest`, `psutil` eklendi |
| `tasks/plan.md`, `tasks/todo.md` | güncellendi | Task 2.1 işaretlendi, Plan B tetiklenmesi ve çözümü belgelendi |

### Ek — Foster teoremi doğrulaması (aynı gün, kullanıcı isteğiyle)

Kullanıcı, faktörizasyonun bu kadar hızlı (0.41 sn) ve az kaynakla (0.25 GB) sonuçlanmasına
haklı olarak şüpheyle yaklaştı — "hani O(n³) süre, emin misin doğru yaptığımıza?" Yanıt olarak
kod tabanından tamamen bağımsız, kesin bir matematiksel kimlik test edildi: **Foster'ın Teoremi**
— bağlı bir grafta tüm kenarların effective resistance toplamı tam olarak `n-1`'e eşittir.

En büyük bağlı bileşendeki **169.421 kenarın tamamı** için `R_uv` hesaplanıp toplandı (~349 sn,
~2ms/sorgu ile tutarlı):
- Beklenen: `n-1` = 73.988
- Hesaplanan: **73.988,000000**
- Bağıl hata: **1.38 × 10⁻¹⁵** (float64 makine hassasiyeti seviyesinde)

Bu, sparse çözücüde Laplacian kurulumu/indeksleme/işaret hatası olsaydı kesinlikle tutmayacak bir
sonuç — hızın "az kaynak kullanıldığı" için şüpheli olmadığını, seyrek graf + doğru sıralama
stratejisinin beklenen sonucu olduğunu kanıtlıyor. `results/er_validation.md`'ye eklendi.

### Açık kalan (Task 2.1)

- `EffectiveResistanceSolver`'ın `ground=0` sabit seçimi test edildi ama başka ground düğümleriyle
  fill-in davranışının değişip değişmediği kontrol edilmedi (muhtemelen önemsiz, çünkü fill-in
  `permc_spec`'e bağlı, ground seçimine değil — ama doğrulanmadı).

---

## 2026-08-31 (devam) — Task 2.2: Biharmonik mesafe + shortcut skoru

**Durum:** ✅ Tamamlandı (hedef makine)

### Yapılanlar

1. **Formülün tam tanımı araştırıldı.** plan.md yalnızca `ΔR_tot = n·B_uv²/(1+R_uv)` yazıyordu,
   `B_uv` (biharmonik mesafe) tanımını açık vermiyordu — kaynak makale (Black et al. ICML 2023,
   arXiv:2302.06835, ar5iv üzerinden okundu) doğrulandı: `B_uv² = (e_u-e_v)ᵀ(L⁺)²(e_u-e_v)`,
   Theorem 4.1 plan.md'nin yazdığıyla birebir eşleşti.

2. **`EffectiveResistanceSolver` genişletildi** (`resistance_and_biharmonic_sq`, `shortcut_score`)
   — `B_uv²`, Task 2.1'in `R_uv` için zaten çözdüğü AYNI grounded-Laplacian sisteminden (`x`
   vektöründen) ek maliyetsiz hesaplanıyor. Kapalı-form düzeltmesi türetildi ve doğrulandı:
   `B_uv² = ||x||² - (Σx)²/n` (grounded çözüm ile "gerçek" sıfır-toplamlı pseudoinverse çözümü
   arasındaki sabit kaymayı telafi eder).

3. **Birim test eklendi** (`tests/test_er.py::test_biharmonic_matches_naive_exact`) — bağımsız
   yoğun referansla (`naive_dense_resistance_and_biharmonic`) rtol<1e-6 karşılaştırma, geçti.

4. **`experiments/shortcut_scoring.py` yazıldı** — 1107 aday çift (807 sürücü-merkezli BFS 2-4 hop
   + 300 rastgele) skorlandı. Sonuç: skorlar [243.7, 73580.6], hepsi pozitif/sonlu.

5. **🚩→✅ Planın "sağlık kontrolü" ifadesi test edilince yanlış çıktı — araştırıldı, düzeltildi.**
   plan.md'nin "hub düğümlere giden shortcut'lar yüksek skor alıyor mu?" beklentisi test edildi:
   gerçek korelasyon **negatif** (-0.31, skor vs. `max(derece(u),derece(v))`). İlk bakışta hata
   gibi göründü. En yüksek skorlu 10 adayı inceleyince (7'si `drivers#783 "Georges Grignard"` —
   1950'lerin az yarışmış bir sürücüsü — etrafında, diğer çevresel/tarihi sürücülerle; biri
   `Ted Whiteaway`↔`Arzani-Volpini` gibi az tanınan bir takım) neden anlaşıldı: **ΔR_tot teorik
   olarak zaten iyi-bağlı hub'ları güçlendirmeyi değil, R_uv/B_uv'nin büyük olduğu çevresel/
   yapısal-uzak bölgeler arası köprüleri önceliklendiriyor** — Black et al.'ın formülasyonunun
   asıl amacı ("oversquashing", mesaj-geçişinin zayıf ulaştığı uzak düğümler arası bağlantı
   kurmak) bu. Hub'lar zaten herkese yakın (küçük R_uv/B_uv), yeni kenar toplam direnci pek
   düşürmez. Doğru sağlık kontrolü olarak **skor vs. hop-mesafesi** korelasyonu eklendi
   (sürücü-merkezli adaylarda +0.17, beklenen pozitif yön). Bu bulgu, tezin kendi mekanizmasıyla
   (k=3 shortcut'ların "kör nokta" — çevresel/uzak — bölgeleri hedeflemesi) doğrudan örtüşüyor.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `experiments/effective_resistance.py` | güncellendi | `resistance_and_biharmonic_sq`, `shortcut_score`, `naive_dense_resistance_and_biharmonic` eklendi |
| `experiments/shortcut_scoring.py` | yeni | Aday üretimi (sürücü-merkezli BFS + rastgele), skorlama, histogram, top-10, sağlık kontrolü |
| `tests/test_er.py` | güncellendi | B_uv²/ΔR_tot doğruluk testi eklendi (5/5 test geçiyor) |
| `results/shortcut_scores.md` | yeni | Skor dağılımı, histogram, top-10 semantik inceleme, düzeltilmiş sağlık kontrolü |
| `tasks/plan.md`, `tasks/todo.md` | güncellendi | Task 2.2 işaretlendi, hub-korelasyon bulgusu belgelendi |

### Açık kalan (Task 2.2)

- Skor-hop korelasyonu (+0.17) pozitif ama zayıf — muhtemelen farklı çapa (anchor) sürücülerin çok
  farklı ölçeklerde skorlar üretmesinden (cross-anchor gürültü) kaynaklanıyor; anchor-başına
  korelasyon hesaplanıp ortalanırsa daha temiz bir sinyal çıkabilir — Faz 3'te ihtiyaç olursa
  gözden geçirilebilir, şu an Task 2.2'nin kabul kriterleri için yeterli kanıt var (semantik
  inceleme + doğru yönlü korelasyon).

---

## 2026-08-31 (devam) — Task 3.1: Shortcut enjeksiyon mekanizması

**Durum:** ✅ Tamamlandı (hedef makine) — Faz 3 / ANA DENEY başladı

### Yapılanlar

1. **İki gerçek belirsizlik netleştirildi (kullanıcıyla, `AskUserQuestion`):**
   - Plan.md'nin atfettiği **`§11.3` bölümü belgede hiç yoktu** (belge yalnızca §0-9). "Eklenen
     kenarda yol çokluğu + ilişki-tipi kompozisyonu kodlanıyor" kriteri için 3 seçenek sunuldu.
     Kullanıcı notu: "ablasyon olarak test ederiz en son" → metadata olarak kaydedilir/loglanır,
     GNN'e (model.py) beslenmez (D1 korunur), ileride ablasyon için hazır.
   - **D7'nin korelasyon bileşeni** matematiksel olarak açık değildi. Önerilen tanım (tip-seviyesi
     Pearson korelasyonu + v'nin z-skorlu değeriyle ağırlıklandırma) kullanıcı tarafından onaylandı.

2. **"Cheng & Luo" kaynağı bulundu** (plan.md'de tam atıf yoktu) — Yao Cheng & Siqiang Luo,
   "What Makes a Desired Graph for Relational Deep Learning?" (2026, arXiv:2606.08491), Eq.7:
   `E_2hop = {(u_a,u_p) | ∃u_b: (u_a,u_b)∈E_r1 ∧ (u_b,u_p)∈E_r2}`. Bu formül birebir uygulandı.

3. **`experiments/shortcut_injection.py` yazıldı:**
   - `find_k_hop_candidates`: k∈{2,3} için ilişki-tipinden bağımsız k-hop aday üretimi (yol
     çokluğu + ilişki-tipi dizisi metadata'sıyla)
   - `er_topm`: Task 2.1/2.2'nin `ΔR_tot` skorunu yeniden kullanıyor
   - `semantic_topm`: kosinüs (untrained `HeteroEncoder` çıktısı, tüm node type'lar için ortak
     boyutlu) + tip-seviyesi train-korelasyonu
   - `hybrid_topm`: ikisinin eşit ağırlıklı birleşimi

4. **`tests/test_injection.py` yazıldı, 7/7 test geçti:**
   - `test_k2_none_matches_cheng_luo_eq7` — Eq.7'nin doğrudan (kütüphanesiz) uygulanışıyla
     **tam eşleşme** (30 rastgele anchor üzerinde)
   - `test_er_topm_adds_exactly_m_edges` — tam olarak m=100 kenar
   - `test_no_leakage_correlation_uses_train_only` — kod incelemesi (yalnızca `get_table("train")`
     çağrılıyor, `"val"`/`"test"` string'i hiç geçmiyor) + determinizm kontrolü
   - Diğerleri: öz-döngü yok, yol çokluğu/ilişki-tipi doğru kodlanıyor, semantic/hybrid uçtan uca

5. **🚩 Ölçek bulgusu (gerçek deney ölçeğinde, 857 sürücü anchor):**
   - `k=2, filtre=none` (V1, Cheng&Luo): **30.584 aday**, 0.1 sn — makul
   - `k=3, filtre=none` (V2, naif derinleştirme): **3.867.463 aday**, 17.8 sn — orijinal grafın
     (~340K kenar) 11 katı. Task 0.2'nin "816 ortalama aday/sürücü" tahminiyle mertebe olarak
     tutarlı, plan.md'nin R5 riskinin somut kanıtı. Task 3.2'de V2'nin bu haliyle mi eğitileceği
     yoksa örneklenip mi kullanılacağı ayrıca değerlendirilmeli.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `experiments/shortcut_injection.py` | yeni | k-hop aday üretimi, 4 filtre stratejisi, `inject_shortcuts` ana fonksiyonu |
| `tests/test_injection.py` | yeni | 7 birim test (Cheng&Luo eşdeğerliği, top-m, sızıntı, vb.) |
| `tasks/plan.md`, `tasks/todo.md` | güncellendi | Task 3.1 işaretlendi, iki netleştirme + ölçek bulgusu belgelendi |

### Açık kalan

- (Task 3.2'de çözüldü/devam ediyor — bkz. aşağıdaki oturum kaydı)

---

## 2026-08-31 gecesi → 2026-09-01 — Task 3.2: Varyant matrisi (V0-V5), gece boyu unattended koşu

**Durum:** ✅ TAMAMLANDI — 30/30 koşu başarılı, ~8.7 saat, hiçbir hata-kurtarma mekanizması
tetiklenmedi (30 koşu da ilk denemede geçti). **★ Karar Noktası'nın nihai stratejik kararı
(dur/pivot/devam) insan onayına bırakıldı — bu oturumda henüz verilmedi.**

### Yapılanlar

1. **Kullanıcı sorusu:** "3.87M adayın tamamını kullanarak uzun süreli bir koşu yapacağız,
   darboğaz var mı, şu an olduğu gibi çalışmasını istiyoruz (optimizasyon sonraya)." Tahmin
   yerine gerçek smoke test yapıldı — doğru karar oldu, çünkü **iki ayrı ciddi engel bulundu:**

2. **🚩 Engel 1 — V1 VE V2 GPU OOM verdi (varsayılan batch_size=512'de).** Kök neden: shortcut
   kenarları `races`/`constructors` gibi zaten yüksek-dereceli hub tiplerine bağlanınca,
   disjoint örnekleme (Task 1.1'in tasarımı — her tohum sürücü kendi ayrık alt-grafını alır)
   her tohumun o hub'ın TÜM native komşuluğunu bağımsız olarak yeniden keşfetmesine yol açıyor.
   Gerçek ölçüm: **V1 (yalnızca 30.584 kenar, k=2) → 3.041.600 düğüm/batch**, V2 (3.87M kenar,
   k=3) → 918.267 düğüm/batch. V1'in DAHA AZ kenarla DAHA BÜYÜK patlaması önemli bir ders:
   patlama kenar SAYISINA değil, hangi TİPLERE bağlandığına bağlı (races/constructors gibi
   zaten-hub olan tiplere shortcut, results/standings gibi daha "yaprak" tiplere shortcuttan
   çok daha tehlikeli). Kullanıcı onayıyla çözüldü: batch_size küçültme (V1→16 [2.88 GB],
   V2→64 [4.34 GB], ikisi de ölçülüp doğrulandı).

3. **🚩 Engel 2 — ER/semantik filtreleme (top-m seçmeden önce) TÜM adayları puanlıyordu.**
   3.87M aday × ~2.3 ms/sorgu ≈ **150 dakika, V3 ve V5'in her biri için ayrı ayrı** (~5 saat
   toplam). Vektörize etmeye çalışıldı — SuperLU'nun `.solve()`'una dense çok-RHS matrisi
   verildi (73988×5000, 2.96 GB) — bu İŞE YARAMADI, 7.2 ms/sorguya çıkardı (2.3ms'den YAVAŞ) —
   dense RHS'nin bellek bant genişliği maliyeti, batching'in kazanmaya çalıştığı Python
   overhead'inden fazla çıktı. Kullanıcıya net rakamlarla durum anlatıldı: ~6.5 saat toplam
   tahmini süre, plan.md'nin D4 kararının (şema-seviyesi/örneklenmiş tarama) tam bu senaryo
   için var olduğu hatırlatıldı, örnekleme önerisi sunuldu.

4. **Kullanıcı kararı: TAM/örneklemesiz taramaya devam — bilinçli olarak D4'ün kısayolunu
   atlıyoruz.** Gerekçe (kullanıcının kendi ifadesiyle): "günün sonunda optimizasyon ile
   hedeflediğimiz mutlak peak noktasını bir kez görelim yeter, bu sayede optimizasyonumuzu
   daha nokta atışı yapabiliriz." Yani şu anki koşu bir REFERANS/ÜST SINIR ölçümü — sonraki
   turlarda örneklemeli hızlandırma (D4'e dönüş) bu referansa göre kalibre edilecek. Ayrıca:
   zaman sınırı yok, hata çıkarsa onay beklemeden plana sadık kalarak çözülmesi, ve **hiçbir
   `rm` komutu çalıştırılmaması** talimatı verildi.

5. **`experiments/graph_with_shortcuts.py` yazıldı** — Task 3.1'in `ShortcutEdge` listesini
   resmi `HeteroData`'ya (`run_baseline.py`'nin `data`'sı) enjekte ediyor, `f2p_`/`rev_f2p_`
   kuralıyla tutarlı yeni edge_type'lar ekleyerek. `model.py`'ye hiç dokunmuyor — HeteroGraphSAGE
   `data.edge_types`'ı dinamik okuyor (D1 korunuyor).

6. **`experiments/run_variants.py` hataya-dayanıklı hale getirildi** (unattended gece koşusu
   için, kullanıcı onayıyla): OOM'da otomatik `batch_size` yarılama + yeniden deneme (3x); bir
   varyant tamamen başarısız olursa hata loglanıp bir sonraki varyanta geçilir (tüm koşu
   durmaz); her varyant sonrası `results/variants_partial.json`'a anında ara-kayıt (script
   kesilirse sonuçlar kaybolmaz); hiçbir dosya silinmiyor.

7. **Koşu ilk denemede başlatıldı** (`run_in_background`) ve **~10 dakika sonra sessizce
   öldürüldü** — `status: killed`. Kök neden: Bash tool'un arka plan mekanizması, "arka planda"
   çalışmasına rağmen `timeout` parametresine (600.000 ms = 10 dk) tabiymiş; dokümantasyon
   "10 dakikaya kadar" diyordu ama bunun arka plan görevleri için de geçerli bir ÜST SINIR
   olduğu bu olayla öğrenildi. **Düzeltme:** İşlem, `PowerShell Start-Process` ile tamamen
   ayrık (detached) bir Windows süreci olarak (`-RedirectStandardOutput`/`-RedirectStandardError`
   ile log dosyalarına yönlendirilerek) yeniden başlatıldı — bu, herhangi bir tool oturumu/
   timeout'undan tamamen bağımsız, gerçekten "unattended" bir çalışma sağladı. Bu sefer sorunsuz
   tamamlandı.

8. **8.7 saat sonra (2026-09-01 sabahı) tüm 30 koşu tamamlandı.** Sonuçlar (`results/
   variants_table.md`):

   | # | Varyant | k | Filtre | Test AUROC (ort±std) | Eğitim/seed |
   |---|---|---|---|---|---|
   | V0 | Baseline | — | — | 0.7853 ± 0.0233 | 26.4 sn |
   | V1 | Cheng & Luo taklidi | 2 | none | **0.8034 ± 0.0203** ⭐ en yüksek | 592.7 sn |
   | V2 | Naif derinleştirme | 3 | none | 0.7773 ± 0.0310 | 829.2 sn |
   | V3 | ER-filtreli | 3 | er_topm (m=250) | 0.7899 ± 0.0278 | 27.7 sn |
   | V4 | Semantik-filtreli | 3 | semantic_topm (m=250) | 0.7745 ± 0.0378 | 29.4 sn |
   | V5 | **Hibrit** | 3 | hybrid_topm (m=250) | 0.7763 ± 0.0282 | 29.2 sn |

   Setup süreleri (ER/semantik puanlama, tek seferlik) ölçülen tahminlerle mertebe olarak
   tutarlı çıktı: V3 setup=9753.9 sn (~163 dk), V4 setup=2477.3 sn (~41 dk, semantik daha
   ucuz), V5 setup=11580.8 sn (~193 dk, ER+semantik ikisi birden).

9. **★ Karar Noktası — plan.md'nin kendi karar tablosu mekanik olarak uygulandı:**
   `V5 (0.7763) < V1 (0.8034)` → tablonun **"DUR ve yeniden düşün — skorlama kriteri yanlış
   olabilir"** satırına düşüyor. V5 vs V1 farkı (-0.0271) havuzlanmış std'nin (0.0347) altında,
   yani istatistiksel olarak anlamlı değil. Ek olarak **H2 de sağlanmıyor**: V5 (0.7763) ≈ V2
   (0.7773) — seçimin (ER+semantik filtreleme), filtresiz derinleştirmeye göre ölçülebilir bir
   katkısı yok. H1 de sağlanmıyor: V5 ne V0'ı ne V1'i geçebiliyor.

10. **Metodolojik bir confound tespit edilip kullanıcıya bildirildi, kullanıcı kabul etti.**
    V1 (bs=16, epoch başına 85 batch) ve V2 (bs=64, 22 batch), OOM krizleri yüzünden V0/V3/
    V4/V5'in kullandığı bs=512'den (epoch başına ~3 batch) çok farklı bir rejimde eğitildi —
    bu, D5'in ("her fazda tek değişken değişir") ihlali ve V1'in görünen üstünlüğünün shortcut
    mekanizmasından değil, basitçe çok daha fazla gradyan güncellemesinden kaynaklanabileceği
    anlamına gelebilir. **Kullanıcı bu etkiyi olası görmüyor** ve sonuçları bu haliyle nihai
    kabul etti (2026-09-01) — tartışılmadı, tek seferlik bir uyarı olarak kayıtlara (plan.md,
    todo.md) düşüldü.

### Değiştirilen / oluşturulan dosyalar

| Dosya | İşlem | Ne için |
|---|---|---|
| `experiments/graph_with_shortcuts.py` | yeni | ShortcutEdge listesini resmi HeteroData'ya enjekte eder |
| `experiments/run_variants.py` | güncellendi | Hataya dayanıklı hale getirildi (OOM retry, partial save, varyant-atlama) |
| `results/variants.json`, `results/variants_table.md`, `results/variants_partial.json` | yeni | Task 3.2'nin nihai çıktıları |
| `tasks/plan.md`, `tasks/todo.md` | güncellendi | İki engel, arka-plan-öldürme olayı, nihai sonuçlar, Karar Noktası'nın mekanik uygulaması, confound notu belgelendi |

### Açık kalan

- **★ Karar Noktası'nın nihai stratejik kararı (dur/pivot/devam/genişlet) insan onayı
  bekliyor.** Mekanik tablo "DUR" diyor ama bu bir öneri, kesin hüküm değil — plan.md'nin
  kendi sözleriyle "duygusal karar vermemek" için konmuş bir referans noktası.
- Bu koşunun sonuçları (özellikle V3/V5'in setup süreleri) bir REFERANS/ÜST SINIR niteliğinde
  — ileride D4'ün örnekleme kısayoluyla (aday havuzunu 3.87M'den örn. 50K'ya indirerek) ne
  kadar hız kazanılıp ne kadar sonuç kalitesi kaybedildiği bu referansla karşılaştırılabilir.
- `compute_type_correlations` içinde `find_k_hop_candidates`'ın gereksiz yere iki kez
  çağrıldığı fark edildi (bir kez `inject_shortcuts`'ta, bir kez semantik skorlama için) —
  k=3'te ~18 sn'lik önemsiz bir tekrar maliyeti, düzeltilebilir ama şu an bloklayıcı değil.
- **Ders (gelecekteki uzun/unattended koşular için):** Bash tool'un `run_in_background`
  mekanizması ~10 dakikalık bir üst sınıra tabi — bundan uzun sürmesi beklenen işler için
  baştan `PowerShell Start-Process` (tam ayrık OS süreci) kullanılmalı, `run_in_background`
  yalnızca kısa/orta süreli işler için güvenilir.

---

## 2026-09-01 — Faz 3.5: Confound doğrulama görevleri planlandı ve kodlandı (M2, koşu YOK)

**Durum:** ⬜ Kod hazır, **hedef makinede koşulmayı bekliyor**

### Bağlam

Kullanıcı, hedef makinede tamamlanan Faz 1-3 sonuçlarının bağımsız bir incelemesini istedi.
Tüm kod tabanı (2.699 satır) ve tüm `results/` çıktıları okundu.

### Mühendislik değerlendirmesi — sağlam

- **Task 2.1 (ER):** `permc_spec="MMD_AT_PLUS_A"` bulgusu (460× fill-in → 110×, 773× hızlanma)
  ve Foster teoremi doğrulaması (1.38×10⁻¹⁵ bağıl hata) bu projenin en güçlü iki teknik sonucu.
- **Task 1.1 (baseline):** Yanlış referans (leaderboard'un tek koşusu) tespit edilip makale
  değeriyle değiştirilmesi doğru bir bilimsel refleksti.
- Testler (5/5 ER, 7/7 injection), sızıntı koruması, hataya dayanıklılık mekanizmaları yerinde.

### 🚩 Üç bulgu — "DUR" hükmünün dayanağını zayıflatıyor

1. **Hiçbir fark istatistiksel olarak anlamlı değil.** 6 varyant 0.7745–0.8034 arasında,
   std'ler 0.020–0.038. V5−V1 = −0.0271 < havuzlanmış std 0.0347. Bu "filtreleme zarar
   veriyor" değil, **"hiçbir varyant ayırt edilemiyor"** demek. R3 gerçekleşmiş.
2. **batch_size confound'u karar tablosunun eşiğini vuruyor.** V1 bs=16 → 850 gradyan
   güncellemesi; V0/V3/V4/V5 bs=512 → 30 güncelleme (**28 kat**). V1 tam da "V5 < V1 → DUR"
   satırının eşiği. Bu, Task 3.2'de "kayıt için not" olarak kapatılmıştı — ancak kapatılmış
   olması hakemin sormayacağı anlamına gelmiyor.
3. **m=250 bütçesi karşılaştırmayı adil olmaktan çıkarıyor.** V1: 30.584 kenar, V3–V5: 250.
   74K düğümlü grafta 250 kenar topolojik olarak görünmez — ölçülen "filtreleme kötü" değil,
   **"bütçe çok küçük"** olabilir.

### Yapılanlar

1. **`tasks/plan.md`:** Yeni **Faz 3.5** bölümü (Task 3.4 + 3.5), üç bulgunun gerekçesi,
   koşudan ÖNCE sabitlenmiş yorum tabloları. Karar Noktası **askıya alındı**. Task 3.2'nin
   "kapatıldı" notu, gerekçesiyle **yeniden açıldı**. Riskler tablosuna **R10** (confound'lu
   karşılaştırma) ve **R11** (istatistiksel güç yetersizliği) eklendi — ikisi de "GERÇEKLEŞTİ".
2. **`tasks/todo.md`:** Faz 3.5 görevleri, askıya alınmış Karar Noktası. **H1 ve H2, ❌'ten
   ⚠️ AÇIK'a çevrildi** — ikisi de confound'lu bir karşılaştırmadan okunmuştu; bir hipotezi
   yanlış sebeple reddetmek, kabul etmek kadar hatalıdır.
3. **`experiments/verify_confounds.py` (yeni, 460 satır):**
   - **Task 3.4:** V0 @ bs=16 — C1'i tek başına izole eder
   - **Task 3.5:** V5 @ m=30.584, bs=16 — C1 ve C2'yi **aynı anda** kapatır (ayrı ayrı
     kapatmak D5'i yine ihlal ederdi)
   - **Skor cache'i (`results/_scores/*.npz`):** Puanlama tüm 3.87M adayı tarıyor ama top-m
     kesimi SONRA geliyor → m'i büyütmek puanlama maliyetini artırmıyor. Cache anahtarı
     (k, filtre, anchor kümesi) hash'i. `.npz` formatı bilinçli: tuple listesi 0.57 GB,
     NumPy dizileri ~62 MB.
   - `argpartition` ile kısmi top-m (3.87M tam argsort yerine)
   - Yorum tabloları **mekanik olarak** uygulanıyor; belirsiz sonuç (iki referansın ortasına
     düşme) ayrıca işaretleniyor
   - `run_variants.py`'nin hata sözleşmesi korundu: OOM retry, ara-kayıt, dosya silme yok
4. **`experiments/graph_with_shortcuts.py`:** Aynı `(k, dst_type)` için ikinci enjeksiyon
   artık **sessizce üzerine yazmak yerine hata veriyor** — Task 3.3'ün m-sweep'i `data`'yı
   yeniden kullanırsa bu sessiz bir veri kaybı olurdu.

### Doğrulama (M2'de, ağır bağımlılık gerektirmeyen mantık parçaları)

- Top-m seçimi: m ∈ {1, 250, 30584, N, N+10, None} için uzunluk/sıralama/doğruluk/çift-eşleşmesi ✅
- Cache anahtarı: anchor içeriği/uzunluğu/k/filtre değişince anahtar değişiyor ✅
- Yorum tabloları: 5 + 4 senaryo, hepsi beklenen hükmü veriyor ✅
- Rapor üretimi: tam başarı + kısmi başarısızlık senaryoları ✅
- `py_compile` ✅

**Koşulmadı** — bu makine M2, deneyler hedef makinede (Windows/ROCm) yapılıyor.

### Hedef makinedeki agent için çalıştırma talimatı

```powershell
Start-Process -FilePath ".venv\Scripts\python.exe" `
    -ArgumentList "experiments\verify_confounds.py" `
    -RedirectStandardOutput "confound_run.log" `
    -RedirectStandardError "confound_run.err" -NoNewWindow
```

⚠️ `run_in_background` KULLANMAYIN — Task 3.2'de ~10 dk'da sessizce öldürdüğü öğrenildi.
Beklenen süre: ~1.5 saat (skor cache'i varsa) / ~4.5 saat (yoksa).

### Açık kalan

- **Task 3.4 ve 3.5 koşulmalı.** Sonuçları `results/confound_check.{json,md}`'ye yazılacak,
  yorum tabloları otomatik uygulanacak.
- Task 3.3'ün sweep aralığı, Task 3.5'in bulgusuna göre üst uca genişletilmeli (m=250 çok küçük).
- `compute_type_correlations` içindeki tekrarlı `find_k_hop_candidates` çağrısı hâlâ duruyor
  (~18 sn × tablo sayısı) — cache sayesinde artık yalnızca ilk puanlamada ödeniyor.

---

## 2026-09-01 (devam) — Faz 3.5: Task 3.4 + 3.5 hedef makinede koşuluyor

**Durum:** ✅ TAMAMLANDI (2026-09-01, hedef makine) — sonuçlar aşağıda

### 🚩 Bulunan hata — `evaluate_task`'ın HF Hub bağımlılığı tekrarlanan biçimde askıda kalıyor

İlk üç çalıştırma denemesinin **hepsinde**, tam olarak seed 5'te (her denemede aynı nokta)
süreç sessizce donuyor: CPU kullanımı 0'a düşüyor, `evaluate_task()` (relbench.submit),
tahmin CSV'sini yazdıktan sonra RelBench'in HuggingFace Hub'da barındırılan test setini
**her seed çağrısında yeniden** ağdan doğruluyor (`_fetch_eval_files` → `snapshot_download`).
İlk denemede bağlantı `CloseWait` durumunda asılı bulundu (`netstat`/`Get-NetTCPConnection`
ile doğrulandı); `HF_HUB_OFFLINE=1` ortam değişkeni bile ikinci denemede sorunu çözmedi
(muhtemelen kütüphane offline modda bile bir ağ/lock kontrolüne düşüyor). Üçüncü denemede
`evaluate_task()`'ın kendisi CPU'suz beklemede yakalandı (tahmin CSV'si zaten diske yazılmıştı).

**Kalıcı düzeltme (`experiments/run_baseline.py`):** `write_prediction_table` + Hub-tabanlı
`evaluate_task()` roundtrip'i kaldırıldı, yerine doğrulama kümesi için zaten kullanılan
**yerel** yöntem kondu: `task.get_table("test", mask_input_cols=False)` +
`task.evaluate(test_pred, test_table)` — tamamen yerel `db`'den, ağ gerektirmez.
**Doğrulama:** Aynı tahmin CSV'si üzerinde iki yöntem karşılaştırıldı — **birebir aynı**
sonuç (`roc_auc=0.7910025606187291`, iki ondalık basamağa kadar değil, tam kayan-nokta
eşitliği). Değişiklik güvenli; bundan sonraki tüm `run_seed()` çağrıları (Task 3.4, 3.5 ve
gelecekteki Task 3.3 sweep'i dahil) artık bu ağ bağımlılığından etkilenmiyor.

### 🚩 Kendi hatam — mevcut (commit'lenmiş) `verify_confounds.py`'ın üzerine yazıldım

`evaluate_task` sorununu araştırırken, `experiments/verify_confounds.py`'ın **zaten var
olduğunu kontrol etmeden** kendi (daha basit, cache-key hash'lemesi ve argpartition
optimizasyonu olmayan) bir sürümünü `Write` ile yazdım. Bu dosya aslında bu oturumun
sıkıştırılmadan önceki bir bölümünde tasarlanıp `4bdffe5` commit'iyle zaten kaydedilmişti
(460 satır — bkz. yukarıdaki "Yapılanlar" bölümü). Yaklaşık 1 seed'lik (~2.5 dk) hesaplama
kaybı dışında veri kaybı olmadı — `git checkout 4bdffe5 -- experiments/verify_confounds.py`
ile orijinal geri getirildi. **Ders:** var olması muhtemel bir dosyayı `Write` ile
oluşturmadan önce `git log -- <dosya>` veya bir `Read` denemesiyle kontrol et, özellikle
uzun bir oturumda (context sıkıştırması, önceki turlarda yapılan işi gizleyebilir).

### Kronoloji (bu koşu için)

1. Deneme 1: seed 1-4 tamam, seed 5'te ağ bağlantısı `CloseWait`'te asılı — süreç
   sonlandırılıp yeniden başlatıldı.
2. Deneme 2 (`HF_HUB_OFFLINE=1` ile): aynı noktada yine asılı kaldı — sorun ortam
   değişkeniyle çözülemedi.
3. Kök neden bulundu ve `run_baseline.py` düzeltildi (yukarıda), doğrulandı.
4. Düzeltmeyi test ederken yanlışlıkla `verify_confounds.py`'ın üzerine yazıldım (yukarıda) —
   fark edilip orijinal commit'ten geri getirildi.
5. Doğru script + düzeltilmiş `run_baseline.py` ile yeniden başlatıldı — 5. denemede de aynı
   noktada (seed 5) donma tekrarlandı; bu kez `gc.collect()`/`torch.cuda.empty_cache()` seed'ler
   arasına eklendi (`run_variants.run_seed_with_oom_retry`), RAM seed 2→4 arası sabit kaldı ama
   seed 5 yine ~4 GB'lık ani bir sıçramayla dondu.
6. **Kullanıcı talimatıyla izolasyon testi:** seed=5, önceki 4 seed OLMADAN taze bir süreçte
   çalıştırıldı → **159.6 sn'de sorunsuz tamamlandı** (test_auroc=0.8024). Bu, sorunun seed'in
   kendi verisinde/örneklemesinde DEĞİL, önceki seed'lerin süreçte bıraktığı (Python/CUDA
   GC'sinin göremediği) birikimde olduğunu kanıtladı.
7. **Kalıcı çözüm — her seed AYRI bir OS sürecinde:** `experiments/run_single_seed.py` (yeni)
   tek bir seed'i çalıştırıp `RESULT_JSON:{...}` satırı basıyor; `verify_confounds.py`'nin
   `run_configuration`'ı artık `run_seed_isolated()` ile her seed'i `subprocess.run(...,
   timeout=1800)` üzerinden ayrı bir Python süreci olarak çağırıyor (zaman aşımı/başarısızlıkta
   batch_size yarılanıp yeniden dener, `run_variants.py`'nin OOM-retry sözleşmesiyle aynı ruhta).
   `build_fresh_data`/`add_shortcuts_to_data`/`rb.data` ataması artık ana süreçte DEĞİL, her
   alt süreç kendi `data`'sını kuruyor (~15 sn ek yük/seed, kabul edilebilir).
8. **İkinci hata — Windows kod sayfası uyumsuzluğu:** `subprocess.run(text=True)` varsayılan
   olarak sistem yerel kod sayfasını (`cp1254`, Türkçe Windows) kullanıyor; alt sürecin UTF-8
   çıktısı (emoji, tqdm ilerleme çubukları) `UnicodeDecodeError`'a yol açtı (bir arka plan
   okuyucu iş parçacığında, sessizce — ana süreç görünürde devam ediyor gibiydi ama çıktı
   kayboluyordu). `encoding="utf-8", errors="replace"` eklenerek düzeltildi.
9. **Task 3.4 ve 3.5 ikisi de başarıyla tamamlandı (2026-09-01):** Alt süreç izolasyonu
   çözümü her iki konfigürasyonda da (10 seed toplam) sorunsuz çalıştı, hiç donma olmadı.

### Sonuçlar

| Konf. | Test AUROC (ort±std) | Eğitim/seed | Not |
|---|---|---|---|
| V0_bs16 (Task 3.4) | 0.7994 ± 0.0187 | 144.5 sn | 5/5 seed izole süreçte, sorunsuz |
| V5_fair_budget (Task 3.5) | 0.7983 ± 0.0246 | 180.1 sn | m=30.584, bs=16 — V1 ile birebir bütçe |

- **Task 3.4 hükmü: `BATCH_SIZE_ACIKLIYOR`.** `V0@16` (0.7994), `V1`e (0.8034)
  `V0@512`den (0.7853) **3.6× daha yakın** — V1'in Task 3.2'deki üstünlüğü shortcut
  mekanizmasından değil, batch_size'dan (28× fazla gradyan güncellemesi) geliyormuş.
  🚩 "V5 < V1 → DUR" hükmü GEÇERSİZ, eşik V1 yerine V0@16 alınmalı.
- **Task 3.5 (adil karşılaştırma, m VE bs eşit):** `V5@30584 (0.7983±0.0246)` vs
  `V1 (0.8034±0.0203)` → fark **-0.0050**, havuzlanmış std **0.0319** →
  **istatistiksel olarak anlamlı DEĞİL**. H1 ❌ (ama anlamsız fark), H2 ✅ (yönsel,
  V2'nin 0.7773'ünü geçiyor, anlamlılık testi yok).
- **Mekanik sonuç: plan.md'nin karar tablosunun "V5 ≈ V1 ≈ V0 → GENİŞLET" satırı** —
  "V5 < V1 → DUR" satırı DEĞİL. Task 3.2'nin ham (confound'lu) ölçümü yanlış satıra
  düşürmüştü; adil ölçüm "filtreleme kötü" değil, **"5 seed/231 pozitif örnekle hiçbir
  varyant istatistiksel olarak ayırt edilemiyor"** gösteriyor (R3/R11'in öngördüğü güç
  sorunu gerçekleşti). `tasks/plan.md` (★ KARAR NOKTASI) ve `tasks/todo.md` bu sonuca
  göre güncellendi. Nihai stratejik karar (TAM GAZ/PİVOT/GENİŞLET/DUR) kullanıcıya
  bırakıldı — bu yalnızca tabloların mekanik uygulanışı.
- Skor cache'i yazıldı (`results/_scores/scores_k3_hybrid_topm_*.npz`, 176 dk puanlama) —
  Task 3.3'ün m-sweep'i artık saniyeler içinde farklı `m` değerlerini deneyebilir.

### Değiştirilen / oluşturulan dosyalar

- `experiments/run_baseline.py`: `evaluate_task` (HF Hub) → yerel `task.evaluate` (ağ
  bağımlılığı kaldırıldı, doğrulandı: birebir aynı sonuç)
- `experiments/run_single_seed.py` (yeni): tek seed'i ayrı süreçte çalıştırır
- `experiments/verify_confounds.py`: seed döngüsü artık `run_seed_isolated()`
  (subprocess-tabanlı) kullanıyor; `encoding="utf-8"` eklendi
- `experiments/run_variants.py`: `run_seed_with_oom_retry`'ye `gc.collect()` eklendi
  (yeterli olmadı ama zararsız, gelecekte `run_variants.py` da subprocess-tabanlı
  hale getirilebilir — bkz. Açık kalan)
- `results/confound_check.json`, `results/confound_check.md`: nihai sonuçlar

### Açık kalan

- `run_variants.py` (Task 3.2'nin kod tabanı) hâlâ in-process seed döngüsü kullanıyor —
  Task 3.2 zaten 30/30 seed'de başarıyla tamamlandığı için dokunulmadı, ama Task 3.3'ün
  m-sweep'i (birden fazla `m` × birden fazla seed) bu yolu kullanırsa aynı birikim riskini
  taşıyabilir. Task 3.3'e başlamadan önce `run_seed_isolated` deseni oraya da taşınmalı.
- Nihai stratejik karar (★ KARAR NOKTASI) kullanıcıdan bekleniyor.

---

## 2026-09-02 — Kullanıcı kararı: GENİŞLET → Faz 6 (RelBench'in 7 veri setinin tamamı)

**Durum:** 🔄 Devam ediyor — ilk deneme RAM'den donmuş, kök nedeni bulunup düzeltildi, yeniden başlatılıyor

### Kullanıcı kararı

"genişleteceğiz, relbench makalesinde yer alan tüm verisetlerini kullanıp tekrarlayacağız
bu çalışmayı... çalışma stratejimizi değiştirme... günlerce sürebilir önemli değil, ilk
olarak push at ve sonra çalışmaya başla, ardından gece boyu unattended şekilde çalıştırmaya
başlayacağız". Yöntem/varyant matrisi (V0-V5) DEĞİŞMEDİ, kapsam 7 veri setine genişledi.

### Yapılanlar (ilk tur — kod altyapısı)

1. RelBench'in 7 makale veri seti doğrulandı (`stanford-star/relbench-v1` HF deposu):
   rel-amazon, rel-avito, rel-event, rel-f1 (✅ zaten tamam), rel-hm, rel-stack, rel-trial.
   Her biri için driver-top3'ün rolünü oynayacak bir ikili-sınıflandırma görevi seçildi.
2. **Ölçek uyarısı bulundu:** rel-event 41.3M, rel-avito 20.7M, rel-hm 16.7M satır —
   rel-f1'den (74K) 220-560× büyük. `run_baseline.py`/`effective_resistance.py`/
   `shortcut_injection.py` `RDL_DATASET`/`RDL_TASK` ortam değişkenleriyle parametrize
   edildi; `graph_with_shortcuts.py`'deki hardcoded "drivers" `src_table` parametresine
   çevrildi.
3. **`anchor_utils.select_anchors`** eklendi — D4'ün orijinal (rel-f1'in tam taramasıyla
   bilinçli atlanmış) varsayılanına dönüş: anchor sayısı 1000'e sınırlı, sabit-seed'li
   örnekleme. rel-f1'de `n=857<=1000` olduğu için TÜMÜ kullanılır (davranış değişmez).
4. **`warm_score_cache.py`** (yeni) — ER/semantik skor ısıtmasını zaman-aşımlı ayrı bir
   süreçte çalıştırır (4 saat üst sınır).
5. **`run_multi_dataset.py`** (yeni, orkestratör) — 6 yeni veri setini boyuta göre ARTAN
   sırayla işler (kullanıcı: "sabah ilk sonuçları görmüş oluruz"), her seed AYRI bir OS
   sürecinde (Faz 3.5'in `run_seed_isolated` deseni), rel-f1'in mevcut sonuçlarını
   yeniden koşmadan birleştirilen tabloya alır.
6. rel-f1 üzerinde regresyon testi yapıldı (V0 ve k=2/filter=none, anchor-capping ile) —
   sonuçlar önceki koşularla aynı mertebede, parametrizasyon davranışı bozmadı.
7. **Commit + push edildi** (`3c3ea34`), ardından `run_multi_dataset.py` `Start-Process`
   ile arka planda başlatıldı.

### 🚩 Gece boyu makine RAM'den kilitlendi — kullanıcı süreci elle sonlandırdı

Sabah (2026-09-02, 08:02) oturuma başka bir makineden devam edildiğinde hiçbir python
süreci çalışmıyordu, log dosyaları neredeyse boştu. **Kullanıcı:** "sen dün bunu
yaptığında gece boyu bilgisayar dondu ve ram kullanımı %100'deydi, hiçbir şey
göremiyordum, ben de process'i terminate ettim." `results/_preds/` altında rel-stack'in
**4 seed'inin CSV'si** vardı (02:29-06:44 arası, ~85 dk/seed) ama `multi_dataset_partial.
json`'a hiçbiri yazılmamıştı — checkpoint yalnızca bir VARYANTIN 5 seed'inin TÜMÜ
bitince yazılıyordu (tasarım açığı).

**Kök neden araştırıldı (körü körüne yeniden başlatılmadı):** rel-stack'in şeması
incelendi — metin-ağır tablolar var: `postHistory.Text` (1.17M satır, ort. 814 karakter),
`posts.Body` (334K satır, ort. 1286 karakter), `comments.Text` (624K satır, ort. 230
karakter) + çok sayıda küçük metin sütunu. GloVe 300d gömme HER metin sütunu × HER satır
için 1200 bayt tutuyor — yalnızca bu tabloların gömme tensörleri **~13 GB'a** çıkıyor
(16 GB'lık makinede, diğer uygulamalarla birlikte pratik olarak imkansız). Anchor
sınırlaması (adım 3) yalnızca shortcut aday üretimini sınırlıyordu, temel graf
materyalizasyonunu (TÜM satırlar) DEĞİL — bu yüzden onunla çözülmemişti.

**Düzeltme:**
- `text_embedder.GloveTextEmbedding`'e `out_dim` parametresi eklendi — 300d çıktı
  blok-ortalamasıyla (rastgele kesme değil) küçültülüyor. `run_baseline.py`/
  `run_variants.py`/`shortcut_injection.py`'deki üç `GloveTextEmbedding` çağrısı
  `RDL_TEXT_DIM` ortam değişkenini okuyacak şekilde güncellendi (varsayılan `None` =
  tam 300d, rel-f1 etkilenmiyor). Cache dizini de boyuta göre ayrıldı (`_txt{DIM}`
  soneki) — eski 300d cache'le çakışma/karışma riski yok.
- `run_multi_dataset.py`: `TEXT_DIM=50` (6× küçültme), `NUM_NEIGHBORS=32` (128'den,
  örnekleme başına tensör boyutu için ek güvenlik payı) her yeni veri seti için
  ortam değişkeni olarak geçiliyor.
- **RAM bekçisi eklendi** (`wait_for_ram`): her alt süreç başlatılmadan önce boş RAM
  kontrol edilir; `MIN_FREE_RAM_GB=3.0`'ın altındaysa 60 sn bekleyip tekrar dener (en
  fazla 30 kez). Tek bir sürecin bellek talebini SINIRLAMAZ, yalnızca zaten kritik
  durumdayken yeni bir süreç eklemeyi engeller — kesin garanti değil, ek güvenlik katmanı.
- **Ara-kayıt sıklaştırıldı:** `run_variant`'a `on_seed_done` callback eklendi — artık
  HER seed sonrası `multi_dataset_partial.json`'a yazılıyor (önceki tasarımın açığı
  kapatıldı — 4 tamamlanmış seed'in kaybolması bir daha olmayacak).

### 🚩 İkinci hata (aynı gün) — PowerShell PATH artık venv'i çözmüyor

Düzeltmeyi doğrulamak için tek-seed RAM testi başlatıldı (`Start-Process -FilePath
"python"`) — **anında** `ModuleNotFoundError: No module named 'torch_frame'` ile
düştü. Kök neden: bu oturum başka bir makineden devam ettiği için PowerShell'in PATH'i
artık `.venv\Scripts`'i içermiyor, `python` bare komutu base Python'a (`Python312\
python.exe`, torch_frame kurulu değil) çözülüyor. **Düzeltme:** `Start-Process
-FilePath`'te bundan sonra HER ZAMAN `.venv\Scripts\python.exe`'nin tam yolu
kullanılacak (PATH'e güvenilmeyecek). `run_multi_dataset.py`'nin kendi içindeki alt
süreç çağrıları (`sys.executable` ile) zaten güvenli — yalnızca dışarıdan ilk
başlatma komutu risk taşıyordu.

### Doğrulama (devam ediyor)

Düzeltilmiş ayarlarla (TEXT_DIM=50, NUM_NEIGHBORS=32) tek bir rel-stack seed'i RAM
izlenerek test ediliyor — sonuç bu bölüme eklenecek.

### 🚩 TEXT_DIM=50 tek başına YETERSİZDİ — adım-adım teşhis, ikinci bir kök neden bulundu

RAM izlenerek koşulan tek-seed testi, 50d'ye rağmen 3 dakikada 7.4→1.07 GB'a düşüp yine
kritikleşti — elle durduruldu (ikinci acil müdahale). Körü körüne tekrar denemek yerine
`experiments/diag_memory.py` (yeni, geçici teşhis scripti) ile adım-adım bellek ölçümü
yapıldı:

| Adım | Süreç belleği (RSS) |
|---|---|
| `load_dataset` | 0.50 GB |
| `get_db()` (metin gömme BAŞLAMADAN ÖNCE, salt ham tablo yükleme) | **4.17 GB** |
| `get_stype_proposal` | 3.09 GB |
| `make_pkey_fkey_graph` (TEXT_DIM=50 ile) | sistemde boş RAM 1.38 GB'a düşene kadar BİTMEDİ |

**Gerçek kök neden GloVe boyutu değil, `get_db()`'nin KENDİSİ** — rel-stack'in bazı
tabloları çok uzun serbest-metin sütunları içeriyor (`postHistory.Text`: 1.17M satır ×
ort. 814 karakter, `posts.Body`: 334K satır × ort. 1286 karakter). Pandas'ta bu tür
sütunlar object-dtype (her satır ayrı Python string nesnesi) tutulduğu için ham veri
TEK BAŞINA GB'larca RAM tutuyor — hiç embedding hesaplanmadan.

**Kullanıcıya bulgu sunuldu, üç seçenek arasından karar istendi** (`AskUserQuestion`):
ciddi mühendislik (tablo-bazlı/parçalı yükleme) / kapsamı küçük veri setleriyle sınırla /
daha agresif küçültme dene / durdur-karar-bekle. **Kullanıcı "ciddi mühendislik"i seçti.**

**Uygulanan çözüm — `trim_large_text_columns` (silme değil, KIRPMA):**
`experiments/run_baseline.py`'ye eklendi — `db.get_db()` döndükten HEMEN sonra, TÜM
object-dtype (metin) sütunları `RDL_MAX_TEXT_LEN` (varsayılan devre dışı, Faz 6'da 200)
karaktere kırpılıyor. Silme değil kırpma tercih edildi: her sütun/görev hâlâ mevcut,
yalnızca ilk N karakterle sınırlı (NLP'de yaygın `max_seq_length` pratiğine benzer) — D7'nin
kosinüs/korelasyon skorlaması hâlâ anlamlı sinyal alıyor. Tablo tablo işlenip her sütun
sonrası eski (kırpılmamış) Seri açıkça silinip `gc.collect()` çağrılıyor (transient
ikiye-katlanmayı tek sütunla sınırlamak için).

**Ek düzeltme — gereksiz ÇİFT `get_db()` yüklemesi bulundu:** `run_single_seed.py` ve
`warm_score_cache.py`'nin ikisi de `import run_baseline as rb` (kendi `get_db()`'sini
modül-seviyesinde tetikliyor) YAPTIKTAN SONRA, filtre gerektiğinde AYRICA kendi
`load_dataset(...).get_db()` çağrılarını yapıyordu — aynı veri setini gereksiz yere İKİ
KEZ RAM'e yüklüyordu. İkisi de `rb.db`'yi (zaten yüklenmiş VE kırpılmış) yeniden
kullanacak şekilde düzeltildi.

**Doğrulama — düzeltmeli teşhis (`diag_memory2.log`):**

| Adım | Süreç belleği (RSS) |
|---|---|
| `get_db()` | 4.42 GB (beklenen, değişmedi) |
| `trim_large_text_columns(200)` sonrası | **1.62 GB** (~%63 azalma) |
| `get_stype_proposal` | 1.35 GB |
| `make_pkey_fkey_graph` **TAMAMLANDI** | **5.64 GB** — sistemde boş RAM tüm süreç boyunca 3-6 GB aralığında kaldı, hiç kritikleşmedi |

`run_multi_dataset.py`'ye `MAX_TEXT_LEN=200` sabiti ve `RDL_MAX_TEXT_LEN` env değişkeni
eklendi (`env_for`'a dahil edildi).

### 🚩 Üçüncü hata (aynı gün) — Windows kod sayfası + PATH birlikte

RAM testini başlatırken `Start-Process -FilePath "python"` **anında**
`ModuleNotFoundError: No module named 'torch_frame'` ile düştü. Kök neden: oturum başka
bir makineden devam ettiği için PowerShell'in PATH'i artık `.venv\Scripts`'i
içermiyordu, `python` bare komutu base Python'a çözülüyordu. **Düzeltme:** bundan sonra
her `Start-Process -FilePath`'te `.venv\Scripts\python.exe`'nin TAM yolu kullanılıyor.
`run_multi_dataset.py`'nin kendi içindeki alt süreç çağrıları (`sys.executable` ile)
zaten güvenliydi — yalnızca dışarıdan ilk başlatma komutu risk taşıyordu.

### Doğrulama — tam uçtan-uca test (devam ediyor)

Materyalizasyon doğrulandıktan sonra tam bir seed'in (10 epoch eğitim dahil) RAM'i
izlenerek çalıştırılması başlatıldı, otomatik kritik-RAM-koruması (1.5 GB altına
düşerse süreç otomatik sonlandırılır) ile. Sonuç bu bölüme eklenecek.

### Değiştirilen / oluşturulan dosyalar (bu tur)

- `experiments/run_baseline.py`: `trim_large_text_columns` eklendi, `RDL_MAX_TEXT_LEN`
  env değişkeniyle tetiklenir
- `experiments/run_single_seed.py`, `experiments/warm_score_cache.py`: çift `get_db()`
  yüklemesi kaldırıldı, `rb.db` yeniden kullanılıyor
- `experiments/run_multi_dataset.py`: `MAX_TEXT_LEN=200` eklendi, `env_for`'a dahil edildi
- `experiments/diag_memory.py` (yeni, geçici teşhis scripti — commit'lenmeyecek/silinebilir)

### Açık kalan

- Tam uçtan-uca (10 epoch) test tamamlanıp doğrulandıktan sonra `run_multi_dataset.py`
  (venv'in tam yoluyla) yeniden başlatılacak.
- `wait_for_ram` + `MAX_TEXT_LEN=200` + `TEXT_DIM=50` kombinasyonu rel-stack'te (4.2M
  satır, en KÜÇÜK kalan veri seti) doğrulandı — rel-event gibi 10× daha büyük veri
  setlerinde yeterli olup olmadığı ayrıca gözlenmeli, gerekirse `MAX_TEXT_LEN` daha da
  düşürülebilir (mekanizma zaten hazır, yalnızca sabit değiştirilir).

## 2026-09-03: Pagefile fix + kök neden bulundu (compute_type_correlations anchor sınırını atlıyordu)

Kullanıcı isteği ("ram yerine disk üzerinden bu işi halletmek istiyorum") üzerine sabit
32-64 GB Windows pagefile kuruldu (`AutomaticManagedPagefile=False`), reboot sonrası
kalıcılığı doğrulandı. `run_baseline.check_ram_or_raise` ve `shortcut_injection._check_ram_or_raise`
artık yalnızca fiziksel RAM'e değil, `psutil.virtual_memory().available + psutil.swap_memory().free`
toplamına bakıyor. `run_multi_dataset.py`'deki eşikler buna göre gevşetildi
(`RAM_GUARD_MIN_GB=0.3`, `MIN_FREE_RAM_GB=1.0`, yeni `MIN_FREE_VIRTUAL_GB=4.0` sanal bellek
kontrolü eklendi — `wait_for_ram` artık hem fiziksel hem sanal belleği kontrol ediyor).

Reboot sonrası devam eden koşuda rel-trial V4_semantic_filtered gerçek bir `MemoryError` ile
düştü (`shortcut_injection.find_k_hop_candidates`, `result.setdefault(...)` satırında). Kök
neden bulundu: `compute_type_correlations`, `find_k_hop_candidates`'ı çağıranın ZATEN
sınırlandırdığı `anchors` listesiyle DEĞİL, `task.get_table("train")`'deki TÜM sürücülerle
(`driver_label.index`) çağırıyordu — `MAX_ANCHORS` bütçesini tamamen atlayıp k=3 için
kombinatorik patlamaya yol açıyordu. **Düzeltme:** `compute_type_correlations`'a `anchors`
parametresi eklendi, verildiğinde `driver_label` bu anchor kümesiyle kesişime indiriliyor;
`inject_shortcuts` artık kendi `anchors`'ını buraya da geçiyor. `tests/test_injection.py`
tam takım (7/7) yeşil, geriye dönük uyumlu (varsayılan `anchors=None` eski davranışı korur).

Düzeltmelerle `run_multi_dataset.py` yeniden başlatıldı (resume mantığıyla, PID değişti);
rel-stack tamamlandı (V0=0.9062±0.0003), rel-trial V0=0.6573±0.0039 tamamlandı,
V4_semantic_filtered şimdi yeni kod ile yeniden deneniyor. Sonuç bu bölüme eklenecek.

## 2026-09-04: Koşu TAMAMLANDI — V0 baseline'lar elde edildi, V4 3 büyük veri setinin hiçbirinde tamamlanamadı

`run_multi_dataset.py` sonunda temiz çıktı (süreç kalmadı, `results/multi_dataset.json` ve
`results/multi_dataset_table.md` yazıldı). Nihai tablo:

| Veri seti | Satır | V0_baseline | V4_semantic_filtered |
|---|---|---|---|
| rel-f1 | 74063 | 0.7853±0.0233 | 0.7745±0.0378 (V1-V5 hepsi tamam, bkz. Faz 3.5) |
| rel-stack | 4247264 | 0.9061±0.0006 | ❌ ATLANDI — gerçek hata (aşağıda) |
| rel-trial | 5434924 | 0.6573±0.0039 | ❌ ATLANDI — 14400s (4 saat) skor-ısıtma zaman aşımı |
| rel-hm | 16664809 | 0.6838±0.0027 | ❌ ATLANDI — 14400s (4 saat) skor-ısıtma zaman aşımı |

**Yeni bulunan hata (rel-stack, V4_semantic_filtered):**
```
ValueError: cannot convert to 'int64'-dtype NumPy array with missing values.
Specify an appropriate 'na_value' for this dtype.
```
Kök neden henüz izlenmedi ama en olası yer `shortcut_injection.build_typed_adjacency`'deki
`table.df[fkey_col].to_numpy(dtype=np.int64)` satırı — rel-stack'in bazı fkey sütunlarında
(nullable/opsiyonel ilişki) `NaN` bulunuyor olabilir, bu rel-f1'de hiç karşılaşılmamış bir
durum (rel-f1'in fkey'leri hep dolu). rel-f1'in küçük ölçeği bu satırı hiç test etmemiş.

**Zaman aşımı (rel-trial, rel-hm):** `warm_score_cache.py` alt süreci 4 saat içinde
bitmedi — `compute_type_correlations` düzeltmesi (anchor sınırına uyma) k=3 kombinatorik
patlamayı ÖNLEDİ (artık `MemoryError` yok) ama semantic embedding + korelasyon hesaplama
hattının geri kalanı bu ölçekte (5.4M ve 16.6M satır) hâlâ çok yavaş — büyük ihtimalle
`compute_initial_embeddings`'in `HeteroEncoder` çalıştırması veya `find_k_hop_candidates`'ın
kendisi (anchor sayısı MAX_ANCHORS=1000 ile sınırlı olsa da, k=3 taraması hâlâ ağır).

**Sonuç durumu:** H1/H2 hipotezinin (ER+semantic-guided k=3 shortcut'ların büyük veri
setlerinde faydası) 3 yeni veri setinde TEST EDİLEMEDİ — yalnızca V0 baseline'lar elde
edildi. rel-f1'deki (Faz 3.5) sonuç tek başına ayakta kalıyor: V4_semantic_filtered orada
V0'dan daha KÖTÜ (0.7745 < 0.7853), V1(cheng-luo, filtresiz)'in en iyisi olduğu (0.8034)
gözlemi hâlâ geçerli. Bu, "genişletme" kararının orijinal amacını (birden fazla veri
setinde karşılaştırma) şu an için karşılamıyor — kullanıcıya bildirilecek, devam etme
kararı (int64/NaN hatasını düzeltip + timeout'u artırıp yeniden mi denemeli, yoksa mevcut
kanıtla mı (yalnızca rel-f1) sonuca varılmalı) kullanıcıya bırakılmalı.

---

## 2026-09-04 — FAZ 6 KAPANIŞ ÖZETİ: tüm bulgular (karar için)

Bu bölüm, Faz 6'nın (çoklu-veri-seti genişletmesi) tüm çalışması bittiğinde ulaşılan
durumun TEK-YERDE özeti. Kullanıcı bu özet üzerinden nasıl ilerleneceğine karar verecek.

### Arka plan / neden buradayız

Faz 1-3.5, yalnızca **rel-f1** üzerinde, effective-resistance (ER) + semantic-guided k=3
shortcut kenarlarının GNN performansına katkısını test etti. Sonuç istatistiksel olarak
belirsizdi. Kullanıcı kararı: **genişlet** — RelBench makalesindeki tüm veri setlerinde
tekrarla, tek bir tabloda topla. Zaman/kaynak kısıtı nedeniyle kapsam sonradan daraltıldı:
en büyük 3 veri seti (rel-avito/rel-amazon/rel-event) tamamen kapsam dışı bırakıldı, geri
kalan 3 yeni veri setinde (rel-stack/rel-trial/rel-hm) yalnızca V0 (baseline) ve
V4_semantic_filtered (semantic-guided k=3, ER'siz — Laplacian hesaplaması büyük graflarda
pratik değil bulunduğu için hybrid_topm yerine kullanıldı) varyantları denendi;
V1/V2 (filtresiz shortcut) de RAM sorunları nedeniyle bu 3 veri setinden çıkarıldı.

### Yol boyunca çözülen altyapı sorunları (artık stabil)

1. **RAM/donma krizi** (ilk gece bilgisayar kilitlendi) — kök nedenler: (a) uzun serbest-metin
   sütunlarının (rel-stack: `postHistory.Text`, `posts.Body`) ham metin olarak belleğe
   yüklenmesi → `trim_large_text_columns` ile kırpma (MAX_TEXT_LEN=100) çözdü; (b) veri
   setinin birden fazla yerde bağımsız olarak yeniden materyalize edilmesi (çift `get_db()`,
   `compute_initial_embeddings`'in ikinci `make_pkey_fkey_graph` çağrısı) → tekilleştirildi.
2. **Windows pagefile'ı sabit 32-64 GB'a ayarlandı** (`AutomaticManagedPagefile=False`),
   kullanıcı isteğiyle ("ram yerine disk"); reboot sonrası kalıcılığı doğrulandı. RAM
   guard'ları artık fiziksel+swap toplamına bakıyor, yalnızca fiziksel RAM'e değil.
3. **Gerçek kök-neden bug'ı bulundu ve düzeltildi:** `compute_type_correlations`,
   `find_k_hop_candidates`'ı çağıranın sınırladığı `anchors` bütçesini (MAX_ANCHORS)
   ATLAYIP TÜM train sürücüleriyle çağırıyordu → k=3 kombinatorik patlama → `MemoryError`.
   Düzeltme sonrası bu spesifik hata bir daha görülmedi.
4. **Pause/resume** (`pause_control.py`) ve **resume-from-partial-results** mekanizmaları
   eklendi — kullanıcı bilgisayarı kullanmak istediğinde süreci gerçekten askıya alabiliyor,
   ve zorla kapatma sonrası tamamlanmış sonuçlar kaybolmuyor.

### Nihai sonuç tablosu

| Veri seti | Görev | Satır | V0_baseline (AUROC) | V4_semantic_filtered (AUROC) | Not |
|---|---|---|---|---|---|
| rel-f1 | driver-top3 | 74,063 | 0.7853 ± 0.0233 | 0.7745 ± 0.0378 | V0-V5 TAM (Faz 3.5). En iyi: **V1_cheng_luo (filtresiz) 0.8034**, en kötü: V2_naive_k3 0.7773 |
| rel-stack | user-engagement | 4,247,264 | **0.9061 ± 0.0006** | ❌ ATLANDI | Skor ısıtma gerçek hatayla çöktü: `ValueError: cannot convert to 'int64'-dtype NumPy array with missing values` |
| rel-trial | study-outcome | 5,434,924 | **0.6573 ± 0.0039** | ❌ ATLANDI | Skor ısıtma 14400s (4 saat) zaman aşımına uğradı, çökmedi |
| rel-hm | user-churn | 16,664,809 | **0.6838 ± 0.0027** | ❌ ATLANDI | Skor ısıtma 14400s (4 saat) zaman aşımına uğradı, çökmedi |

(rel-f1 dışındaki tüm V1/V2/V3/V5 varyantları, kaynak kısıtı nedeniyle bilinçli olarak
denenmedi — bkz. yukarıdaki "Yol boyunca..." bölümü madde başlangıcı.)

### Açık/bilinmeyen kök nedenler (henüz izlenmedi)

- **rel-stack int64/NaN hatası:** en olası yer `shortcut_injection.build_typed_adjacency`
  içindeki `table.df[fkey_col].to_numpy(dtype=np.int64)` satırı — bazı fkey sütunlarında
  (nullable/opsiyonel ilişki) `NaN` olabilir; rel-f1'in tüm fkey'leri dolu olduğu için bu
  hiç tetiklenmemişti. Kesin doğrulama yapılmadı.
- **rel-trial/rel-hm zaman aşımı:** hangi alt adımın (semantic embedding hesaplama mı,
  `find_k_hop_candidates`'ın k=3 taraması mı, yoksa `compute_type_correlations`'ın kendisi
  mi) asıl darboğaz olduğu profillenmedi — yalnızca "4 saatte bitmedi" bilgisi var.

### Kararı gerektiren sorular

1. **Devam mı, dur mu?** int64/NaN hatası muhtemelen küçük bir düzeltme (fkey sütununu
   NaN-güvenli şekilde işlemek), ama zaman aşımı sorunu daha temel bir performans/ölçek
   sorunu olabilir — düzeltmek günler sürebilir.
2. **Zaman aşımını artırmak mantıklı mı?** 4 saat zaten uzun; 8-12 saate çıkarmak rel-hm
   (16.6M satır) için bile yetmeyebilir, kaynak/zaman maliyeti belirsiz.
3. **Yoksa mevcut kanıtla mı sonuca varılmalı?** Elimizdeki tek tam karşılaştırma hâlâ
   rel-f1 (Faz 3.5) — orada semantic-guided filtrelemenin (V4) baseline'dan daha kötü,
   filtresiz shortcut'ların (V1) en iyi olduğu gözlemi var. 3 yeni veri setinde bu hipotez
   HİÇ test edilemedi, yalnızca "GNN baseline'ları bu veri setlerinde çalışıyor" bilgisi
   elde edildi.

Sonraki adım kullanıcı kararına bağlı — bu dosyayı temel alarak ilerlenecek.


---

## 2026-09-05 — ÇALIŞMA SONLANDIRILDI

Faz 6 bulguları kullanıcıyla değerlendirildi. Karar: **çalışma sonlandırıldı**.

Gerekçe özeti (tamamı `kapanis.md`'de):
1. H1, confound'lar kapatıldıktan sonra rel-f1'de düz çıktı — V0@bs16 0.7994,
   V1 0.8034, V5@m=30584 0.7983; üçü 0.005 içinde, std ~0.02. rel-f1 üstelik
   tezin ön koşulunu (3-hop zincir) sağladığı için seçilmiş **en elverişli sahaydı**.
2. Mekanizma 4M+ satırda çalışmıyor (rel-trial/rel-hm 4 saat zaman aşımı;
   rel-stack int64/NaN hatası). Faz 6, hipotez hakkında sıfır bilgi üretti.
3. 16 GB RAM kısıtı bağlayıcı; harcanan mühendisliğin tamamı deneyi koşturmak içindi.

Reddedilen tek açık kapı: m-sweep (H3 ters-U tepesi). Mevcut m noktaları arasında
monoton eğilim olmadığı ve ikinci veri setinde teyit imkânı bulunmadığı için elenmiş.

Elde kalan: negatif bulgu + §3'teki metodolojik bulgu (confound kontrolsüz aynı deney
sahte +0.018 kazanç gösteriyordu), 3 veri setinde V0 baseline'ları, yeniden kullanılabilir
altyapı (verify_confounds.py, TemporalHeteroLoader, RAM bekçisi, sparse Cholesky ER).

Yeni görev açılmayacak. Kullanıcı başka bir çalışmaya yöneliyor.
