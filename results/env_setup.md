# Ortam Kurulumu — Task 0.1 (Hedef Makine, 2026-08-30)

## Donanım doğrulaması

| Bileşen | Beklenen | Gözlenen |
|---|---|---|
| CPU | Ryzen 5 2600X | ✅ AMD Ryzen 5 2600X Six-Core |
| GPU | RX 9060 XT | ✅ AMD Radeon RX 9060 XT (sürücü 32.0.31041.1004) |
| OS | — | Windows 11 Pro 64-bit |

## ⚠️ Plandan sapma: kurulum yolu

`plan.md` Task 0.1, hedef makinenin Linux olduğunu varsayarak `Looong01/pyg-rocm-build`
wheel'lerini öneriyordu — **bu makine Windows**, ve PyTorch'un resmi ROCm wheel'leri
(ve `pyg-rocm-build`) yalnızca Linux için dağıtılıyor. WSL2 de kurulu değildi.

Ancak ROCm 7.2.1 (Ocak 2026) itibariyle AMD, gfx1200/gfx1201 (RX 9000 serisi, RDNA4)
için **native Windows** desteği sundu: `repo.radeon.com` üzerinden resmi wheel'ler.
Bu yol kullanıldı — WSL2 kurulumuna gerek kalmadı.

**Kurulum sırası** (bkz. `experiments/setup.py`):
1. Proje-lokal venv: `python -m venv .venv` (global ortamda zaten çelişkili
   torch kurulumları vardı: `torch 2.12.0+cpu`, `torch-directml 0.2.5`,
   `torchaudio 2.6.0+cu118` — hiçbiri GPU'yu gerçek kullanmıyordu)
2. **Blocker → çözüldü:** ROCm SDK wheel'lerinin iç dosya yolları Windows'un 260
   karakter sınırını aşıyor (`OSError: No such file or directory`, `hipblaslt` içindeki
   `TensileLibrary_...gfx1200.co` dosyası). Çözüm: admin PowerShell'de
   `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled=1`
   (Microsoft'un resmi çözümü, sistem geneli, geri alınabilir; kullanıcı onayıyla uygulandı).
3. `rocm-sdk-core/devel/libraries-custom 7.2.1` + `rocm 7.2.1` kuruldu (~1.4 GB)
4. `torch 2.9.1+rocm7.2.1`, `torchvision 0.24.1+rocm7.2.1`, `torchaudio 2.9.1+rocm7.2.1` kuruldu
   — **`requirements.txt`'teki `torch>=2.13` pin'i geçersiz**, PyPI'da bu ROCm wheel'i yok;
   `requirements.txt` bu gerçeği yansıtacak şekilde güncellendi.
5. `relbench 3.0.1`, `torch_geometric 2.8.0.post1`, `torch_frame 1.7.5` kuruldu
   - Ekstra eksik bağımlılık: `tensorboard` (`torch_frame.hooks.logger_hook` içeri aktarıyor,
     paket bağımlılığı olarak listelenmemiş) — elle eklendi, `requirements.txt`'e not düşüldü.

## Kabul kriterleri — sonuç

| Kriter | Sonuç |
|---|---|
| `torch.cuda.is_available()` → `True`, `get_device_name()` → RX 9060 XT | ✅ |
| `import relbench, torch_geometric, torch_frame` hatasız | ✅ (tensorboard eklendikten sonra) |
| GPU matmul, CPU'dan hızlı (sağlık kontrolü) | ✅ 4096×4096 matmul: CPU 8.61 s → GPU 0.021 s (**~420×**) |
| `rel-f1` indirildi, 9 tablo yükleniyor | ✅ `circuits, constructor_results, constructor_standings, constructors, drivers, qualifying, races, results, standings` |
| `rocm-smi` GPU'yu listeliyor | ⚠️ **N/A — `rocm-smi` Windows ROCm SDK'sında yok** (Linux'a özgü CLI). Yerine Windows native `Get-Counter '\GPU Engine(*)\Utilization Percentage'` kullanılabilir olduğu doğrulandı (Task 1.1'de eğitim sırasında GPU kullanımını doğrulamak için kullanılacak). |
| Eğitim sırasında GPU kullanımı gözlendi (>%0) | ⏳ Task 1.1'e ertelendi (henüz eğitim koşusu yok) |

## Zaman

Toplam kurulum ~30 dakika (plan.md'nin 3 saatlik limitinin çok altında) —
Long Path blocker'ı hariç, hiçbir adımda `torch_sparse`/derleme sorunu çıkmadı
çünkü native Windows ROCm wheel yolu, kaynaktan derleme gerektiren eski
Linux-wheel yolundan tamamen farklı.

## Sonraki adımlar için not

- Bundan sonraki tüm komutlar bu venv içinde çalıştırılmalı: `.venv\Scripts\python.exe` /
  `.venv\Scripts\activate`. Global Python ortamı (karışık torch kurulumları) kullanılmamalı.
- `requirements.txt`'in başındaki yorum bloğu, PyPI'da bulunmayan ROCm wheel URL'lerini
  belgeler — `pip install -r requirements.txt` tek başına torch'u kurmaz, önce ROCm
  wheel'leri elle kurulmalı.
