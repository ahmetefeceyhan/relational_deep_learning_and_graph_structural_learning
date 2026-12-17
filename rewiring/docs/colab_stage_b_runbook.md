# Colab talimatı — Aşama B + rel-trial V0 (2026-12-17)

Neden: Windows makinesi (RX 9060 XT) §8 zincirinde sürekli donuyor ve uzaktan erişim kayboluyor. Zincir Colab'a
taşındı. Sürücüler, config'ler ve seçim dosyaları değişmedi; değişen yalnızca makine. Kaynak zincir:
`windows_stage_b_v0_runbook.md` §8.

Dosyalar: `colab/stage_b_colab.ipynb` (defter), `colab/run_chain.sh` (zincir; §8 ile aynı sıra).

## Ön hazırlık

1. **Windows zincirini durdur** ve orada push edilmemiş sonuç varsa push et (`git status --short` boş olmalı).
   İki makine aynı anda koşarsa aynı (görev, kol, seed) iki kez üretilir.
2. GitHub → Settings → Developer settings → Fine-grained token: yalnızca bu depo, *Contents: Read and write*.
   Colab'da 🔑 Secrets → `GH_TOKEN`, defter erişimi açık. VS Code eklentisinde Secrets okunamaz; 2. hücre token'ı
   gizli giriş kutusuyla ister.
3. Defteri aç: Colab'da *File → Open notebook → GitHub* (özel depo için GitHub yetkisi) ya da VS Code Colab
   eklentisiyle `rewiring/colab/stage_b_colab.ipynb`'yi açıp Colab çekirdeğine bağlan.
4. Çalışma zamanı: **GPU (A100 tercih, yoksa L4) + Yüksek RAM**. Tüm oturumlar aynı GPU modelinde koşar:
   ilk oturum modeli `MyDrive/rdl_stage_b/gpu_lock.txt`'ye yazar, farklı GPU'da defter durur.

## Koşu

Hücreler 1–6 sırayla. 6. hücre zinciri çalıştırır ve bitene kadar açık kalır (sekme ya da VS Code açık, Mac uykuya
geçmez: `caffeinate -dims` terminalde). Sonuçlar her 2 dakikada ve her adım sonunda `MyDrive/rdl_stage_b/results/`'a
kopyalanır. `.cache` (materyalize veri) Drive'da tutulur, ikinci oturumda yeniden kurulmaz.

**Oturum düşerse** (24 sa sınırı, bağlantı, compute unit biterse): yeni oturumda hücre 1–6'yı yeniden çalıştır.
4. hücre Drive'daki sonuçları geri yükler, sürücüler biten koşuları atlar. Yarıda kalan tek koşu baştan koşar.

## İzleme

- 7. hücre ya da Drive'daki `results/stage_b_v0_chain.log`.
- §8'deki ölçütler aynı: `BAŞARISIZ` / `[akıl sağlığı]` satırı → `_invalid/` dosyasının `sanity_errors`,
  `val_curve`, `gpu_mem` alanları raporlanır. Zincir durdurulmaz.
- İlk koşunun `train_seconds` değerine bakıp kalan süre ve compute unit hesabı yapılır (aşağıda).

## Bitince

8. hücre sonuçları `colab/stage-b` dalına push eder. Mac'te:
```bash
git fetch && git merge --no-ff origin/colab/stage-b    # yalnızca results/ dosyaları
```

## Donanım değişikliği — analizde dikkat

- Sonuç JSON'larında `meta.device_name` artık GPU adını tutar (Windows sonuçlarında bu alan yok; `meta.device` = `cuda`,
  ROCm). Seed dış döngüde olduğundan aynı seed'in kolları aynı makinede koşar; tek istisna driver-position seed 1:
  4 kol (full, rest, rest+own, rest+random) Windows'ta, kalan 4 kol Colab'da. Bu çiftin karışık donanımda kalıp
  kalmayacağı karar gerektirir (progress.md açık uç).
- Seed 1–5 (top3, dnf) Windows'ta, seed 6–20 Colab'da: eşleştirme seed içinde olduğu için çiftler tek donanımda.
  Raporda makine-seed eşlemesi belirtilir.

## Bütçe

Windows'ta bir koşu ~750–1100 sn. Kalan iş: position 36 (+ gerekirse 4) + final 360 koşu + rel-trial V0 (2 × 5 seed).
Colab süresi ilk koşudan ölçülür; A100 ~12, L4 ~5 compute unit/sa civarında harcar (Pro: ayda 100 CU). Bütçe yetmezse
önce interim + rel-trial V0 biter, final ayrı oturumlara bölünür (devam semantiği bunu doğrudan destekler).
