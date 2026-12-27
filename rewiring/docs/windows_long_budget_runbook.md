# Windows: study-outcome uzun bütçe koşusu

Ne ve neden: `docs/structure_protocol.md` §9. 50 koşu (5 kol × 10 seed), 240 epoch. Tahmin: ~1,5 gün; ilk ~10 dakikadaki
`[ölçüm]` satırları kesinleştirir. Zinciri **kullanıcı** kendi PowerShell penceresinde başlatır, ajan başlatmaz.

## Başlatma

Claude Code'un dışında yeni bir PowerShell penceresinde:

```powershell
cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
git status --short
git pull --ff-only origin master
.\rewiring\windows_run_all.bat --config configs/chain/long_budget.yaml --push
```

- `git pull` durursa ya da `src/`, `scripts/`, `configs/` altında `M` satırı varsa başlatma, çıktıyı MacBook'a ilet.
- GPU kullanan uygulamaları kapat, Windows Update'i duraklat. Pencereye tıklama; başlıkta "Seç" görünürse Esc.
- Ön kontrol testleri birkaç dakika sürer. Kesilirse aynı `.bat` komutu kaldığı yerden sürdürür; biten koşular atlanır.
- Zincir sürerken `git pull` yapma, kod ya da config değiştirme.

## İzleme (salt okunur)

```powershell
cd rewiring
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe scripts\chain_status.py --configs configs/structure/rel-trial_outcome_long.yaml
```

Bitti: `chain.log` sonunda `ALL DONE — hepsi başarılı`. Sonuç `results/structure_long/report.md`; `--push` ile GitHub'a
kendisi gider. `END ... rc=1`, `geçersiz sonuç` ya da `BAŞARISIZ` görürsen ilgili log'un son 40 satırını ilet.
