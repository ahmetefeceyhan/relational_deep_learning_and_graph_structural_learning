"""Bütün kalan koşuları tek komutla, ardı ardına çalıştırır. Adımlar: configs/chain/final.yaml.

    python scripts/run_chain.py            # ön kontrol + bütün adımlar
    python scripts/run_chain.py --check    # yalnızca ön kontrol
    python scripts/run_chain.py --push     # her commit'ten sonra GitHub'a da gönder

Windows'ta `windows_run_all.bat` bunu çağırır. Bir adım düşerse zincir durmaz; düşenler sonda bir kez daha denenir.
Yarıda kesilirse (elektrik, yeniden başlatma) aynı komut kaldığı yerden sürdürür. Sonuçlar adım bittikçe yerel
commit'lenir. Uyku modu zincir sürerken engellenir.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parent.parent
CODE = ["src", "scripts", "configs"]


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def command(step: dict) -> list[str]:
    return [sys.executable, f"scripts/{step['script']}", *step["args"]]


def keep_awake() -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def git(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")   # parola sorup zinciri kilitlemesin
    return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, env=env)


def acquire_lock(path: Path):
    """Zincirin iki kez açılmasını engeller. Süreç ölürse işletim sistemi kilidi bırakır."""
    f = open(path, "a+")
    f.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    return f


def preflight(cfg: dict, say) -> list[str]:
    errs = []
    free = shutil.disk_usage(REPO_DIR).free / 1e9
    if free < cfg["min_free_disk_gb"]:
        errs.append(f"boş disk {free:.1f} GB, en az {cfg['min_free_disk_gb']} GB gerekli")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *CODE).stdout.strip()
    if dirty:
        errs.append(f"kod ya da config değiştirilmiş, commit'lenmemiş:\n{dirty}")
    code = ("import torch,sys\n"
            "if not torch.cuda.is_available(): sys.exit('GPU görünmüyor')\n"
            "torch.cuda.set_per_process_memory_fraction(0.85)\n"
            "total=torch.cuda.get_device_properties(0).total_memory\n"
            "try:\n x=torch.empty(int(total*0.9),dtype=torch.uint8,device='cuda')\n"
            "except torch.OutOfMemoryError: print(torch.cuda.get_device_name(0), round(total/1e9,1), 'GB, tavan calisiyor')\n"
            "else: sys.exit('GPU bellek tavanı çalışmıyor: makine donabilir')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_DIR, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    say(f"  GPU: {(r.stdout or r.stderr).strip()[-300:]}")
    if r.returncode:
        errs.append("GPU kontrolü başarısız (yukarıdaki satır)")
    if not errs:
        say("  testler koşuyor (birkaç dakika)...")
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", *cfg["preflight_tests"]], cwd=REPO_DIR,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        say("  testler: " + (t.stdout.strip().splitlines() or ["çıktı yok"])[-1])
        if t.returncode:
            errs.append("testler geçmedi:\n" + t.stdout[-3000:] + t.stderr[-1000:])
    return errs


def run_steps(steps: list[dict], run, passes: int) -> dict[str, int]:
    """Adımları sırayla koşar; düşenler sonraki turda yeniden denenir."""
    status: dict[str, int] = {}
    for _ in range(passes):
        for s in steps:
            if status.get(s["name"]) != 0:
                status[s["name"]] = run(s)
        if all(v == 0 for v in status.values()):
            break
    return status


def commit(step: dict, say, push: bool) -> None:
    paths = [p for p in step.get("commit", []) if (REPO_DIR / p).exists()]
    if not paths:
        return
    try:
        git("add", "--", *paths)
        if git("diff", "--cached", "--quiet", "--", *paths).returncode == 0:
            return
        r = git("commit", "-q", "-m", f"Hafta 4: {step['name']} sonuçları (Windows zinciri)", "--", *paths)
        say(f"  commit: {'tamam' if r.returncode == 0 else 'OLMADI ' + r.stderr.strip()[-300:]}")
        if push and r.returncode == 0:
            p = git("push", "-q", "origin", "HEAD")
            say(f"  push: {'tamam' if p.returncode == 0 else 'OLMADI (sonuçlar yerelde) ' + p.stderr.strip()[-300:]}")
    except (OSError, subprocess.TimeoutExpired) as e:   # git sorunu koşuları durdurmasın
        say(f"  git hatası: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/chain/final.yaml")
    ap.add_argument("--check", action="store_true", help="yalnızca ön kontrol")
    ap.add_argument("--push", action="store_true", help="commit'leri GitHub'a gönder")
    a = ap.parse_args()
    os.chdir(REPO_DIR)
    os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    cfg = yaml.safe_load((REPO_DIR / a.config).read_text(encoding="utf-8"))
    logs = REPO_DIR / cfg["log_dir"]
    logs.mkdir(parents=True, exist_ok=True)

    def say(msg: str) -> None:
        line = f"{now()}  {msg}"
        print(line, flush=True)
        with open(logs / "chain.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    lock = acquire_lock(logs / "chain.lock")
    if lock is None:
        print("Zincir zaten çalışıyor; ikinci kopya açılmadı.")
        return 2
    keep_awake()
    say(f"ÖN KONTROL  commit {git('rev-parse', '--short', 'HEAD').stdout.strip()}")
    errs = preflight(cfg, say)
    if errs:
        for e in errs:
            say(f"HATA: {e}")
        say("Zincir BAŞLATILMADI.")
        return 1
    say("ön kontrol tamam")
    if a.check:
        return 0

    def run(step: dict) -> int:
        say(f"START {step['name']}")
        t0 = dt.datetime.now()
        with open(logs / f"{step['name']}.log", "a", encoding="utf-8") as f:   # hem ekrana hem dosyaya
            p = subprocess.Popen(command(step), cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                f.write(line)
                f.flush()
                print(line, end="", flush=True)
            rc = p.wait()
        say(f"END {step['name']} rc={rc} ({(dt.datetime.now() - t0).total_seconds() / 3600:.2f} sa)")
        commit(step, say, a.push)
        return rc

    status = run_steps(cfg["steps"], run, cfg["passes"])
    say("ANA ADIMLAR BİTTİ (rapor için yeterli)" if not any(status.values()) else f"ana adımlardan düşen: {status}")
    status |= run_steps(cfg.get("extra_steps", []), run, cfg["passes"])
    bad = [n for n, rc in status.items() if rc]
    say("ALL DONE" + (f" — düşen adımlar: {bad}" if bad else " — hepsi başarılı"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
