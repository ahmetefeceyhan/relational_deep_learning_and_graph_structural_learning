"""Çökmeye dayanıklı kayıt yardımcıları (pilot sürücü + çocuk süreç ortak).

İlke: her şey diske, satır satır ve hemen (flush + fsync) yazılır; böylece süreç
herhangi bir anda (segfault, OS'un öldürmesi, elektrik) ölse bile o ana kadarki
her olay okunabilir kalır. Tek-dosya sonuçlar (status/result/decision) geçici
dosyaya yazılıp `os.replace` ile atomik olarak yerine konur — yarım JSON oluşmaz.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _default(o: Any):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> Optional[Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_jsonl(path: Path) -> list:
    """Bozuk/yarım son satırı (çökme anında yarıda kalmış yazım) atlayarak okur."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    out.append({"event": "corrupt_line", "raw": line[:500]})
    except FileNotFoundError:
        pass
    return out


class EventLog:
    """JSON-lines olay günlüğü; her satır anında diske indirilir."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def log(self, event: str, **fields) -> None:
        rec = {"t": now_iso(), "event": event, **fields}
        self._f.write(json.dumps(rec, ensure_ascii=False, default=_default) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def tail(path: Path, n: int = 40) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except FileNotFoundError:
        return ""


def git_info(repo_dir: Path) -> dict:
    def _run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception as e:  # git yoksa koşu durmasın
            return f"<git hata: {e}>"

    porcelain = _run("status", "--porcelain")
    return {
        "commit": _run("rev-parse", "HEAD"),
        "branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(porcelain),
        "dirty_files": porcelain.splitlines()[:50],
    }


def memory_snapshot(device=None) -> dict:
    """Süreç RSS, sistem boş RAM/swap ve (varsa) cihaz belleği — GB."""
    snap: dict = {}
    try:
        import psutil

        p = psutil.Process()
        snap["rss_gb"] = p.memory_info().rss / 1e9
        vm = psutil.virtual_memory()
        snap["sys_avail_gb"] = vm.available / 1e9
        snap["sys_total_gb"] = vm.total / 1e9
        snap["swap_free_gb"] = psutil.swap_memory().free / 1e9
    except Exception as e:
        snap["psutil_error"] = repr(e)
    try:
        import torch

        dev_type = getattr(device, "type", None)
        if dev_type == "cuda" and torch.cuda.is_available():
            snap["dev_alloc_gb"] = torch.cuda.memory_allocated() / 1e9
            snap["dev_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
            snap["dev_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        elif dev_type == "mps":
            snap["dev_alloc_gb"] = torch.mps.current_allocated_memory() / 1e9
            snap["dev_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
    except Exception as e:
        snap["dev_mem_error"] = repr(e)
    return snap


def device_total_gb(device) -> Optional[float]:
    try:
        import torch

        if device.type == "cuda":
            return torch.cuda.get_device_properties(0).total_memory / 1e9
        if device.type == "mps":
            return torch.mps.recommended_max_memory() / 1e9
    except Exception:
        return None
    return None


def env_snapshot(repo_dir: Path, device=None) -> dict:
    info: dict = {
        "host": socket.gethostname(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "pid": os.getpid(),
        "cpu_count": os.cpu_count(),
        "git": git_info(repo_dir),
    }
    for mod in ("torch", "torch_geometric", "torch_frame", "relbench", "numpy", "pandas"):
        try:
            info[f"ver_{mod}"] = __import__(mod).__version__
        except Exception as e:
            info[f"ver_{mod}"] = f"<yok: {e}>"
    if device is not None:
        info["device"] = str(device)
        info["device_total_gb"] = device_total_gb(device)
        try:
            import torch

            if device.type == "cuda":
                info["device_name"] = torch.cuda.get_device_name(0)
                info["hip_version"] = getattr(torch.version, "hip", None)
                info["cuda_version"] = torch.version.cuda
        except Exception:
            pass
    info.update(memory_snapshot(device))
    return info


# Süreç çıkış kodlarına insan-okur ipucu (Windows NTSTATUS + POSIX sinyaller).
_RC_HINTS = {
    0xC0000005: "ACCESS_VIOLATION (Windows segfault; sürücü/ROCm ya da yerel uzantı çökmesi olabilir)",
    0xC00000FD: "STACK_OVERFLOW",
    0xC0000409: "STACK_BUFFER_OVERRUN / fail-fast (çoğunlukla yerel kütüphane abort'u)",
    0xC0000017: "NO_MEMORY",
    0xC000001D: "ILLEGAL_INSTRUCTION",
    0xC0000374: "HEAP_CORRUPTION",
    0xC000013A: "CONTROL_C_EXIT (Ctrl+C / konsol kapatıldı)",
}
_SIG_HINTS = {
    -9: "SIGKILL (Linux'ta çoğunlukla OOM killer ya da elle öldürme)",
    -11: "SIGSEGV (segfault)",
    -6: "SIGABRT (yerel abort)",
    -15: "SIGTERM",
    -7: "SIGBUS",
}


def describe_returncode(rc: Optional[int]) -> str:
    if rc is None:
        return "süreç hâlâ çalışıyor / kod yok"
    if rc in _SIG_HINTS:
        return _SIG_HINTS[rc]
    u = rc & 0xFFFFFFFF
    if u in _RC_HINTS:
        return f"0x{u:08X} {_RC_HINTS[u]}"
    if rc == 0:
        return "0 (normal çıkış)"
    return f"{rc} (0x{u:08X})"
