"""Parametrik cihaz seçimi (Karar D8).

Hedef makine: ROCm (torch.cuda API'si ROCm'de de kullanılır).
Geliştirme makinesi: Apple M2, MPS.
Hiçbiri yoksa CPU'ya düşer — ama sessiz düşüşü loglar (Task 0.1, R2b).

CUDA'ya özel hiçbir çağrı yapılmaz; her yerde bu modülün döndürdüğü
`torch.device` kullanılmalı.
"""

from __future__ import annotations

import time
import warnings

import torch


def get_device(verbose: bool = True) -> torch.device:
    """Kullanılabilir en iyi cihazı döndürür: ROCm/CUDA > MPS > CPU.

    ROCm'de PyTorch, torch.cuda.* API'sini kullanır (ayrı bir namespace yok),
    bu yüzden `torch.cuda.is_available()` hem CUDA hem ROCm için doğru sinyal.
    """
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        device = torch.device("cuda")
        if verbose:
            print(f"[device] GPU bulundu: {name} (torch.cuda backend)")
        return device

    if torch.backends.mps.is_available():
        if verbose:
            print("[device] Apple MPS bulundu (geliştirme makinesi)")
        return torch.device("mps")

    warnings.warn(
        "[device] Hiçbir GPU bulunamadı — CPU'ya düşülüyor. "
        "Hedef makinedeyseniz bu SESSİZ CPU DÜŞÜŞÜ TUZAĞI olabilir "
        "(plan.md Task 0.1, Risk R2b). ROCm kurulumunu kontrol edin.",
        stacklevel=2,
    )
    return torch.device("cpu")


def gpu_health_check(device: torch.device | None = None) -> dict:
    """Task 0.1 kabul kriterlerini kod olarak doğrular.

    Döndürdüğü sözlük, GPU'nun sadece "görünür" değil gerçekten
    kullanıldığını (CPU'dan hızlı) teyit eder.
    """
    device = device or get_device(verbose=False)
    result: dict = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        result["device_name"] = torch.cuda.get_device_name(0)

    n = 4096
    a = torch.randn(n, n)
    b = torch.randn(n, n)

    t0 = time.perf_counter()
    _ = a @ b
    cpu_time = time.perf_counter() - t0

    if device.type != "cpu":
        a_dev, b_dev = a.to(device), b.to(device)
        # ısınma turu (ilk çağrı derleme/aktarım maliyetini içerir)
        _ = a_dev @ b_dev
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = a_dev @ b_dev
        if device.type == "cuda":
            torch.cuda.synchronize()
        dev_time = time.perf_counter() - t0

        result["cpu_matmul_seconds"] = cpu_time
        result["device_matmul_seconds"] = dev_time
        result["device_faster_than_cpu"] = dev_time < cpu_time
    else:
        result["cpu_matmul_seconds"] = cpu_time
        result["device_matmul_seconds"] = None
        result["device_faster_than_cpu"] = None

    return result


if __name__ == "__main__":
    dev = get_device()
    health = gpu_health_check(dev)
    for k, v in health.items():
        print(f"  {k}: {v}")
