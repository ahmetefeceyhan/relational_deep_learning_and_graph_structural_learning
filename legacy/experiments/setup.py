"""Hedef makine (Windows + ROCm) kurulum adımlarının kod olarak kaydı.

Bu script otomatik ÇALIŞTIRILMAK için değil — admin gerektiren registry
adımı (Windows Long Path desteği) güvenlik nedeniyle burada otomatikleştirilmiyor.
Tekrarlanabilirlik için tam kurulum sırasını ve doğrulama komutlarını belgeler.
Sonuç: results/env_setup.md.

Ön koşul (admin PowerShell, bir kere):
    New-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem' `
        -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
    (ROCm SDK paketlerinin iç dosya yolları Windows'un 260 karakter sınırını aşıyor;
    bu ayar olmadan pip install OSError ile başarısız olur.)
"""

from __future__ import annotations

import subprocess
import sys

ROCM_VERSION = "7.2.1"
TORCH_VERSION = "2.9.1"
BASE_URL = f"https://repo.radeon.com/rocm/windows/rocm-rel-{ROCM_VERSION}"

ROCM_SDK_WHEELS = [
    f"{BASE_URL}/rocm_sdk_core-{ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{BASE_URL}/rocm_sdk_devel-{ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{BASE_URL}/rocm_sdk_libraries_custom-{ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{BASE_URL}/rocm-{ROCM_VERSION}.tar.gz",
]

TORCH_WHEELS = [
    f"{BASE_URL}/torch-{TORCH_VERSION}%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
    f"{BASE_URL}/torchaudio-{TORCH_VERSION}%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
    f"{BASE_URL}/torchvision-0.24.1%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
]

REST = ["relbench", "torch_geometric", "torch_frame", "tensorboard"]


def install(packages: list[str]) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", *packages],
        check=True,
    )


if __name__ == "__main__":
    print("Bu script'i doğrudan çalıştırmak yerine adımları elle takip edin:")
    print("1) Admin PowerShell'de LongPathsEnabled=1 (yukarıdaki docstring)")
    print("2) install(ROCM_SDK_WHEELS)")
    print("3) install(TORCH_WHEELS)")
    print("4) install(REST + ['-r', 'requirements.txt'])")
    print("5) python experiments/device.py  # doğrulama")
