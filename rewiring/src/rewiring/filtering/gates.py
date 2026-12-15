"""Cheng & Luo (ICML 2026) baseline'ının kapıları: Hard-Concrete L0 ve tip başına VIB.

Kaynak: github.com/cy623/Structural_Optimizer_RDL, commit 030b07c, `model.py` (`HardConcrete`, `TypeVIB`).
Matematik birebir korunur (stretch aralığı [-0.1, 1.1], L0 terimi, logvar başlangıcı -2). Bizim tek
değişikliğimiz okunabilirlik ve `tau`'nun dışarıdan (adım bazlı) ayarlanabilmesi: `set_tau`.
Ayrıntı: docs/cheng_luo_baseline.md.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

# Hard-Concrete stretch aralığı (Louizos vd. 2018; Cheng & Luo ile aynı): s̄ = s·(ζ − γ) + γ, γ=-0.1, ζ=1.1.
GAMMA, ZETA = -0.1, 1.1


class HardConcrete(nn.Module):
    """`n` adet bağımsız Hard-Concrete kapı.

    - train: yeniden parametrelenmiş stokastik örnek, [0, 1]'e kırpılmış (tam 0 ve tam 1 olasılığı > 0).
    - eval: deterministik ikili maske, `sigmoid(logit) > threshold` (Cheng & Luo'nun eval kuralı).
    - `l0()`: kapıların açık olma olasılıklarının toplamı (beklenen L0 normu).
    """

    def __init__(self, n: int, init_logit: float = 2.0, tau: float = 2.0):
        super().__init__()
        self.logit = nn.Parameter(torch.full((n,), float(init_logit)))
        self.register_buffer("tau", torch.tensor(float(tau)))

    def set_tau(self, tau: float) -> None:
        self.tau.fill_(float(tau))

    def forward(self, threshold: float = 0.5) -> Tensor:
        if not self.training:
            return (self.logit.sigmoid() > threshold).to(self.logit.dtype)
        u = torch.rand_like(self.logit).clamp(1e-6, 1 - 1e-6)
        s = torch.sigmoid((u.log() - (-u).log1p() + self.logit) / self.tau)
        return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)

    def l0(self) -> Tensor:
        return torch.sigmoid(self.logit - self.tau * math.log(-GAMMA / ZETA)).sum()

    @torch.no_grad()
    def open_mask(self, threshold: float) -> Tensor:
        """eval kuralıyla açık kapılar (rapor için; eğitim modundan bağımsız)."""
        return self.logit.sigmoid() > threshold


class TypeVIB(nn.Module):
    """Tip başına değişken bilgi darboğazı: z = μ + ε·σ (train), z = μ (eval); KL(q(z|x) ‖ N(0, I))."""

    def __init__(self, channels: int):
        super().__init__()
        self.mu = nn.Linear(channels, channels)
        self.logvar = nn.Linear(channels, channels)
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, -2.0)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if not x.numel():
            return x, x.new_zeros(())
        mu = self.mu(x)
        logv = self.logvar(x).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * (0.5 * logv).exp() if self.training else mu
        kl = 0.5 * (logv.exp() + mu.square() - 1 - logv).sum(-1).mean()
        return z, kl


def anneal_tau(step: int, total_steps: int, warmup_steps: int, tau_start: float, tau_end: float) -> float:
    """Geometrik sıcaklık azaltımı: warmup boyunca tau_start, sonra total_steps'te tau_end'e ulaşır.

    Cheng & Luo bunu epoch bazlı yapar (50 epoch, 5 warmup). Bizim eşit bütçe protokolümüzde epoch sayısı
    görevden göreve 4–83 arası değiştiği için aynı formül adım bazlı uygulanır (docs/cheng_luo_baseline.md §3).
    """
    frac = max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    frac = min(frac, 1.0)
    return tau_start * (tau_end / tau_start) ** frac
