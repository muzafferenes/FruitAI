"""FruitAI icin nesne merkezli World Model + CEM-MPC paketi.

Bu paket mevcut proje dosyalarini yalnizca iceri aktarir, degistirmez.
Komutlar proje kokunden "python -m worldmodel.<modul>" seklinde calistirilir.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlannerConfig:
    """CEM-MPC parametreleri (sonraki asamada kullanilacak).

    Degerler yalnizca pilot varsayilanlaridir; komut satirindan veya
    PlannerConfig(candidates=256, ...) ile degistirilebilir.
    """

    candidates: int = 64
    cem_iterations: int = 2
    futures: int = 4
    horizon: int = 16
    elite_fraction: float = 0.125
