"""Tahmin edilen nesne konumlarina kontrollu yapay hata ekler.

Gurultu yalnizca planlayicinin kafasindeki gelecege eklenir: oyun fizigine,
gozleme veya modelin agirliklarina dokunulmaz. Gurultu, harekete bagli
olmayan nesne yorungelerine bir kez eklendigi icin TUM aday hareket
dizileri ve tum CEM iterasyonlari ayni gurultuyu gorur.
"""

import torch

NOISE_SEED_OFFSET = 7_919
MAX_STEPS = 65    # en fazla 64 adim ufuk
MAX_SLOTS = 64    # 16 gozlenen + en fazla 48 dogan nesne
MODES = ("persistent", "jitter")
AXES = ("xy", "x", "y")


class NoisyPredictor:
    """LearnedPredictor sarmalayicisi (ayni model agirliklarini paylasir).

    mode:
      persistent  her nesne icin ufuk boyunca sabit bir konum kaymasi
                  (modelin nesneyi yanlis yerde sanmasi)
      jitter      her adimda bagimsiz sapma
    Gozlenen baslangic konumu (adim 0) bozulmaz; yalnizca tahminler bozulur.

    Standart normal sayilar her cagrida sabit boyutlu bir blokla cekilir.
    Boylece ayni seed ile farkli sigma ve ufuklarda ayni birim gurultu
    kullanilir (ortak rastgele sayilar): sigma=10 sapmasi, sigma=2 sapmasinin
    tam 5 kati olur.
    """

    def __init__(self, base, sigma, mode="persistent", axes="xy", seed=0):

        if sigma < 0:
            raise ValueError("sigma >= 0 olmali")
        if mode not in MODES or axes not in AXES:
            raise ValueError(f"mode {MODES}, axes {AXES} olmali")

        self.base = base
        self.sigma = float(sigma)
        self.mode = mode
        self.axes = axes
        self.model = base.model
        self.device = base.device
        self.iteration = base.iteration
        self.scenario = base.scenario
        self.generator = torch.Generator(device=self.device)
        self.reset_noise(seed)

    def reset_noise(self, seed):
        self.generator.manual_seed(int(seed) + NOISE_SEED_OFFSET)

    def prepare(self, state, config, generator):

        prepared = self.base.prepare(state, config, generator)

        if self.sigma == 0:
            return prepared

        return self.perturb(prepared, len(state.x))

    def events(self, prepared, actions):
        return self.base.events(prepared, actions)

    def perturb(self, prepared, present):

        futures, horizon, size = prepared["x"].shape

        if horizon + 1 > MAX_STEPS or size > MAX_SLOTS:
            raise ValueError("Ufuk veya nesne sayisi gurultu blogunu asiyor")

        unit = torch.randn(
            (2, futures, MAX_STEPS, MAX_SLOTS),
            generator=self.generator, device=self.device
        )[:, :, :horizon + 1, :size]

        if self.mode == "persistent":
            unit = unit[:, :, :1].expand(-1, -1, horizon + 1, -1)

        unit = unit.clone()
        unit[:, :, 0, :present] = 0   # gozlenen baslangic bozulmaz
        noise_x, noise_y = self.sigma * unit

        out = dict(prepared)

        if "x" in self.axes:
            out["x"] = prepared["x"] + noise_x[:, :horizon]

        if "y" in self.axes:
            out["y"] = prepared["y"] + noise_y[:, :horizon]
            out["next_y"] = prepared["next_y"] + noise_y[:, 1:]

        return out
