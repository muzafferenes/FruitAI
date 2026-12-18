"""Nesne merkezli, olasiliksal World Model.

Ogrenilen: oyuncu hareketi, nesne hareketi, yakalanma/cikis olaylari,
dogma (var mi, hangi karede, tur, x, hiz, y) ve dogma sayaci.
Elle yazilan tek kisim defter tutmadir: olasiliklarin birikimli carpimi
ve saat (faz/seviye). Carpisma geometrisi veya hareket kurali yoktur.
"""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 300.0
LEVELS = 20
X_BINS = 30
MIX = 3


def mlp(inputs, outputs, hidden, layers):

    modules, size = [], inputs

    for _ in range(layers):
        modules += [nn.Linear(size, hidden), nn.SiLU()]
        size = hidden

    modules.append(nn.Linear(size, outputs))

    return nn.Sequential(*modules)


class WorldModel(nn.Module):

    def __init__(self, hidden=128):

        super().__init__()

        self.hidden = hidden
        context = LEVELS + 2  # seviye one-hot, faz, dogma orani

        self.player = mlp(5, 1, 64, 2)
        self.objects = mlp(5, 3, hidden, 3)
        self.event = mlp(14, 3, hidden, 3)

        self.spawn_class = mlp(context, 5, hidden, 3)
        self.spawn_kind = mlp(LEVELS, 8, 64, 2)
        self.spawn_x = mlp(8, X_BINS, 64, 2)
        self.spawn_speed = mlp(8 + LEVELS, 3 * MIX, hidden, 2)
        self.spawn_y = mlp(5, 1, 64, 2)
        self.timer = mlp(context + 5, 1, hidden, 2)

        self.register_buffer("event_temperature", torch.ones(1))
        self.register_buffer("event_bias", torch.zeros(3))
        self.register_buffer("kind_radius", torch.zeros(8))

    # ---- dinamik ----

    def player_step(self, player_x, action):

        features = torch.cat([
            torch.stack([player_x / 30, (WIDTH - player_x) / 30], -1),
            F.one_hot(action, 3).float()
        ], -1)

        return player_x + 24 * self.player(features).squeeze(-1)

    def object_step(self, x, y, speed, radius, trash):

        features = torch.stack([
            x / 150 - 1,
            (y - 300) / 200,
            speed / 10,
            radius / 16,
            trash.float()
        ], -1)

        delta = self.objects(features)

        return (
            x + 10 * delta[..., 0],
            y + 50 * delta[..., 1],
            speed + delta[..., 2]
        )

    def event_logits(self, player_x, next_player_x, action,
                     x, y, next_y, speed, radius, trash):

        player_x = player_x[..., None].expand_as(x)
        next_player_x = next_player_x[..., None].expand_as(x)
        action = action[..., None].expand_as(x)
        dx0 = (x - player_x) / 40
        dx1 = (x - next_player_x) / 40

        features = torch.cat([
            torch.stack([
                dx0, dx1, dx0.abs(), dx1.abs(),
                (y - 400) / 50,
                (next_y - 400) / 50,
                (y - radius - 400) / 50,
                (next_y + radius - 400) / 50,
                speed / 10,
                radius / 16,
                trash.float()
            ], -1),
            F.one_hot(action, 3).float()
        ], -1)

        logits = self.event(features)

        return logits / self.event_temperature + self.event_bias

    def rollout(self, batch):
        """Acik dongu tahmin: yalnizca baslangic durumu ve hareketler verilir.

        Cikti (B, H, 16): adim olay logitleri, konumlar ve birikimli
        [hayatta, yakalandi, cikti] olasiliklari.
        """

        player_x = batch["player_x0"]
        x, y, speed = batch["x0"], batch["y0"], batch["speed0"]
        radius, trash = batch["radius0"], batch["trash0"]

        survive = torch.ones_like(x)
        caught = torch.zeros_like(x)
        exited = torch.zeros_like(x)

        keys = ["player_x", "x", "y", "speed", "logits", "cum"]
        out = {key: [] for key in keys}

        for k in range(batch["action"].shape[1]):

            action = batch["action"][:, k]
            next_player = self.player_step(player_x, action)
            next_x, next_y, next_speed = self.object_step(
                x, y, speed, radius, trash
            )
            logits = self.event_logits(
                player_x, next_player, action,
                x, y, next_y, speed, radius, trash
            )
            p = logits.float().softmax(-1)

            caught = caught + survive * p[..., 1]
            exited = exited + survive * p[..., 2]
            survive = survive * p[..., 0]

            player_x, x, y, speed = next_player, next_x, next_y, next_speed

            out["player_x"].append(player_x)
            out["x"].append(x)
            out["y"].append(y)
            out["speed"].append(speed)
            out["logits"].append(logits)
            out["cum"].append(torch.stack([survive, caught, exited], -1))

        return {key: torch.stack(value, 1) for key, value in out.items()}

    # ---- dogma ----

    @staticmethod
    def context(level, phase, ratio):

        return torch.cat([
            F.one_hot(level - 1, LEVELS).float(),
            phase[..., None],
            ratio[..., None]
        ], -1)

    def speed_distribution(self, kind, level):

        features = torch.cat([
            F.one_hot(kind, 8).float(),
            F.one_hot(level - 1, LEVELS).float()
        ], -1)
        weight, mean, scale = self.spawn_speed(features).float().chunk(3, -1)

        return (
            weight.log_softmax(-1),
            10 + 5 * mean,
            F.softplus(scale) * 3 + 0.2
        )

    def next_ratio(self, context, spawn_class):

        features = torch.cat(
            [context, F.one_hot(spawn_class, 5).float()], -1
        )

        return self.timer(features).squeeze(-1)

    def predict_spawn_y(self, spawn_class, speed):

        features = torch.stack([speed / 10], -1)
        features = torch.cat(
            [F.one_hot(spawn_class - 1, 4).float(), features], -1
        )

        return 100 * self.spawn_y(features).squeeze(-1)

    @torch.no_grad()
    def sample_spawn(self, level, phase, ratio, generator=None):
        """Bir karar adimi icin olasi dogmalari ornekler (MPC icin)."""

        context = self.context(level, phase, ratio)

        def draw(probabilities):
            return torch.multinomial(
                probabilities, 1, generator=generator
            ).squeeze(-1)

        spawn_class = draw(self.spawn_class(context).softmax(-1))
        kind = draw(
            self.spawn_kind(F.one_hot(level - 1, LEVELS).float()).softmax(-1)
        )
        kind_hot = F.one_hot(kind, 8).float()
        x_bin = draw(self.spawn_x(kind_hot).softmax(-1))
        noise = torch.rand(x_bin.shape, generator=generator,
                           device=x_bin.device)
        x = (x_bin + noise) * (WIDTH / X_BINS)

        log_weight, mean, scale = self.speed_distribution(kind, level)
        component = draw(log_weight.exp())[..., None]
        speed = mean.gather(-1, component).squeeze(-1)
        speed = speed + scale.gather(-1, component).squeeze(-1) * torch.randn(
            speed.shape, generator=generator, device=speed.device
        )
        y = self.predict_spawn_y(spawn_class.clamp(min=1), speed)

        return {
            "spawned": spawn_class > 0,
            "kind": kind,
            "trash": kind >= 4,
            "radius": self.kind_radius[kind],
            "x": x,
            "speed": speed,
            "y": y,
            "next_ratio": self.next_ratio(context, spawn_class)
        }

    def dynamics_parts(self):
        return [self.player, self.objects, self.event]

    def spawn_parts(self):
        return [
            self.spawn_class, self.spawn_kind, self.spawn_x,
            self.spawn_speed, self.spawn_y, self.timer
        ]
