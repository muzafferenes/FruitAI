"""Reaktif referans: gelecegi simule etmez, yalnizca mevcut gozleme bakar.

Kurallar (her karar icin):
  1. Henuz gecmemis nesnelerden, sepete varma suresi (tta, kare) kisa olan
     copler "tehdit"tir.
  2. Hedef: yetisilebilir meyveler arasinda sepete en yakin zamanda inen.
  3. Uc harekete (bekle, sol, sag) bakilir: tehditlerle yanal bosluk en az
     `margin` kalan guvenli hareketler arasindan meyveye en yaklastiran secilir;
     guvenli hareket yoksa bosluk en buyuk olan secilir.
Bu bir arama veya model degildir; tta tek bir bolme islemidir.
"""

from dataclasses import dataclass

import torch

from game import PLAYER_Y, WIDTH
from scenarios import get_scenario

from worldmodel.data_wrapper import CATCH_DEPTH
from worldmodel.planner import decode_observation

CPU = torch.device("cpu")


@dataclass(frozen=True)
class ReactiveConfig:
    danger_frames: float = 40.0   # tta bu kareden kisaysa cop tehdit
    margin: float = 10.0          # guvenli sayilan en az yanal bosluk (px)
    scenario: str = "normal"


class ReactiveAgent:

    device = CPU
    iteration = None

    def __init__(self, config=None):

        self.config = config or ReactiveConfig()
        scenario = get_scenario(self.config.scenario)
        self.half = scenario.player_width / 2
        self.speed = scenario.player_speed

    def reset(self, seed):
        pass

    def _moved(self, player_x, action):

        move = 4 * self.speed * ((action == 2) - (action == 1))

        return min(WIDTH - self.half, max(self.half, player_x + move))

    def act(self, observation):

        state = decode_observation(observation, CPU)
        player_x = state.player_x
        objects = zip(
            state.x.tolist(), state.y.tolist(), state.speed.tolist(),
            state.radius.tolist(), state.trash.tolist()
        )

        threats, fruits = [], []

        for x, y, speed, radius, is_trash in objects:

            if y - radius > PLAYER_Y + CATCH_DEPTH:
                continue  # sepeti gecti

            tta = max(0.0, (PLAYER_Y - y - radius) / max(speed, 1e-6))

            if is_trash:
                if tta <= self.config.danger_frames:
                    threats.append((x, radius))
            else:
                reach = max(0.0, abs(x - player_x) - self.half) / self.speed
                if reach <= tta + 4:
                    fruits.append((tta, x))

        target = min(fruits)[1] if fruits else None
        options = []

        for action in (0, 1, 2):

            moved = self._moved(player_x, action)
            clearance = min(
                (abs(x - moved) - (self.half + r) for x, r in threats),
                default=float("inf")
            )
            cost = (
                abs(target - moved) if target is not None
                else 0.0 if action == 0 else 1.0
            ) + 0.01 * (action != 0)
            options.append((action, clearance, cost, abs(moved - WIDTH / 2)))

        safe = [o for o in options if o[1] >= self.config.margin]

        if safe:
            return min(safe, key=lambda o: (o[2], o[0]))[0]

        return max(options, key=lambda o: (o[1], -o[3], -o[0]))[0]
