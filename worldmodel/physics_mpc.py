"""REFERANS: gercek fizik kurallariyla ayni CEM planlayicisi.

Yalnizca --planner physics secildiginde kullanilir; ogrenilmis planlayici
bu modulu iceri aktarmaz. Gelecekteki dogmalari bilmez ve orneklemez.
"""

import torch

from game import WIDTH
from scenarios import get_scenario

from worldmodel.dataset import CAUGHT, EXITED, FRAMES
from worldmodel.references import physics_reference


class PhysicsPredictor:

    def __init__(self, device, scenario="normal"):

        self.device = device
        self.scenario = scenario
        self.config = get_scenario(scenario)

        if self.config.chaotic:
            raise ValueError("Fizik referansi chaos senaryosunu desteklemez")

        self.iteration = None

    def prepare(self, state, config, generator):

        present = len(state.x)
        size = max(1, present)

        def pad(value, fill):
            out = torch.full(
                (size,), fill, dtype=value.dtype, device=self.device
            )
            out[:present] = value
            return out

        values = {
            "x0": pad(state.x, 0.0),
            "y0": pad(state.y, 0.0),
            "speed0": pad(state.speed, 0.0),
            "radius0": pad(state.radius, 0.0)
        }
        steps = torch.arange(config.horizon, device=self.device)
        y = values["y0"] + values["speed0"] * FRAMES * steps[:, None]
        exists = torch.zeros(size, dtype=torch.bool, device=self.device)
        exists[:present] = True

        return {
            **values,
            "player_x0": state.player_x,
            "exists0": exists,
            "trash": pad(state.trash, False)[None],
            "x": values["x0"].expand(1, config.horizon, size),
            "y": y[None],
            "exists": exists.expand(1, config.horizon, size)
        }

    def events(self, prepared, actions):

        count, horizon = actions.shape
        size = len(prepared["x0"])
        batch = {
            key: prepared[key].expand(count, size)
            for key in ("x0", "y0", "speed0", "radius0")
        }
        batch["player_x0"] = torch.full(
            (count,), prepared["player_x0"], device=self.device
        )
        batch["action"] = actions

        status = physics_reference(batch, self.scenario)   # (C, H, N)
        exists = prepared["exists0"]
        catch = ((status == CAUGHT) & exists).float()[:, None]
        exited = ((status == EXITED) & exists).float()[:, None]

        half = self.config.player_width / 2
        player = batch["player_x0"]
        path = []

        for k in range(horizon):
            move = (actions[:, k] == 2).float() - (actions[:, k] == 1).float()
            for _ in range(FRAMES):
                player = (player + move * self.config.player_speed).clamp(
                    half, WIDTH - half
                )
            path.append(player)

        return catch, exited, torch.stack(path, 1)
