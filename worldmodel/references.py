"""Elle yazilmis fizik referansi. YALNIZCA karsilastirma icindir.

Bu modul model.py ve train_wm.py tarafindan iceri aktarilmaz.
"""

import torch

from game import PLAYER_Y, HEIGHT, WIDTH
from scenarios import get_scenario

from worldmodel.data_wrapper import CATCH_DEPTH
from worldmodel.dataset import ALIVE, CAUGHT, EXITED, FRAMES


def physics_reference(batch, scenario="normal"):
    """Birikimli olay durumu (B, H, 16); dogmalar dikkate alinmaz."""

    config = get_scenario(scenario)

    if config.chaotic:
        raise ValueError("Fizik referansi chaos hizlarini da veriden alir")

    half = config.player_width / 2
    player = batch["player_x0"].clone()
    x, y = batch["x0"], batch["y0"].clone()
    speed, radius = batch["speed0"], batch["radius0"]
    status = torch.zeros_like(x, dtype=torch.long)
    history = []

    for k in range(batch["action"].shape[1]):

        action = batch["action"][:, k]
        move = ((action == 2).float() - (action == 1).float())

        for _ in range(FRAMES):

            player = (player + move * config.player_speed).clamp(
                half, WIDTH - half
            )
            old_y = y
            y = y + speed
            hit = (
                ((x - player[:, None]).abs() <= half + radius)
                & (old_y - radius <= PLAYER_Y + CATCH_DEPTH)
                & (y + radius >= PLAYER_Y)
            )
            alive = status == ALIVE
            status = torch.where(alive & hit, CAUGHT, status)
            status = torch.where(
                alive & ~hit & (y - radius > HEIGHT), EXITED, status
            )

        history.append(status)

    return torch.stack(history, 1)
