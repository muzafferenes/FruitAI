
import argparse
from pathlib import Path

import pygame
import torch
from stable_baselines3 import DQN

from environment import FruitEnv
from scenarios import SCENARIOS


ROOT = Path(__file__).resolve().parent

GROUPS = ["A", "B", "C", "D", "E"]

PENALTIES = {
    "A": "-5",
    "B": "-10",
    "C": "-20",
    "D": "-50",
    "E": "Dynamic"
}

COLORS = {
    "A": (148, 163, 184),
    "B": (56, 189, 248),
    "C": (129, 140, 248),
    "D": (245, 158, 11),
    "E": (34, 197, 94)
}

FRUIT_COLORS = {
    "apple": (239, 68, 68),
    "orange": (249, 115, 22),
    "banana": (250, 204, 21),
    "grape": (168, 85, 247)
}

TRASH_COLORS = {
    "can": (148, 163, 184),
    "bag": (71, 85, 105),
    "bottle": (96, 165, 250),
    "brick": (153, 80, 60)
}

ACTIONS = ["STAY", "LEFT", "RIGHT"]

BG = (12, 16, 24)
PANEL = (22, 29, 41)
WHITE = (241, 245, 249)
MUTED = (148, 163, 184)
RED = (239, 68, 68)
GREEN = (34, 197, 94)

PANEL_W = 246
PANEL_H = 650
GAP = 10

SCREEN_W = PANEL_W * 5 + GAP * 6
SCREEN_H = 780

GAME_SCALE = 0.75


class ArenaAgent:

    def __init__(self, group, seed, scenario, game_seed):

        self.group = group
        self.seed = seed

        path = (
            ROOT / "models"
            / f"DQN_{group}_seed{seed}_2000000"
            / "final_model.zip"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        self.model = DQN.load(
            str(path),
            device="cpu"
        )

        self.model.policy.set_training_mode(False)

        self.env = None

        self.reset(scenario, game_seed)

    def reset(self, scenario, game_seed):

        if self.env is not None:
            self.env.close()

        self.env = FruitEnv(
            group=self.group,
            scenario=scenario,
            max_seconds=300,
            frame_skip=4
        )

        self.obs, self.info = self.env.reset(
            seed=game_seed
        )

        self.done = False
        self.completed = False
        self.action = 0
        self.q_values = [0.0, 0.0, 0.0]
        self.last_reward = 0.0
        self.reward_flash = 0

    def step(self):

        if self.done:
            return

        with torch.inference_mode():

            obs_tensor, _ = (
                self.model.policy.obs_to_tensor(
                    self.obs
                )
            )

            q = self.model.q_net(obs_tensor)

            self.q_values = (
                q.cpu().numpy()[0].tolist()
            )

            self.action = int(q.argmax(dim=1).item())

        (
            self.obs,
            reward,
            terminated,
            truncated,
            self.info
        ) = self.env.step(self.action)

        self.done = terminated or truncated
        self.completed = truncated

        if reward != 0:

            self.last_reward = reward
            self.reward_flash = 12

        elif self.reward_flash > 0:

            self.reward_flash -= 1


def text(
    surface,
    value,
    font,
    x,
    y,
    color=WHITE
):

    image = font.render(
        str(value),
        True,
        color
    )

    surface.blit(image, (x, y))


def draw_object(surface, obj, ox, oy):

    x = int(ox + obj.x * GAME_SCALE)
    y = int(oy + obj.y * GAME_SCALE)

    r = max(
        3,
        int(obj.radius * GAME_SCALE)
    )

    if obj.is_trash:

        color = TRASH_COLORS.get(
            obj.kind,
            MUTED
        )

        rect = pygame.Rect(
            x - r,
            y - r,
            r * 2,
            r * 2
        )

        pygame.draw.rect(
            surface,
            color,
            rect,
            border_radius=3
        )

        pygame.draw.rect(
            surface,
            RED,
            rect,
            width=2,
            border_radius=3
        )

        pygame.draw.line(
            surface,
            RED,
            (x-r+3, y-r+3),
            (x+r-3, y+r-3),
            2
        )

    else:

        color = FRUIT_COLORS.get(
            obj.kind,
            GREEN
        )

        pygame.draw.circle(
            surface,
            color,
            (x, y),
            r
        )

        pygame.draw.line(
            surface,
            GREEN,
            (x, y-r),
            (x+4, y-r-4),
            2
        )


def draw_agent(
    screen,
    agent,
    index,
    rank,
    fonts
):

    small, normal, large = fonts

    x = GAP + index * (PANEL_W + GAP)
    y = 95

    color = COLORS[agent.group]
    game = agent.env.game

    rect = pygame.Rect(
        x,
        y,
        PANEL_W,
        PANEL_H
    )

    pygame.draw.rect(
        screen,
        PANEL,
        rect,
        border_radius=10
    )

    pygame.draw.rect(
        screen,
        color,
        rect,
        width=2,
        border_radius=10
    )

    text(
        screen,
        f"AI {agent.group}",
        large,
        x+12,
        y+10,
        color
    )

    text(
        screen,
        f"#{rank}",
        normal,
        x+200,
        y+14,
        color
    )

    text(
        screen,
        f"Penalty: {PENALTIES[agent.group]}",
        small,
        x+12,
        y+40,
        MUTED
    )

    text(
        screen,
        f"Score: {game.score}",
        normal,
        x+12,
        y+62
    )

    text(
        screen,
        f"Level: {game.level}",
        small,
        x+150,
        y+65
    )

    for i in range(3):

        pygame.draw.circle(
            screen,
            RED if i < game.lives else (55, 65, 81),
            (x+20+i*19, y+98),
            6
        )

    text(
        screen,
        f"{game.frame / 60:.1f}s",
        small,
        x+160,
        y+90
    )

    ox = x+10
    oy = y+112

    game_rect = pygame.Rect(
        ox,
        oy,
        int(300 * GAME_SCALE),
        int(550 * GAME_SCALE)
    )

    pygame.draw.rect(
        screen,
        BG,
        game_rect,
        border_radius=5
    )

    for gy in range(0, game_rect.height, 40):

        pygame.draw.line(
            screen,
            (29, 37, 49),
            (ox, oy+gy),
            (ox+game_rect.width, oy+gy)
        )

    previous_clip = screen.get_clip()
    screen.set_clip(game_rect)

    for obj in game.objects:

        draw_object(
            screen,
            obj,
            ox,
            oy
        )

    basket_w = int(
        game.player_width * GAME_SCALE
    )

    basket_x = int(
        ox + game.player_x * GAME_SCALE
    )

    basket_y = int(
        oy + 480 * GAME_SCALE
    )

    basket = pygame.Rect(
        basket_x - basket_w//2,
        basket_y,
        basket_w,
        14
    )

    pygame.draw.rect(
        screen,
        color,
        basket,
        border_radius=4
    )

    if agent.reward_flash > 0:

        reward = agent.last_reward

        text(
            screen,
            f"{reward:+.1f}",
            normal,
            basket_x-18,
            basket_y-28,
            GREEN if reward > 0 else RED
        )

    screen.set_clip(previous_clip)

    if agent.done:

        overlay = pygame.Surface(
            game_rect.size,
            pygame.SRCALPHA
        )

        overlay.fill((0, 0, 0, 175))

        screen.blit(
            overlay,
            game_rect.topleft
        )

        text(
            screen,
            "COMPLETED" if agent.completed
            else "GAME OVER",
            large,
            x+45,
            oy+180,
            GREEN if agent.completed else RED
        )

    q_y = y+535

    text(
        screen,
        "LIVE Q-VALUES",
        small,
        x+12,
        q_y,
        MUTED
    )

    for i, value in enumerate(agent.q_values):

        selected = i == agent.action

        row_y = q_y+23+i*22

        if selected:

            pygame.draw.rect(
                screen,
                (38, 50, 65),
                (x+8, row_y-2, PANEL_W-16, 21),
                border_radius=4
            )

        text(
            screen,
            ACTIONS[i],
            small,
            x+15,
            row_y,
            color if selected else MUTED
        )

        text(
            screen,
            f"{value:.3f}",
            small,
            x+145,
            row_y,
            color if selected else WHITE
        )

    text(
        screen,
        "FINISHED" if agent.done
        else f"ACTION: {ACTIONS[agent.action]}",
        small,
        x+12,
        y+625,
        RED if agent.done else color
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        choices=[42, 123, 456]
    )

    parser.add_argument(
        "--scenario",
        default="normal",
        choices=list(SCENARIOS)
    )

    parser.add_argument(
        "--game-seed",
        type=int,
        default=50000
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    pygame.init()

    screen = pygame.display.set_mode(
        (SCREEN_W, SCREEN_H)
    )

    pygame.display.set_caption(
        "FruitAI | Live AI Research Arena"
    )

    clock = pygame.time.Clock()

    small = pygame.font.SysFont("Arial", 14)
    normal = pygame.font.SysFont("Arial", 19)
    large = pygame.font.SysFont("Arial", 25, bold=True)
    title_font = pygame.font.SysFont("Arial", 30, bold=True)

    fonts = (small, normal, large)

    scenarios = list(SCENARIOS)

    scenario = args.scenario
    seed = args.seed
    game_seed = args.game_seed

    speed = 1
    paused = False
    running = True

    agents = []

    def load_agents():

        for agent in agents:
            agent.env.close()

        agents.clear()

        for group in GROUPS:

            agents.append(
                ArenaAgent(
                    group,
                    seed,
                    scenario,
                    game_seed
                )
            )

    def reset_agents():

        for agent in agents:

            agent.reset(
                scenario,
                game_seed
            )

    load_agents()

    accumulator = 0.0

    while running:

        dt = min(
            clock.tick(60) / 1000.0,
            0.1
        )

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False

                elif event.key == pygame.K_SPACE:

                    paused = not paused

                elif event.key == pygame.K_r:

                    reset_agents()
                    paused = False

                elif event.key == pygame.K_n:

                    game_seed += 1
                    reset_agents()
                    paused = False

                elif event.key == pygame.K_s:

                    idx = scenarios.index(scenario)

                    scenario = scenarios[
                        (idx+1) % len(scenarios)
                    ]

                    reset_agents()
                    paused = False

                elif event.key == pygame.K_t:

                    seeds = [42, 123, 456]

                    seed = seeds[
                        (seeds.index(seed)+1) % 3
                    ]

                    load_agents()
                    paused = False

                elif event.key == pygame.K_UP:

                    speed = min(8, speed*2)

                elif event.key == pygame.K_DOWN:

                    speed = max(1, speed//2)

        if not paused:

            accumulator += dt * 15 * speed

            while accumulator >= 1:

                for agent in agents:
                    agent.step()

                accumulator -= 1

        else:

            accumulator = 0.0

        screen.fill(BG)

        text(
            screen,
            "FruitAI | LIVE AI ARENA",
            title_font,
            15,
            10
        )

        text(
            screen,
            f"Scenario: {scenario}  |  "
            f"Training seed: {seed}  |  "
            f"Game seed: {game_seed}  |  "
            f"Speed: {speed}x",
            normal,
            15,
            48,
            MUTED
        )

        alive = sum(
            not agent.done
            for agent in agents
        )

        status = (
            "PAUSED" if paused
            else "FINISHED" if alive == 0
            else f"ACTIVE: {alive}/5"
        )

        text(
            screen,
            status,
            normal,
            SCREEN_W-160,
            20,
            GREEN
        )

        ranking = sorted(
            agents,
            key=lambda a: (
                a.env.game.score,
                a.env.game.frame
            ),
            reverse=True
        )

        ranks = {
            agent.group: i+1
            for i, agent in enumerate(ranking)
        }

        for i, agent in enumerate(agents):

            draw_agent(
                screen,
                agent,
                i,
                ranks[agent.group],
                fonts
            )

        text(
            screen,
            "SPACE: Pause  |  R: Restart  |  "
            "N: New game seed  |  S: Scenario  |  "
            "T: Training seed  |  UP/DOWN: Speed  |  ESC: Exit",
            small,
            15,
            SCREEN_H-23,
            MUTED
        )

        pygame.display.flip()

    for agent in agents:

        agent.env.close()

    pygame.quit()


if __name__ == "__main__":

    main()
