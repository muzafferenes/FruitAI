
from reward_system import get_trash_penalty
from scenarios import get_scenario
import random
from dataclasses import dataclass


WIDTH = 300
HEIGHT = 550

PLAYER_WIDTH = 60
PLAYER_SPEED = 6
PLAYER_Y = 480

MAX_OBJECTS = 16
MAX_LEVEL = 20
FPS = 60


FRUIT_TYPES = {
    "apple": (13, 4.5, 9.0),
    "orange": (14, 4.0, 9.5),
    "banana": (12, 5.0, 9.5),
    "grape": (10, 4.5, 9.5)
}

TRASH_TYPES = {
    "can": (10, 6.0, 10.0),
    "bag": (24, 4.5, 7.5),
    "bottle": (16, 5.5, 8.5),
    "brick": (19, 8.0, 11.0)
}


@dataclass
class RewardConfig:
    fruit: float = 10.0
    missed_fruit: float = -2.0
    trash: float = -20.0
    game_over: float = -30.0
    group: str = None


@dataclass
class FallingObject:
    x: float
    y: float
    speed: float
    kind: str
    radius: int
    is_trash: bool


class FruitGame:

    def __init__(
        self,
        reward_config=None,
        scenario="normal"
    ):

        self.scenario = get_scenario(scenario)

        self.player_width = self.scenario.player_width
        self.player_speed = self.scenario.player_speed

        self.rng = random.Random()

        self.reward_config = (
            reward_config or RewardConfig()
        )

        self.reset()

    def reset(self, seed=None):

        if seed is not None:
            self.rng.seed(seed)

        self.player_x = WIDTH / 2
        self.objects = []

        self.score = 0
        self.lives = 3
        self.frame = 0
        self.level = 1
        self.done = False

        self.spawn_timer = 0

        self.fruits_spawned = 0
        self.fruits_caught = 0
        self.fruits_missed = 0

        self.trash_spawned = 0
        self.trash_caught = 0
        self.trash_avoided = 0

        self.total_reward = 0.0

    @property
    def trash_probability(self):

        return min(
            self.scenario.initial_trash_probability
            + (self.level - 1) * 0.035,
            0.85
        )

    @property
    def spawn_interval(self):

        base = max(
            10,
            40 - (self.level - 1) * 2
        )

        multiplier = self.scenario.spawn_multiplier

        if self.scenario.chaotic:

            phase = (self.frame // (FPS * 5)) % 3

            multiplier *= (
                0.6,
                1.3,
                0.85
            )[phase]

        return max(
            1,
            round(base * multiplier)
        )

    def spawn_object(self):

        if len(self.objects) >= MAX_OBJECTS:
            return

        is_trash = (
            self.rng.random() < self.trash_probability
        )

        types = (
            TRASH_TYPES if is_trash else FRUIT_TYPES
        )

        kind = self.rng.choice(list(types.keys()))

        radius, min_speed, max_speed = types[kind]

        level_factor = self.level - 1

        min_speed *= 1 + level_factor * 0.10
        max_speed *= 1 + level_factor * 0.08

        speed = self.rng.uniform(
            min_speed,
            max_speed
        )

        speed *= self.scenario.speed_multiplier

        if self.scenario.chaotic:

            speed *= self.rng.uniform(
                0.7,
                1.5
            )

        obj = FallingObject(
            x=self.rng.uniform(
                radius,
                WIDTH - radius
            ),
            y=60,
            speed=speed,
            kind=kind,
            radius=radius,
            is_trash=is_trash
        )

        self.objects.append(obj)

        if is_trash:
            self.trash_spawned += 1
        else:
            self.fruits_spawned += 1

    def step(self, action):

        if self.done:
            return 0.0

        if action not in (0, 1, 2):
            raise ValueError("Invalid action")

        reward = 0.0

        self.frame += 1

        # 0 = bekle, 1 = sol, 2 = sag

        if action == 1:

            self.player_x -= self.player_speed

        elif action == 2:

            self.player_x += self.player_speed

        self.player_x = max(
            self.player_width / 2,
            min(
                WIDTH - self.player_width / 2,
                self.player_x
            )
        )

        # Her 15 saniyede seviye artar

        self.level = min(
            MAX_LEVEL,
            1 + self.frame // (FPS * 15)
        )

        self.spawn_timer += 1

        if self.spawn_timer >= self.spawn_interval:

            self.spawn_timer = 0

            self.spawn_object()

        for obj in self.objects[:]:

            old_y = obj.y

            obj.y += obj.speed

            horizontal_hit = (
                abs(obj.x - self.player_x)
                <= self.player_width / 2 + obj.radius
            )

            vertical_hit = (
                old_y - obj.radius <= PLAYER_Y + 18
                and obj.y + obj.radius >= PLAYER_Y
            )

            if horizontal_hit and vertical_hit:

                self.objects.remove(obj)

                if obj.is_trash:

                    if self.reward_config.group is None:

                        penalty = self.reward_config.trash

                    else:

                        penalty = get_trash_penalty(
                            self.reward_config.group,
                            self.lives,
                            self.level
                        )

                    self.lives -= 1
                    self.trash_caught += 1

                    reward += penalty

                    if self.lives <= 0:

                        self.done = True

                        reward += (
                            self.reward_config.game_over
                        )

                        break

                else:

                    self.score += 10
                    self.fruits_caught += 1

                    reward += self.reward_config.fruit

            elif obj.y - obj.radius > HEIGHT:

                self.objects.remove(obj)

                if obj.is_trash:

                    self.trash_avoided += 1

                else:

                    self.fruits_missed += 1

                    reward += (
                        self.reward_config.missed_fruit
                    )

        self.total_reward += reward

        return reward

    def get_stats(self):

        resolved_fruits = (
            self.fruits_caught + self.fruits_missed
        )

        resolved_trash = (
            self.trash_caught + self.trash_avoided
        )

        return {
            "score": self.score,
            "level": self.level,
            "lives": self.lives,

            "survival_seconds": self.frame / FPS,

            "fruits_spawned": self.fruits_spawned,
            "fruits_caught": self.fruits_caught,
            "fruits_missed": self.fruits_missed,

            "trash_spawned": self.trash_spawned,
            "trash_caught": self.trash_caught,
            "trash_avoided": self.trash_avoided,

            "fruit_catch_rate": (
                self.fruits_caught
                / max(1, resolved_fruits)
            ),

            "trash_avoid_rate": (
                self.trash_avoided
                / max(1, resolved_trash)
            ),

            "total_reward": self.total_reward
        }


class GameRenderer:

    def __init__(self):

        import pygame

        self.pg = pygame

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption("FruitAI")

        self.font = pygame.font.SysFont(
            "arial",
            18
        )

        self.small_font = pygame.font.SysFont(
            "arial",
            14
        )

        self.big_font = pygame.font.SysFont(
            "arial",
            42,
            bold=True
        )

    def draw_object(self, obj):

        pg = self.pg
        screen = self.screen

        x = int(obj.x)
        y = int(obj.y)
        r = obj.radius

        if obj.kind == "apple":

            pg.draw.circle(
                screen,
                (225, 55, 55),
                (x, y),
                r
            )

            pg.draw.ellipse(
                screen,
                (80, 190, 90),
                (x, y - r - 4, 10, 6)
            )

        elif obj.kind == "orange":

            pg.draw.circle(
                screen,
                (255, 150, 30),
                (x, y),
                r
            )

        elif obj.kind == "banana":

            pg.draw.arc(
                screen,
                (250, 220, 60),
                (x - r, y - r, r * 2, r * 2),
                3.14,
                6.28,
                7
            )

        elif obj.kind == "grape":

            for dx, dy in [
                (-5, -5),
                (5, -5),
                (-5, 4),
                (5, 4),
                (0, 10)
            ]:

                pg.draw.circle(
                    screen,
                    (155, 75, 220),
                    (x + dx, y + dy),
                    5
                )

        elif obj.kind == "can":

            pg.draw.rect(
                screen,
                (160, 170, 185),
                (x - r, y - r, 2 * r, 2 * r),
                border_radius=3
            )

            pg.draw.line(
                screen,
                (230, 70, 70),
                (x - r, y),
                (x + r, y),
                4
            )

        elif obj.kind == "bag":

            pg.draw.circle(
                screen,
                (75, 80, 90),
                (x, y),
                r
            )

            pg.draw.polygon(
                screen,
                (110, 115, 125),
                [
                    (x - 8, y - r + 3),
                    (x + 8, y - r + 3),
                    (x, y - r - 5)
                ]
            )

        elif obj.kind == "bottle":

            pg.draw.rect(
                screen,
                (100, 175, 190),
                (x - r, y - r, 2 * r, 2 * r),
                border_radius=6
            )

            pg.draw.rect(
                screen,
                (225, 225, 225),
                (x - 5, y - r, 10, 6)
            )

        elif obj.kind == "brick":

            pg.draw.rect(
                screen,
                (155, 80, 65),
                (x - r, y - r, 2 * r, 2 * r),
                border_radius=3
            )

            pg.draw.line(
                screen,
                (215, 155, 130),
                (x - r, y),
                (x + r, y),
                2
            )

        # Coplerin kirmizi cercevesi

        if obj.is_trash:

            pg.draw.circle(
                screen,
                (245, 80, 80),
                (x, y),
                r + 2,
                2
            )

    def draw(self, game):

        pg = self.pg
        screen = self.screen

        screen.fill((20, 28, 45))

        # Arka plan izgara

        for x in range(0, WIDTH, 50):

            pg.draw.line(
                screen,
                (27, 36, 54),
                (x, 55),
                (x, HEIGHT)
            )

        for y in range(55, HEIGHT, 50):

            pg.draw.line(
                screen,
                (27, 36, 54),
                (0, y),
                (WIDTH, y)
            )

        for obj in game.objects:

            self.draw_object(obj)

        # Karakter

        px = int(game.player_x)

        half = game.player_width // 2

        pg.draw.circle(
            screen,
            (240, 190, 145),
            (px, PLAYER_Y + 30),
            11
        )

        pg.draw.rect(
            screen,
            (70, 145, 235),
            (px - 12, PLAYER_Y + 40, 24, 23),
            border_radius=5
        )

        # Sepet

        pg.draw.polygon(
            screen,
            (185, 125, 65),
            [
                (px - half, PLAYER_Y),
                (px + half, PLAYER_Y),
                (px + half - 8, PLAYER_Y + 18),
                (px - half + 8, PLAYER_Y + 18)
            ]
        )

        pg.draw.line(
            screen,
            (245, 195, 110),
            (px - half, PLAYER_Y),
            (px + half, PLAYER_Y),
            4
        )

        # Bilgi paneli

        pg.draw.rect(
            screen,
            (35, 48, 70),
            (0, 0, WIDTH, 55)
        )

        hud = (
            f"Score: {game.score}   "
            f"Lives: {game.lives}   "
            f"Level: {game.level}"
        )

        screen.blit(
            self.font.render(
                hud,
                True,
                (255, 255, 255)
            ),
            (12, 5)
        )

        details = (
            f"Time: {game.frame / FPS:.1f}s   "
            f"Trash: {game.trash_probability * 100:.0f}%"
        )

        screen.blit(
            self.small_font.render(
                details,
                True,
                (180, 195, 215)
            ),
            (12, 30)
        )

        if game.done:

            overlay = pg.Surface(
                (WIDTH, HEIGHT),
                pg.SRCALPHA
            )

            overlay.fill((0, 0, 0, 190))

            screen.blit(overlay, (0, 0))

            lines = [
                "GAME OVER",
                f"Score: {game.score}",
                f"Level: {game.level}",
                f"Survival: {game.frame / FPS:.1f}s",
                "Press R to restart"
            ]

            for i, line in enumerate(lines):

                font = (
                    self.big_font
                    if i == 0
                    else self.font
                )

                color = (
                    (255, 90, 90)
                    if i == 0
                    else (255, 255, 255)
                )

                surface = font.render(
                    line,
                    True,
                    color
                )

                screen.blit(
                    surface,
                    surface.get_rect(
                        center=(
                            WIDTH / 2,
                            170 + i * 45
                        )
                    )
                )

        pg.display.flip()

    def close(self):

        self.pg.quit()
