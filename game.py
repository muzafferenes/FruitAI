
import random
from dataclasses import dataclass

WIDTH = 600
HEIGHT = 700
PLAYER_WIDTH = 80
PLAYER_SPEED = 7
PLAYER_Y = 625
MAX_OBJECTS = 8


@dataclass
class FallingObject:
    x: float
    y: float
    speed: float
    kind: str
    radius: int = 15


class FruitGame:

    def __init__(self):
        self.rng = random.Random()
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

        self.fruits_spawned = 0
        self.fruits_caught = 0
        self.fruits_missed = 0
        self.trash_spawned = 0
        self.trash_caught = 0
        self.trash_avoided = 0

    def spawn_object(self):
        if len(self.objects) >= MAX_OBJECTS:
            return

        trash_probability = min(
            0.20 + (self.level - 1) * 0.025, 0.45
        )

        if self.rng.random() < trash_probability:
            kind = "trash"
            self.trash_spawned += 1
        else:
            kind = self.rng.choice(
                ["apple", "orange", "banana", "grape"]
            )
            self.fruits_spawned += 1

        speed = self.rng.uniform(3, 5)
        speed += (self.level - 1) * 0.4

        self.objects.append(
            FallingObject(
                x=self.rng.uniform(20, WIDTH - 20),
                y=50,
                speed=speed,
                kind=kind
            )
        )

    def step(self, action):
        if self.done:
            return 0.0

        reward = 0.0
        self.frame += 1

        # 0 = bekle, 1 = sol, 2 = sag
        if action == 1:
            self.player_x -= PLAYER_SPEED
        elif action == 2:
            self.player_x += PLAYER_SPEED

        self.player_x = max(
            PLAYER_WIDTH / 2,
            min(WIDTH - PLAYER_WIDTH / 2, self.player_x)
        )

        self.level = min(10, 1 + self.frame // 1800)
        spawn_interval = max(15, 55 - self.level * 4)

        if self.frame % spawn_interval == 0:
            self.spawn_object()

        for obj in self.objects[:]:
            old_y = obj.y
            obj.y += obj.speed

            horizontal_hit = (
                abs(obj.x - self.player_x)
                <= PLAYER_WIDTH / 2 + obj.radius
            )

            vertical_hit = (
                old_y - obj.radius <= PLAYER_Y + 20
                and obj.y + obj.radius >= PLAYER_Y
            )

            if horizontal_hit and vertical_hit:
                self.objects.remove(obj)

                if obj.kind == "trash":
                    self.lives -= 1
                    self.trash_caught += 1
                    reward -= 20

                    if self.lives <= 0:
                        self.done = True
                        reward -= 30
                        break
                else:
                    self.score += 10
                    self.fruits_caught += 1
                    reward += 10

            elif obj.y - obj.radius > HEIGHT:
                self.objects.remove(obj)

                if obj.kind == "trash":
                    self.trash_avoided += 1
                else:
                    self.fruits_missed += 1
                    reward -= 2

        return reward


class GameRenderer:

    def __init__(self):
        import pygame

        self.pg = pygame
        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption("FruitAI")
        self.font = pygame.font.SysFont("arial", 24)
        self.big_font = pygame.font.SysFont(
            "arial", 48, bold=True
        )

    def draw(self, game):
        pg = self.pg
        screen = self.screen

        screen.fill((20, 28, 45))

        # Ust bilgi paneli
        pg.draw.rect(
            screen, (35, 48, 70),
            (0, 0, WIDTH, 50)
        )

        hud = (
            f"Score: {game.score}    "
            f"Lives: {game.lives}    "
            f"Level: {game.level}"
        )

        screen.blit(
            self.font.render(hud, True, (255, 255, 255)),
            (20, 12)
        )

        # Dusen nesneler
        colors = {
            "apple": (230, 65, 65),
            "orange": (255, 155, 40),
            "banana": (250, 220, 65),
            "grape": (155, 80, 220)
        }

        for obj in game.objects:
            x, y = int(obj.x), int(obj.y)

            if obj.kind == "trash":
                pg.draw.rect(
                    screen, (140, 150, 160),
                    (x - 13, y - 15, 26, 30),
                    border_radius=4
                )
                pg.draw.line(
                    screen, (240, 80, 80),
                    (x - 8, y - 8),
                    (x + 8, y + 8), 3
                )
                pg.draw.line(
                    screen, (240, 80, 80),
                    (x + 8, y - 8),
                    (x - 8, y + 8), 3
                )
            else:
                pg.draw.circle(
                    screen, colors[obj.kind],
                    (x, y), obj.radius
                )
                pg.draw.ellipse(
                    screen, (70, 190, 90),
                    (x, y - 22, 13, 9)
                )

        # Karakter ve sepet
        px = int(game.player_x)

        pg.draw.circle(
            screen, (240, 190, 145),
            (px, PLAYER_Y + 30), 12
        )

        pg.draw.rect(
            screen, (70, 145, 235),
            (px - 13, PLAYER_Y + 42, 26, 28),
            border_radius=5
        )

        pg.draw.polygon(
            screen, (185, 125, 65),
            [
                (px - 40, PLAYER_Y),
                (px + 40, PLAYER_Y),
                (px + 30, PLAYER_Y + 20),
                (px - 30, PLAYER_Y + 20)
            ]
        )

        pg.draw.line(
            screen, (240, 190, 110),
            (px - 40, PLAYER_Y),
            (px + 40, PLAYER_Y), 4
        )

        if game.done:
            overlay = pg.Surface(
                (WIDTH, HEIGHT), pg.SRCALPHA
            )
            overlay.fill((0, 0, 0, 180))
            screen.blit(overlay, (0, 0))

            title = self.big_font.render(
                "GAME OVER", True, (255, 90, 90)
            )

            subtitle = self.font.render(
                f"Score: {game.score} | Press R to restart",
                True, (255, 255, 255)
            )

            screen.blit(
                title,
                title.get_rect(center=(WIDTH / 2, 300))
            )
            screen.blit(
                subtitle,
                subtitle.get_rect(center=(WIDTH / 2, 365))
            )

        pg.display.flip()

    def close(self):
        self.pg.quit()
