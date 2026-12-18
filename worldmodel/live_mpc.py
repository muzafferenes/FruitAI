"""MPC'yi pygame ile canli izler.

    python -m worldmodel.live_mpc --checkpoint .../best.pt

SPACE: duraklat | N: yeni oyun | R: bastan | UP/DOWN: hiz | ESC: cikis
"""

import argparse

import pygame

from environment import FruitEnv
from game import GameRenderer, WIDTH, HEIGHT, PLAYER_Y

from worldmodel.evaluate_mpc import (
    add_planner_arguments, build_planner, check_seeds, PLANNER_VAL_SEEDS
)
from worldmodel.planner import ACTION_NAMES, first_action_summary

PANEL = 280
WHITE = (240, 244, 250)
MUTED = (140, 155, 180)
CYAN = (60, 220, 240)
COLORS = [(230, 230, 120), (240, 130, 220), (120, 230, 140)]


def make_renderer(screen):
    """Mevcut GameRenderer.draw_object'i kendi penceremizde kullanir."""

    renderer = GameRenderer.__new__(GameRenderer)
    renderer.pg = pygame
    renderer.screen = screen

    return renderer


def draw(screen, fonts, renderer, game, info, action, paused):

    small, large = fonts
    screen.fill((20, 28, 45))

    for obj in game.objects:
        renderer.draw_object(obj)

    summary = first_action_summary(info)

    # Tahmin edilen nesne yorungeleri (ilk gelecek; yeni dogmalar soluk)
    prepared = info["prepared"]
    x = prepared["x"].cpu().tolist()
    y = prepared["y"].cpu().tolist()
    exists = prepared["exists"].cpu().tolist()
    trash = prepared["trash"].cpu().tolist()
    present = len(info["state"].x)

    for future in range(len(x)):
        for j in range(len(x[future][0])):

            if future > 0 and j < present:
                continue

            points = [
                (int(x[future][k][j]), int(y[future][k][j]))
                for k in range(len(x[future]))
                if exists[future][k][j] and y[future][k][j] < HEIGHT
            ]
            color = (235, 90, 90) if trash[future][j] else (90, 210, 120)

            if j >= present:
                color = tuple(c // 2 for c in color)

            for point in points[1:]:
                pygame.draw.circle(screen, color, point, 2)

    # Sepet ve secilen rotanin hayalet konumlari
    half = game.player_width // 2
    pygame.draw.rect(
        screen, (185, 125, 65),
        (int(game.player_x) - half, PLAYER_Y, 2 * half, 18), border_radius=4
    )

    for px in info["best"]["path"].cpu().tolist()[1::2]:
        pygame.draw.line(
            screen, CYAN, (int(px), PLAYER_Y + 20), (int(px), PLAYER_Y + 30), 2
        )

    # Yan panel
    pygame.draw.rect(screen, (30, 40, 60), (WIDTH, 0, PANEL, HEIGHT))
    left = WIDTH + 12

    def text(value, y_position, color=WHITE, font=small, x_position=left):
        screen.blit(font.render(value, True, color), (x_position, y_position))

    text("ILK HAREKET  (puan / cop riski)", 10, MUTED)

    for a, item in enumerate(summary):
        top = 34 + a * 40
        selected = a == action

        if selected:
            pygame.draw.rect(
                screen, (55, 72, 105), (left - 6, top - 3, PANEL - 12, 36),
                border_radius=5
            )

        if item is None:
            text(f"{ACTION_NAMES[a]}: denenmedi", top, MUTED)
            continue

        text(
            f"{'> ' if selected else ''}{ACTION_NAMES[a]}  "
            f"{item['score']:+.1f}  /  %{100 * item['risk']:.0f}",
            top, COLORS[a]
        )
        pygame.draw.rect(
            screen, (235, 90, 90),
            (left, top + 22, int((PANEL - 30) * item["risk"]), 5)
        )

    # Rota grafigi: yatay = x konumu, asagidan yukari = zaman
    plot = pygame.Rect(left, 180, 250, 220)
    pygame.draw.rect(screen, (20, 28, 45), plot)
    text("ROTALAR (x, yukari = gelecek)", 160, MUTED)

    def route(path, color, width):
        values = [info["state"].player_x, *path]
        points = [
            (
                plot.left + v / WIDTH * plot.width,
                plot.bottom - k / (len(values) - 1) * plot.height
            )
            for k, v in enumerate(values)
        ]
        pygame.draw.lines(screen, color, False, points, width)

    for a, item in enumerate(summary):
        if item is not None:
            route(item["path"], COLORS[a], 1)

    route(info["best"]["path"].cpu().tolist(), CYAN, 3)

    text(f"Secilen: {ACTION_NAMES[action]}", 412, CYAN, large)
    text(f"Ufukta cop riski: %{100 * info['best']['risk']:.0f}", 445)
    text(f"Oyun sonu riski: %{100 * info['best']['death']:.0f}", 465)
    text(f"Skor {game.score}  Can {game.lives}  Seviye {game.level}", 495)
    text(f"Planlama: {info['ms']:.1f} ms", 515, MUTED)

    if paused or game.done:
        text("OYUN BITTI (N/R)" if game.done else "DURAKLADI", 260,
             WHITE, large, 70)


def main(argv=None):

    p = argparse.ArgumentParser()
    add_planner_arguments(p)
    p.add_argument("--seed", type=int, default=PLANNER_VAL_SEEDS.start)
    p.add_argument("--max-decisions", type=int, default=0)
    p.add_argument("--screenshot")
    args = p.parse_args(argv)

    check_seeds([args.seed])
    planner = build_planner(args)
    env = FruitEnv(scenario=args.scenario, max_seconds=300, frame_skip=4)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH + PANEL, HEIGHT))
    pygame.display.set_caption("FruitAI | World Model MPC")
    clock = pygame.time.Clock()
    fonts = (
        pygame.font.SysFont("arial", 14),
        pygame.font.SysFont("arial", 22, bold=True)
    )
    renderer = make_renderer(screen)

    def restart(seed):
        check_seeds([seed])
        planner.reset(seed)
        observation, _ = env.reset(seed=seed)
        return observation

    seed, speed, decisions = args.seed, 1, 0
    observation = restart(seed)
    info, action, finished = None, 0, False
    paused, running = False, True

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_n, pygame.K_r):
                    seed += event.key == pygame.K_n
                    observation = restart(seed)
                    info, finished, paused = None, False, False
                elif event.key == pygame.K_UP:
                    speed = min(4, speed * 2)
                elif event.key == pygame.K_DOWN:
                    speed = max(1, speed // 2)

        if info is None or not (paused or finished):

            start = pygame.time.get_ticks()
            action, info = planner.plan(observation)
            info["ms"] = pygame.time.get_ticks() - start

        # Once karar anindaki durum ve plan cizilir, sonra hareket edilir
        draw(screen, fonts, renderer, env.game, info, action,
             paused or finished)
        pygame.display.flip()

        if not (paused or finished):
            observation, _, terminated, truncated, _ = env.step(action)
            finished = terminated or truncated
            decisions += 1

        if args.max_decisions and decisions >= args.max_decisions:
            running = False

        clock.tick(15 * speed)

    if args.screenshot:
        pygame.image.save(screen, args.screenshot)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
