"""AH-MPC canli gosterimi: secilen ufuk, risk, gerekce ve gecikme.

    python -m worldmodel.live_ahmpc --checkpoint .../best.pt

SPACE: duraklat | N: yeni oyun | R: bastan | UP/DOWN: hiz | ESC: cikis
Nesnelerin yanindaki sayi: temasin gerceklesebilecegi ilk karar adimi.
"""

import argparse
import json
from collections import deque

import pygame
import torch

from environment import FruitEnv
from game import WIDTH, HEIGHT
from scenarios import SCENARIOS

from worldmodel.adaptive_horizon import (
    AdaptivePlanner, BUDGET_MS, REASON_NAMES, make_config
)
from worldmodel.live_mpc import PANEL, draw, make_renderer
from worldmodel.planner import (
    LearnedPredictor, MPCConfig, RewardWeights, decode_observation
)
from worldmodel.run_ahmpc import SEED_STARTS, check_seeds

AH_PANEL = 340
HORIZON_COLORS = {
    4: (90, 200, 250), 6: (120, 230, 140), 8: (250, 200, 80),
    10: (245, 120, 90), 16: (200, 120, 240)
}
TERMS = [("R", (235, 90, 90)), ("K", (245, 160, 60)),
         ("L", (90, 150, 240)), ("S", (150, 160, 175))]


def wrap(text, width):

    lines, line = [], ""

    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()

    return lines + [line]


def draw_panel(screen, fonts, planner, info, history, latencies, budget):

    small, large = fonts
    left = WIDTH + PANEL
    pygame.draw.rect(screen, (24, 32, 50), (left, 0, AH_PANEL, HEIGHT))
    decision = info["ah"]
    horizon = decision.horizon

    def text(value, x, y, color=(235, 240, 250), font=small):
        screen.blit(font.render(value, True, color), (x, y))

    text("AH-MPC  adaptif ufuk", left + 12, 8, (150, 165, 190))
    text(f"H = {horizon}", left + 12, 26,
         HORIZON_COLORS.get(horizon, (255, 255, 255)), large)
    text(REASON_NAMES[decision.reason], left + 110, 34, (200, 210, 230))

    # J(h) bilesenleri
    horizons = list(decision.total)
    top = max(max(decision.total.values()), 1.0)
    base, height, bar_w = 215, 100, 46

    text("J(h) = R + K + L + S", left + 12, 70, (150, 165, 190))

    for i, h in enumerate(horizons):

        x = left + 20 + i * 76
        y = base

        for (name, color), part in zip(TERMS, (
            decision.risk, decision.complexity, decision.latency,
            decision.switch
        )):
            size = int(height * part[h] / top)
            y -= size
            pygame.draw.rect(screen, color, (x, y, bar_w, size))

        if h == horizon:
            pygame.draw.rect(
                screen, (255, 255, 255),
                (x - 2, y - 2, bar_w + 4, base - y + 4), 2
            )

        text(f"H{h}", x + 10, base + 4)
        text(f"{decision.total[h]:.1f}", x + 4, y - 16, (200, 210, 230))

    for j, (name, color) in enumerate(TERMS):
        pygame.draw.rect(screen, color, (left + 12 + j * 52, 248, 10, 10))
        text(name, left + 26 + j * 52, 245)

    # ufuk zaman cizgisi
    text("Secilen ufuk (son kararlar)", left + 12, 268, (150, 165, 190))
    strip = pygame.Rect(left + 12, 288, AH_PANEL - 24, 44)
    pygame.draw.rect(screen, (16, 22, 36), strip)

    for i, h in enumerate(history):
        bar = int(strip.height * h / 10)
        pygame.draw.line(
            screen, HORIZON_COLORS.get(h, (255, 255, 255)),
            (strip.left + i * 2, strip.bottom),
            (strip.left + i * 2, strip.bottom - bar), 2
        )

    # gecikme
    text("Karar gecikmesi (ms)  - - butce", left + 12, 340, (150, 165, 190))
    plot = pygame.Rect(left + 12, 360, AH_PANEL - 24, 60)
    pygame.draw.rect(screen, (16, 22, 36), plot)
    ceiling = max(budget * 1.4, max(latencies, default=0) * 1.1)
    line = plot.bottom - plot.height * budget / ceiling
    pygame.draw.line(screen, (235, 90, 90), (plot.left, line),
                     (plot.right, line), 1)

    points = [
        (plot.left + i * 2, plot.bottom - plot.height * v / ceiling)
        for i, v in enumerate(latencies)
    ]

    if len(points) > 1:
        pygame.draw.lines(screen, (120, 230, 140), False, points, 1)

    last = latencies[-1] if latencies else 0
    text(f"son {last:.0f} ms | tahmin H{horizon}: "
         f"{decision.predicted_ms[horizon]:.0f} ms | butce {budget:.0f}",
         left + 12, 424)

    # gerekce
    for i, line_text in enumerate(wrap(decision.explanation, 46)[:6]):
        text(line_text, left + 12, 448 + i * 16, (200, 210, 230))


def draw_labels(screen, fonts, items):

    small = fonts[0]

    for item in items:
        if item.y > HEIGHT - 5 or item.weight <= 0.5:
            continue
        color = (255, 120, 120) if item.kind == "trash" else (140, 240, 160)
        screen.blit(
            small.render(f"k{item.k}", True, color),
            (int(item.x) + 14, int(item.y) - 8)
        )


def main(argv=None):

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    p.add_argument("--seed", type=int, default=SEED_STARTS["tune"])
    p.add_argument("--ah-config")
    p.add_argument("--latency-mode", default="measured",
                   choices=["measured", "fixed"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-decisions", type=int, default=0)
    p.add_argument("--screenshot")
    args = p.parse_args(argv)

    check_seeds([args.seed])

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    overrides = {"latency_mode": args.latency_mode}

    if args.ah_config:
        with open(args.ah_config, encoding="utf-8") as file:
            overrides.update(json.load(file))

    planner = AdaptivePlanner(
        LearnedPredictor(args.checkpoint, torch.device(args.device)),
        make_config(overrides), MPCConfig(horizon=1), RewardWeights(),
        args.scenario
    )
    env = FruitEnv(scenario=args.scenario, max_seconds=300, frame_skip=4)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH + PANEL + AH_PANEL, HEIGHT))
    pygame.display.set_caption("FruitAI | AH-MPC")
    clock = pygame.time.Clock()
    fonts = (pygame.font.SysFont("arial", 14),
             pygame.font.SysFont("arial", 22, bold=True))
    renderer = make_renderer(screen)
    cpu = torch.device("cpu")

    def restart(seed):
        check_seeds([seed])
        planner.reset(seed)
        observation, _ = env.reset(seed=seed)
        return observation

    seed, speed, decisions = args.seed, 1, 0
    observation = restart(seed)
    planner.warmup(observation)
    planner.reset(seed)
    history, latencies = deque(maxlen=140), deque(maxlen=140)
    info, action, finished, paused, running = None, 0, False, False, True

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
                    history.clear()
                    latencies.clear()
                elif event.key == pygame.K_UP:
                    speed = min(4, speed * 2)
                elif event.key == pygame.K_DOWN:
                    speed = max(1, speed // 2)

        if info is None or not (paused or finished):
            start = pygame.time.get_ticks()
            action, info = planner.plan(observation)
            info["ms"] = pygame.time.get_ticks() - start
            history.append(info["horizon"])
            latencies.append(info["ms"])

        draw(screen, fonts, renderer, env.game, info, action,
             paused or finished)
        draw_labels(
            screen, fonts,
            planner.selector.features(decode_observation(observation, cpu))
        )
        draw_panel(screen, fonts, planner, info, history, latencies,
                   planner.config.budget_ms)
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
