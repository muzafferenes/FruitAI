import argparse
import random
import time
from pathlib import Path

import pandas as pd
import pygame

from environment import FruitEnv
from scenarios import SCENARIOS


OUTPUT = Path("results/human_benchmark")
RESULT_FILE = OUTPUT / "human_results.csv"

METRICS = [
    "score",
    "survival_seconds",
    "fruit_catch_rate",
    "trash_avoid_rate",
    "level",
    "completed"
]


def wait_for_start():

    print("Baslamak icin oyun ekraninda SPACE tusuna bas.")

    clock = pygame.time.Clock()

    while True:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    return False

                if event.key == pygame.K_SPACE:
                    return True

        clock.tick(30)


def play_episode(scenario, seed):

    env = FruitEnv(
        group="C",
        scenario=scenario,
        render_mode="human",
        max_seconds=300,
        frame_skip=4
    )

    try:

        obs, info = env.reset(seed=seed)

        pygame.display.set_caption(
            f"FruitAI Human Benchmark | {scenario} | Seed {seed}"
        )

        if not wait_for_start():
            return None

        clock = pygame.time.Clock()

        terminated = False
        truncated = False

        action_counts = [0, 0, 0]

        start = time.perf_counter()

        while not (terminated or truncated):

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    return None

                if event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:
                        return None

            keys = pygame.key.get_pressed()

            action = 0

            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                action = 1

            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                action = 2

            action_counts[action] += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            clock.tick(15)

        result = {
            **info,
            "agent": "Human",
            "participant": "P01",
            "scenario": scenario,
            "test_seed": seed,
            "completed": truncated,
            "terminated": terminated,
            "decisions": sum(action_counts),
            "stay_actions": action_counts[0],
            "left_actions": action_counts[1],
            "right_actions": action_counts[2],
            "wall_seconds": time.perf_counter() - start
        }

        return result

    finally:

        env.close()


def save_result(result):

    OUTPUT.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame([result])

    if RESULT_FILE.exists():

        old = pd.read_csv(RESULT_FILE)

        df = pd.concat(
            [old, new_row],
            ignore_index=True
        )

    else:

        df = new_row

    df.to_csv(RESULT_FILE, index=False)

    summary = df.groupby("scenario")[METRICS].mean()

    summary.to_csv(
        OUTPUT / "human_summary.csv"
    )

    return len(df)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--practice",
        action="store_true"
    )

    args = parser.parse_args()

    if args.practice:

        print("ALISTIRMA MODU - Sonuclar kaydedilmez.")

        result = play_episode(
            scenario="normal",
            seed=90000
        )

        if result is not None:
            print(result)

        return

    schedule = [
        (scenario, seed)
        for scenario in SCENARIOS
        for seed in range(20000, 20005)
    ]

    random.Random(2026).shuffle(schedule)

    completed = set()

    if RESULT_FILE.exists():

        df = pd.read_csv(RESULT_FILE)

        completed = set(
            zip(
                df["scenario"],
                df["test_seed"]
            )
        )

    total = len(schedule)

    for scenario, seed in schedule:

        if (scenario, seed) in completed:
            continue

        print("\n" + "=" * 50)
        print(f"OYUN: {len(completed) + 1}/{total}")
        print(f"SENARYO: {scenario}")
        print(f"SEED: {seed}")
        print("=" * 50)

        result = play_episode(scenario, seed)

        if result is None:

            print("Deney durduruldu.")
            print("Tamamlanan oyunlar korundu.")
            return

        count = save_result(result)

        completed.add((scenario, seed))

        print(f"Skor: {result['score']}")
        print(
            f"Hayatta kalma: "
            f"{result['survival_seconds']:.2f} sn"
        )
        print(
            f"Meyve yakalama: "
            f"%{result['fruit_catch_rate'] * 100:.2f}"
        )
        print(
            f"Copten kacinma: "
            f"%{result['trash_avoid_rate'] * 100:.2f}"
        )
        print(f"Kaydedilen oyun: {count}/{total}")

        if len(completed) < total:

            answer = input(
                "\nSonraki oyun: ENTER | Cikis: Q\n"
            )

            if answer.strip().lower() == "q":
                return

    print("\nHUMAN BENCHMARK COMPLETED")
    print(f"Toplam oyun: {len(completed)}")
    print(f"Sonuclar: {RESULT_FILE}")


if __name__ == "__main__":
    main()