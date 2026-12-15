
import argparse
import time
from pathlib import Path

import pandas as pd

from stable_baselines3 import DQN
from environment import FruitEnv
from scenarios import SCENARIOS


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=["A", "B", "C", "D", "E"],
        required=True
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=2000000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()) + ["all"],
        default="all"
    )

    parser.add_argument(
        "--checkpoint",
        type=int,
        default=None
    )

    parser.add_argument(
        "--test-seed-start",
        type=int,
        default=20000
    )

    args = parser.parse_args()

    run_name = (
        f"DQN_{args.group}_"
        f"seed{args.seed}_{args.steps}"
    )

    model_dir = Path("models") / run_name

    if args.checkpoint is None:

        model_path = model_dir / "final_model.zip"

        evaluated_steps = args.steps

        model_label = "final"

    else:

        model_path = model_dir / (
            f"checkpoint_{args.checkpoint}_steps.zip"
        )

        evaluated_steps = args.checkpoint

        model_label = f"checkpoint_{args.checkpoint}"

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = DQN.load(
        str(model_path),
        device="cpu"
    )

    if args.scenario == "all":

        scenario_names = list(SCENARIOS.keys())

    else:

        scenario_names = [args.scenario]

    output_dir = (
        Path("results")
        / run_name
        / "evaluations"
        / model_label
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    start_time = time.time()

    for scenario in scenario_names:

        print("\n" + "=" * 60)

        print("MODEL:", run_name)
        print("CHECKPOINT:", evaluated_steps)
        print("SCENARIO:", scenario)

        print("=" * 60)

        env = FruitEnv(
            group=args.group,
            scenario=scenario,
            max_seconds=300,
            frame_skip=4
        )

        scenario_results = []

        for episode in range(args.episodes):

            test_seed = (
                args.test_seed_start + episode
            )

            obs, info = env.reset(
                seed=test_seed
            )

            terminated = False
            truncated = False

            while not (terminated or truncated):

                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                (
                    obs,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(int(action))

            result = {
                "group": args.group,
                "training_seed": args.seed,
                "training_steps": evaluated_steps,
                "scenario": scenario,
                "episode": episode + 1,
                "test_seed": test_seed,
                "completed": truncated,
                **info
            }

            scenario_results.append(result)

            all_results.append(result)

            if (
                (episode + 1) % 10 == 0
                or episode + 1 == args.episodes
            ):

                print(
                    f"Game {episode + 1}/{args.episodes} | "
                    f"Score: {info['score']} | "
                    f"Survival: "
                    f"{info['survival_seconds']:.1f}s"
                )

        env.close()

        df = pd.DataFrame(scenario_results)

        df.to_csv(
            output_dir / f"{scenario}.csv",
            index=False
        )

        print("\nSCENARIO RESULTS")

        print(
            f"Average score: "
            f"{df['score'].mean():.2f}"
        )

        print(
            f"Average survival: "
            f"{df['survival_seconds'].mean():.2f}s"
        )

        print(
            f"Fruit catch rate: "
            f"{df['fruit_catch_rate'].mean() * 100:.2f}%"
        )

        print(
            f"Trash avoidance: "
            f"{df['trash_avoid_rate'].mean() * 100:.2f}%"
        )

        print(
            f"Completion rate: "
            f"{df['completed'].mean() * 100:.2f}%"
        )

    all_df = pd.DataFrame(all_results)

    all_df.to_csv(
        output_dir / f"combined_{args.scenario}.csv",
        index=False
    )

    metrics = [
        "score",
        "level",
        "survival_seconds",
        "fruits_caught",
        "trash_caught",
        "fruit_catch_rate",
        "trash_avoid_rate",
        "completed"
    ]

    summary = all_df.groupby(
        "scenario"
    )[metrics].agg(
        ["mean", "std", "min", "max"]
    )

    summary.to_csv(
        output_dir / f"summary_{args.scenario}.csv"
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)

    print("ALL EVALUATIONS COMPLETED")

    print("Total games:", len(all_df))

    print(
        "Evaluation minutes:",
        round(elapsed / 60, 2)
    )

    print("Results saved:", output_dir)


if __name__ == "__main__":
    main()
