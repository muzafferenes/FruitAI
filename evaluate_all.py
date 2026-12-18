
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=2000000
    )

    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[42, 123, 456]
    )

    parser.add_argument(
        "--episodes", type=int, default=100
    )

    args = parser.parse_args()

    groups = ["A", "B", "C", "D", "E"]

    total_models = len(groups) * len(args.seeds)

    current_model = 0

    all_results = []

    start_time = time.time()

    # Check that all models are ready

    missing_models = []

    for seed in args.seeds:

        for group in groups:

            run_name = (
                f"DQN_{group}_seed{seed}_{args.steps}"
            )

            model_path = (
                Path("models")
                / run_name
                / "final_model.zip"
            )

            summary_path = (
                Path("results")
                / run_name
                / "summary.json"
            )

            if not model_path.exists() or not summary_path.exists():

                missing_models.append(run_name)

    if missing_models:

        print("TRAINING NOT COMPLETED")

        for name in missing_models:
            print("Missing:", name)

        return

    # Evaluate all trained models

    for seed in args.seeds:

        for group in groups:

            current_model += 1

            run_name = (
                f"DQN_{group}_seed{seed}_{args.steps}"
            )

            print("\n" + "=" * 60)

            print(
                f"MODEL {current_model}/{total_models}"
            )

            print("Evaluating:", run_name)

            print("=" * 60)

            subprocess.run(
                [
                    sys.executable,
                    "evaluate.py",
                    "--group", group,
                    "--steps", str(args.steps),
                    "--seed", str(seed),
                    "--episodes", str(args.episodes),
                    "--scenario", "all",
                    "--test-seed-start", "20000"
                ],
                check=True
            )

            result_path = (
                Path("results")
                / run_name
                / "evaluations"
                / "final"
                / "combined_all.csv"
            )

            df = pd.read_csv(result_path)

            all_results.append(df)

    # Combine all evaluation results

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    output_dir = (
        Path("results")
        / "final_experiment"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        output_dir / "all_results.csv",
        index=False
    )

    metrics = [
        "score",
        "level",
        "survival_seconds",
        "fruit_catch_rate",
        "trash_avoid_rate",
        "completed"
    ]

    # Independent training seed averages

    seed_summary = combined.groupby(
        ["group", "training_seed", "scenario"]
    )[metrics].mean().reset_index()

    seed_summary.to_csv(
        output_dir / "seed_summary.csv",
        index=False
    )

    # Compare reward groups across seeds

    group_summary = seed_summary.groupby(
        ["group", "scenario"]
    )[metrics].agg(
        ["mean", "std"]
    )

    group_summary.to_csv(
        output_dir / "group_summary.csv"
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)

    print("ALL MODEL EVALUATIONS COMPLETED")

    print("Total models:", total_models)

    print("Total games:", len(combined))

    print(
        "Evaluation minutes:",
        round(elapsed / 60, 2)
    )

    print("Results saved:", output_dir)


if __name__ == "__main__":
    main()
