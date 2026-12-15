
import subprocess
import sys
import argparse
import time
from pathlib import Path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=1000000
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 456]
    )

    args = parser.parse_args()

    groups = ["A", "B", "C", "D", "E"]
    seeds = args.seeds

    total_runs = len(groups) * len(seeds)
    current_run = 0

    start_time = time.time()

    for seed in seeds:

        for group in groups:

            current_run += 1

            run_name = (
                f"DQN_{group}_seed{seed}_{args.steps}"
            )

            final_model = Path(
                f"models/{run_name}/final_model.zip"
            )

            summary = Path(
                f"results/{run_name}/summary.json"
            )

            if final_model.exists() and summary.exists():

                print(f"Skipping completed run: {run_name}")
                continue

            print("\n" + "=" * 60)

            print(
                f"TRAINING {current_run}/{total_runs}"
            )

            print("Group:", group)
            print("Seed:", seed)

            print("=" * 60)

            subprocess.run(
                [
                    sys.executable,
                    "train.py",
                    "--group", group,
                    "--steps", str(args.steps),
                    "--seed", str(seed)
                ],
                check=True
            )

    elapsed = time.time() - start_time

    print("\nALL TRAININGS COMPLETED")
    print("Total hours:", round(elapsed / 3600, 2))


if __name__ == "__main__":
    main()
