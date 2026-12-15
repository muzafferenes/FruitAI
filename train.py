
import argparse
import os
import time
import json

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from environment import FruitEnv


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
        default=1000000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    run_name = f"DQN_{args.group}_seed{args.seed}_{args.steps}"

    model_dir = f"models/{run_name}"
    result_dir = f"results/{run_name}"

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    env = FruitEnv(
        group=args.group,
        max_seconds=300,
        frame_skip=4
    )

    env = Monitor(
        env,
        filename=f"{result_dir}/training",
        info_keywords=(
            "score",
            "level",
            "survival_seconds",
            "fruits_caught",
            "fruits_missed",
            "trash_caught",
            "trash_avoided",
            "fruit_catch_rate",
            "trash_avoid_rate"
        )
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=100000,
        save_path=model_dir,
        name_prefix="checkpoint"
    )

    model = DQN(
        policy="MlpPolicy",
        env=env,

        learning_rate=0.0003,
        buffer_size=100000,
        learning_starts=5000,
        batch_size=64,

        gamma=0.99,
        train_freq=4,
        gradient_steps=1,

        target_update_interval=1000,

        exploration_fraction=0.30,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,

        policy_kwargs={
            "net_arch": [128, 128]
        },

        seed=args.seed,
        device="cpu",
        verbose=1
    )

    print("\nTRAINING STARTED")
    print("Group:", args.group)
    print("Seed:", args.seed)
    print("Steps:", args.steps)

    start_time = time.time()

    model.learn(
        total_timesteps=args.steps,
        callback=checkpoint_callback,
        log_interval=10
    )

    model.save(f"{model_dir}/final_model")

    elapsed = time.time() - start_time

    summary = {
        "group": args.group,
        "seed": args.seed,
        "training_steps": model.num_timesteps,
        "training_seconds": elapsed,
        "training_minutes": elapsed / 60
    }

    with open(
        f"{result_dir}/summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTRAINING COMPLETED")
    print("Group:", args.group)
    print("Training time:", round(elapsed / 60, 2), "minutes")
    print("Model saved:", model_dir)

    env.close()


if __name__ == "__main__":
    main()
