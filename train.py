
import argparse
import os
import time

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from environment import FruitEnv


PENALTIES = {
    "A": -10.0,
    "B": -20.0,
    "C": -50.0
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=["A", "B", "C"],
        default="B"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    penalty = PENALTIES[args.group]

    run_name = (
        f"DQN_{args.group}_"
        f"seed{args.seed}_{args.steps}"
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    env = FruitEnv(
        trash_penalty=penalty,
        max_seconds=300,
        frame_skip=4
    )

    env = Monitor(
        env,
        filename=f"results/{run_name}",
        info_keywords=(
            "score",
            "level",
            "survival_seconds",
            "fruits_caught",
            "trash_caught",
            "fruit_catch_rate",
            "trash_avoid_rate"
        )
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

    print("\nTraining started")
    print("Group:", args.group)
    print("Trash penalty:", penalty)
    print("Training steps:", args.steps)

    start_time = time.time()

    model.learn(
        total_timesteps=args.steps,
        log_interval=10
    )

    model.save(f"models/{run_name}")

    elapsed = time.time() - start_time

    print("\nTraining completed!")
    print("Training time:", round(elapsed, 2), "seconds")
    print("Model saved:", f"models/{run_name}.zip")

    env.close()


if __name__ == "__main__":
    main()
