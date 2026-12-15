
from reward_system import get_trash_penalty
from stable_baselines3.common.env_checker import check_env
from environment import FruitEnv


for group in ["A", "B", "C", "D", "E"]:

    print(f"\nMODEL {group}")

    for level in [1, 5, 10, 20]:

        for lives in [3, 2, 1]:

            penalty = get_trash_penalty(
                group, lives, level
            )

            print(
                f"Level: {level:2} | "
                f"Lives: {lives} | "
                f"Penalty: {penalty:.2f}"
            )

    env = FruitEnv(group=group)

    check_env(env, warn=True)

    env.close()

    print("Environment test: PASSED")


print("\nALL TESTS PASSED")
