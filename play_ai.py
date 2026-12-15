
import pygame
from stable_baselines3 import DQN
from environment import FruitEnv


def main():

    env = FruitEnv(
        trash_penalty=-20.0,
        render_mode="human",
        max_seconds=300,
        frame_skip=4
    )

    model = DQN.load(
        "models/DQN_B_seed42_50000.zip",
        device="cpu"
    )

    obs, info = env.reset(seed=123)

    clock = pygame.time.Clock()
    running = True
    finished = False

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_r:
                    obs, info = env.reset()
                    finished = False

        if not running:
            break

        if not finished:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            if terminated or truncated:

                finished = True

                print("\nAI GAME FINISHED")

                for key, value in info.items():
                    print(f"{key}: {value}")

        clock.tick(15)

    env.close()


if __name__ == "__main__":
    main()
