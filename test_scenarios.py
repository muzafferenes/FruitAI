
from stable_baselines3.common.env_checker import check_env

from environment import FruitEnv
from scenarios import SCENARIOS


for name in SCENARIOS:

    print("\n" + "=" * 50)
    print("SCENARIO:", name)

    env = FruitEnv(
        group="E",
        scenario=name
    )

    check_env(env, warn=True)

    obs, info = env.reset(seed=42)

    env.action_space.seed(42)

    game = env.game

    print("Player width:", game.player_width)
    print("Player speed:", game.player_speed)
    print("Trash probability:", game.trash_probability)
    print("Spawn interval:", game.spawn_interval)
    print("Speed multiplier:", game.scenario.speed_multiplier)
    print("Chaos mode:", game.scenario.chaotic)

    for _ in range(2000):

        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert env.observation_space.contains(obs)

        if terminated or truncated:

            obs, info = env.reset()

    env.close()

    print("SCENARIO TEST: PASSED")


print("\nALL 6 SCENARIOS PASSED")
