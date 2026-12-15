
from stable_baselines3.common.env_checker import check_env
from environment import FruitEnv

env = FruitEnv()

check_env(env, warn=True)

print("Gymnasium ortami basariyla dogrulandi!")

obs, info = env.reset(seed=42)

print("Observation shape:", obs.shape)
print("Action space:", env.action_space)

total_reward = 0

for i in range(1000):

    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

    if terminated or truncated:
        print("\nOyun bitti!")
        print("Toplam odul:", total_reward)
        print("Istatistikler:", info)
        break

env.close()
