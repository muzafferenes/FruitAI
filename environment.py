
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from game import (
    FruitGame,
    RewardConfig,
    GameRenderer,
    WIDTH,
    HEIGHT,
    PLAYER_Y,
    MAX_OBJECTS,
    MAX_LEVEL,
    FPS
)


class FruitEnv(gym.Env):

    metadata = {
        "render_modes": ["human"],
        "render_fps": 60
    }

    def __init__(
        self,
        trash_penalty=-20.0,
        render_mode=None,
        max_seconds=300,
        frame_skip=4
    ):
        super().__init__()

        self.render_mode = render_mode
        self.renderer = None
        self.frame_skip = frame_skip
        self.max_frames = max_seconds * FPS

        self.game = FruitGame(
            RewardConfig(
                fruit=10.0,
                missed_fruit=-2.0,
                trash=trash_penalty,
                game_over=-30.0
            )
        )

        # 0 = bekle, 1 = sol, 2 = sag
        self.action_space = spaces.Discrete(3)

        # 5 genel bilgi + her nesne icin 6 bilgi
        self.obs_size = 5 + MAX_OBJECTS * 6

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32
        )

    def _get_obs(self):

        game = self.game

        observation = np.zeros(
            self.obs_size,
            dtype=np.float32
        )

        # Genel oyun bilgileri
        observation[0] = game.player_x / WIDTH
        observation[1] = game.lives / 3
        observation[2] = game.level / MAX_LEVEL

        observation[3] = (
            game.frame % (FPS * 15)
        ) / (FPS * 15)

        observation[4] = (
            game.spawn_timer / game.spawn_interval
        )

        # Nesneleri sepete ulasma suresine gore sirala
        objects = sorted(
            game.objects,
            key=lambda obj: (
                PLAYER_Y - obj.y - obj.radius
            ) / obj.speed
        )

        for i, obj in enumerate(objects[:MAX_OBJECTS]):

            index = 5 + i * 6

            # Nesne mevcut mu?
            observation[index] = 1.0

            # Sepete gore yatay konum
            observation[index + 1] = (
                obj.x - game.player_x
            ) / WIDTH

            # Dikey konum
            observation[index + 2] = obj.y / HEIGHT

            # Dusme hizi
            observation[index + 3] = obj.speed / 40.0

            # Nesne boyutu
            observation[index + 4] = obj.radius / 30.0

            # Meyve = 1, cop = -1
            observation[index + 5] = (
                -1.0 if obj.is_trash else 1.0
            )

        return np.clip(
            observation, -1.0, 1.0
        ).astype(np.float32)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        game_seed = int(
            self.np_random.integers(0, 2**32 - 1)
        )

        self.game.reset(seed=game_seed)

        observation = self._get_obs()
        info = self.game.get_stats()

        if self.render_mode == "human":
            self.render()

        return observation, info

    def step(self, action):

        reward = 0.0

        for _ in range(self.frame_skip):

            reward += self.game.step(int(action))

            if self.game.done:
                break

            if self.game.frame >= self.max_frames:
                break

        terminated = self.game.done

        truncated = (
            self.game.frame >= self.max_frames
            and not terminated
        )

        observation = self._get_obs()
        info = self.game.get_stats()

        if self.render_mode == "human":
            self.render()

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )

    def render(self):

        if self.renderer is None:
            self.renderer = GameRenderer()

        self.renderer.pg.event.pump()
        self.renderer.draw(self.game)

    def close(self):

        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
