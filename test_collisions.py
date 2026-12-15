
import math

from game import (
    FruitGame,
    RewardConfig,
    FallingObject,
    PLAYER_Y,
    FPS
)


def test_collision(group, lives, level, expected):

    game = FruitGame(
        RewardConfig(group=group)
    )

    game.reset(seed=42)

    game.lives = lives
    game.frame = (level - 1) * FPS * 15
    game.level = level

    game.objects.append(
        FallingObject(
            x=game.player_x,
            y=PLAYER_Y - 10,
            speed=5.0,
            kind="can",
            radius=10,
            is_trash=True
        )
    )

    reward = game.step(0)

    assert math.isclose(
        reward, expected, abs_tol=1e-6
    ), f"Expected {expected}, got {reward}"

    assert game.lives == lives - 1
    assert game.trash_caught == 1
    assert game.done == (lives == 1)

    print(
        f"Group {group} | "
        f"Level {level} | "
        f"Lives {lives} | "
        f"Reward {reward:.2f} | PASSED"
    )


fixed_penalties = {
    "A": -5.0,
    "B": -10.0,
    "C": -20.0,
    "D": -50.0
}

for group, penalty in fixed_penalties.items():

    for level in [1, 5, 10, 20]:

        for lives in [3, 2, 1]:

            expected = penalty

            if lives == 1:
                expected -= 30

            test_collision(
                group, lives, level, expected
            )


dynamic_penalties = {
    1: [-10, -20, -30],
    5: [-14, -28, -42],
    10: [-19, -38, -57],
    20: [-29, -58, -87]
}

for level, penalties in dynamic_penalties.items():

    for lives, penalty in zip([3, 2, 1], penalties):

        expected = penalty

        if lives == 1:
            expected -= 30

        test_collision(
            "E", lives, level, expected
        )


print("\nALL 60 COLLISION TESTS PASSED")
