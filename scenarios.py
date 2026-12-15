from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "normal"
    speed_multiplier: float = 1.0
    initial_trash_probability: float = 0.45
    player_width: int = 60
    player_speed: float = 6.0
    spawn_multiplier: float = 1.0
    chaotic: bool = False


SCENARIOS = {
    "normal": ScenarioConfig(),

    "high_speed": ScenarioConfig(
        name="high_speed",
        speed_multiplier=1.5
    ),

    "trash_rain": ScenarioConfig(
        name="trash_rain",
        initial_trash_probability=0.75
    ),

    "narrow_basket": ScenarioConfig(
        name="narrow_basket",
        player_width=40
    ),

    "slow_player": ScenarioConfig(
        name="slow_player",
        player_speed=4.0
    ),

    "chaos": ScenarioConfig(
        name="chaos",
        chaotic=True
    )
}


def get_scenario(name="normal"):
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {name}")

    return SCENARIOS[name]