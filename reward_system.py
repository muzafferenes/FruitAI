
PENALTIES = {
    "A": -5.0,
    "B": -10.0,
    "C": -20.0,
    "D": -50.0
}


def get_trash_penalty(group, lives, level):

    if group == "E":

        base_penalty = 10.0

        life_factor = 4 - lives

        level_factor = 1 + (level - 1) * 0.10

        penalty = (
            base_penalty
            * life_factor
            * level_factor
        )

        return -penalty

    if group in PENALTIES:
        return PENALTIES[group]

    raise ValueError(f"Invalid group: {group}")
