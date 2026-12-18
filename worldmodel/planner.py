"""Ogrenilmis World Model uzerinde vektorlestirilmis CEM-MPC.

Planlayici yalnizca DQN'in gordugu 101 boyutlu gozlemi kullanir.
Bu modul elle yazilmis fizik referansini ICERI AKTARMAZ.

Puanlamadaki varsayim: farkli nesnelerin olaylari birbirinden bagimsizdir.
Bu varsayim altinda can, oyun sonu ve ceza beklentileri tam hesaplanir.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from game import WIDTH, HEIGHT, MAX_OBJECTS, MAX_LEVEL
from reward_system import get_trash_penalty

from worldmodel import PlannerConfig
from worldmodel.model import WorldModel

FRAME_STEP = 4 / 900  # bir karar adiminin seviye icindeki payi
ACTION_NAMES = ["BEKLE", "SOL", "SAG"]


@dataclass(frozen=True)
class MPCConfig(PlannerConfig):
    gamma: float = 0.97
    smoothing: float = 0.7
    probability_floor: float = 0.05
    primitives: bool = True     # sabit "git ve dur" dizilerini de dene
    move_cost: float = 0.01     # yalnizca esitlikte titremeyi onler
    spawns: bool = True         # False: yeni nesne orneklenmez

    def __post_init__(self):
        if min(self.horizon, self.candidates, self.cem_iterations,
               self.futures) < 1:
            raise ValueError("Planlayici parametreleri en az 1 olmali")


@dataclass(frozen=True)
class RewardWeights:
    fruit: float = 10.0
    missed_fruit: float = -2.0
    trash: float = -20.0
    game_over: float = -30.0
    group: str = None           # "A".."E": reward_system cezasi


@dataclass
class State:
    player_x: float
    lives: int
    level: int
    phase: float
    ratio: float
    x: torch.Tensor
    y: torch.Tensor
    speed: torch.Tensor
    radius: torch.Tensor
    trash: torch.Tensor


def decode_observation(observation, device):
    """FruitEnv._get_obs() ciktisini duruma cevirir."""

    obs = torch.as_tensor(observation, dtype=torch.float32)
    objects = obs[5:].reshape(MAX_OBJECTS, 6)
    objects = objects[objects[:, 0] > 0.5]
    player_x = float(obs[0]) * WIDTH

    return State(
        player_x=player_x,
        lives=int(round(float(obs[1]) * 3)),
        level=int(round(float(obs[2]) * MAX_LEVEL)),
        phase=float(obs[3]),
        ratio=float(obs[4]),
        x=(player_x + objects[:, 1] * WIDTH).to(device),
        y=(objects[:, 2] * HEIGHT).to(device),
        speed=(objects[:, 3] * 50).to(device),
        radius=(objects[:, 4] * 30).to(device),
        trash=(objects[:, 5] < 0).to(device)
    )


def level_schedule(state, horizon):
    """Ufuk boyunca seviye. Saat defter tutmadir, ogrenilmez."""

    levels, level, phase = [], state.level, state.phase

    for _ in range(horizon):
        levels.append(level)
        phase += FRAME_STEP
        if phase >= 1 - 1e-6:
            phase, level = max(0.0, phase - 1), min(MAX_LEVEL, level + 1)

    return levels


def hit_distribution(probability):
    """Bagimsiz Bernoulli toplami: P(0), P(1), P(2), P(>=3).

    probability (..., N). Ikili birlestirme ile vektorlestirilmistir.
    """

    size = 1
    while size < probability.shape[-1]:
        size *= 2

    p = F.pad(probability, (0, size - probability.shape[-1]))
    zero = torch.zeros_like(p)
    dist = torch.stack([1 - p, p, zero, zero], -1)

    while dist.shape[-2] > 1:
        a, b = dist[..., 0::2, :], dist[..., 1::2, :]
        c0 = a[..., 0] * b[..., 0]
        c1 = a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]
        c2 = (
            a[..., 0] * b[..., 2] + a[..., 1] * b[..., 1]
            + a[..., 2] * b[..., 0]
        )
        c3 = (1 - c0 - c1 - c2).clamp(min=0)
        dist = torch.stack([c0, c1, c2, c3], -1)

    return dist.squeeze(-2)


def score_events(catch, exited, trash, lives, levels, weights, gamma):
    """Aday dizilerin beklenen odulu.

    catch, exited: (C, F, H, N) her nesne icin BIRIKIMLI olasilik. Adim
    artislari kullanildigi icin bir nesne ikinci kez sayilmaz.
    trash: (F, N). Donus: puan, cop yeme riski, oyun sonu riski; hepsi (C,).
    """

    device = catch.device
    horizon = catch.shape[2]
    is_trash = trash[None, :, None, :].to(catch.dtype)

    dist = hit_distribution(catch * is_trash)          # (C, F, H, 4)
    tail = torch.stack([
        1 - dist[..., 0],
        1 - dist[..., 0] - dist[..., 1],
        dist[..., 3]
    ], -1).clamp(0, 1)[..., :lives]                    # P(isabet >= m)

    def increments(value, dim):
        first = torch.zeros_like(value.narrow(dim, 0, 1))
        return torch.diff(value, dim=dim, prepend=first).clamp(min=0)

    new_hits = increments(tail, 2)

    # Onceki adimin sonunda hayatta olma olasiligi
    alive = torch.ones_like(dist[..., 0])
    alive[..., 1:] = 1 - tail[..., :-1, lives - 1]

    fruit = 1 - is_trash
    caught_now = (increments(catch, 2) * fruit).sum(-1)
    missed_now = (increments(exited, 2) * fruit).sum(-1)

    penalty = torch.tensor([
        [
            get_trash_penalty(weights.group, lives - m, level)
            if weights.group else weights.trash
            for m in range(lives)
        ]
        for level in levels
    ], dtype=catch.dtype, device=device)

    reward = (
        alive * (
            weights.fruit * caught_now + weights.missed_fruit * missed_now
        )
        + (new_hits * penalty).sum(-1)
        + new_hits[..., lives - 1] * weights.game_over
    )

    discount = gamma ** torch.arange(horizon, device=device)

    return (
        (reward * discount).sum(-1).mean(-1),
        tail[:, :, -1, 0].mean(-1),
        tail[:, :, -1, lives - 1].mean(-1)
    )


class LearnedPredictor:
    """Gelecegi yalnizca egitilmis World Model ile tahmin eder."""

    def __init__(self, checkpoint_path, device):

        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        model = WorldModel(checkpoint["hidden"])
        model.load_state_dict(checkpoint["model"])
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        self.iteration = checkpoint["iteration"]
        self.scenario = checkpoint["config"].get("scenario", "normal")

    def prepare(self, state, config, generator):
        """Harekete bagli olmayan kisim: dogmalar ve nesne yorungeleri.

        Tum adaylar ayni 'futures' orneklerini paylasir.
        """

        model, device = self.model, self.device
        futures, horizon = config.futures, config.horizon
        present = len(state.x)
        samples = []

        if config.spawns:

            level = torch.full((futures,), state.level, device=device)
            phase = torch.full((futures,), state.phase, device=device)
            ratio = torch.full((futures,), state.ratio, device=device)

            for _ in range(horizon):
                spawn = model.sample_spawn(level, phase, ratio, generator)
                samples.append(spawn)
                ratio = spawn["next_ratio"].clamp(0, 1)
                phase = phase + FRAME_STEP
                wrapped = phase >= 1 - 1e-6
                phase = torch.where(wrapped, phase - 1, phase).clamp(min=0)
                level = (level + wrapped.long()).clamp(max=MAX_LEVEL)

            spawned = torch.stack([s["spawned"] for s in samples])  # (H, F)
            slot = present + spawned.long().cumsum(0) - 1
            extra = int(spawned.sum(0).max())

        else:
            extra = 0

        size = max(1, present + extra)

        def expand(value, fill=0.0):
            out = torch.full(
                (futures, size), fill, dtype=value.dtype, device=device
            )
            out[:, :present] = value
            return out

        x, y = expand(state.x), expand(state.y)
        speed, radius = expand(state.speed), expand(state.radius)
        trash = expand(state.trash, False)
        exists = torch.zeros(futures, size, dtype=torch.bool, device=device)
        exists[:, :present] = True

        keys = ["x", "y", "next_y", "speed", "radius", "exists"]
        track = {key: [] for key in keys}

        for k in range(horizon):

            next_x, next_y, next_speed = model.object_step(
                x, y, speed, radius, trash
            )

            for key, value in zip(
                keys, (x, y, next_y, speed, radius, exists)
            ):
                track[key].append(value)

            x, y, speed = next_x.clone(), next_y.clone(), next_speed.clone()

            if config.spawns:
                spawn = samples[k]
                rows = spawn["spawned"].nonzero().squeeze(-1)

                if len(rows):
                    column = slot[k, rows]
                    exists = exists.clone()
                    exists[rows, column] = True
                    trash = trash.clone()
                    trash[rows, column] = spawn["trash"][rows]
                    radius = radius.clone()
                    radius[rows, column] = spawn["radius"][rows]
                    x[rows, column] = spawn["x"][rows].clamp(0, WIDTH)
                    y[rows, column] = spawn["y"][rows]
                    speed[rows, column] = spawn["speed"][rows].clamp(min=1)

        prepared = {
            key: torch.stack(value, 1) for key, value in track.items()
        }                                                  # (F, H, N)
        prepared["trash"] = trash                          # (F, N)
        prepared["player_x0"] = state.player_x

        return prepared

    def events(self, prepared, actions):
        """actions (C, H) icin birikimli olaylar ve oyuncu rotasi."""

        model = self.model
        count, horizon = actions.shape
        player = torch.full(
            (count,), prepared["player_x0"], device=self.device
        )
        path = [player]

        for k in range(horizon):
            player = model.player_step(player, actions[:, k])
            path.append(player)

        path = torch.stack(path, 1)                        # (C, H+1)
        futures, _, size = prepared["x"].shape
        shape = (count, futures, horizon, size)

        def over_candidates(value):
            return value[None].expand(shape)

        logits = model.event_logits(
            path[:, None, :-1].expand(count, futures, horizon),
            path[:, None, 1:].expand(count, futures, horizon),
            actions[:, None, :].expand(count, futures, horizon),
            over_candidates(prepared["x"]),
            over_candidates(prepared["y"]),
            over_candidates(prepared["next_y"]),
            over_candidates(prepared["speed"]),
            over_candidates(prepared["radius"]),
            over_candidates(
                prepared["trash"][:, None, :].expand(futures, horizon, size)
            )
        )

        p = logits.softmax(-1)
        exists = prepared["exists"][None]
        stay = torch.where(exists, p[..., 0], 1.0)
        before = torch.ones_like(stay)
        before[:, :, 1:] = stay.cumprod(2)[:, :, :-1]
        catch = (before * p[..., 1] * exists).cumsum(2).clamp(max=1)
        exited = (before * p[..., 2] * exists).cumsum(2).clamp(max=1)

        return catch, exited, path[:, 1:]


class CEMPlanner:

    def __init__(self, predictor, config=None, weights=None):

        self.predictor = predictor
        self.config = config or MPCConfig()
        self.weights = weights or RewardWeights()
        self.device = predictor.device
        self.generator = torch.Generator(device=self.device)
        self.reset(0)

    def reset(self, seed):

        self.generator.manual_seed(int(seed))
        self.probability = None

    def primitive_sequences(self):
        """Ilk satirlar sabit BEKLE/SOL/SAG; sonra 'd adim git, dur'."""

        horizon = self.config.horizon
        rows = [torch.full((horizon,), a, dtype=torch.long) for a in range(3)]

        for duration in (2, 4, 8):
            if duration < horizon:
                for direction in (1, 2):
                    row = torch.zeros(horizon, dtype=torch.long)
                    row[:duration] = direction
                    rows.append(row)

        return torch.stack(rows).to(self.device)

    @torch.inference_mode()
    def plan(self, observation):

        config = self.config
        state = decode_observation(observation, self.device)
        prepared = self.predictor.prepare(state, config, self.generator)
        levels = level_schedule(state, config.horizon)
        uniform = torch.full((config.horizon, 3), 1 / 3, device=self.device)

        if self.probability is None:
            probability = uniform
        else:
            shifted = torch.cat([self.probability[1:], uniform[:1]])
            probability = 0.5 * shifted + 0.5 * uniform

        elites = max(1, round(config.candidates * config.elite_fraction))
        best = None
        seen = []

        for iteration in range(config.cem_iterations):

            actions = torch.multinomial(
                probability, config.candidates, replacement=True,
                generator=self.generator
            ).T.contiguous()

            if iteration == 0 and config.primitives:
                fixed = self.primitive_sequences()[:config.candidates]
                actions[:len(fixed)] = fixed
            elif best is not None:
                actions[0] = best["actions"]

            catch, exited, path = self.predictor.events(prepared, actions)
            score, risk, death = score_events(
                catch, exited, prepared["trash"], max(1, state.lives),
                levels, self.weights, config.gamma
            )
            score = score - config.move_cost * (actions != 0).float().mean(1)

            index = int(score.argmax())

            if best is None or float(score[index]) > best["score"]:
                best = {
                    "score": float(score[index]),
                    "actions": actions[index].clone(),
                    "path": path[index].clone(),
                    "risk": float(risk[index]),
                    "death": float(death[index])
                }

            seen.append((actions[:, 0], score, risk, path))

            chosen = actions[score.topk(elites).indices]
            frequency = F.one_hot(chosen, 3).float().mean(0)
            probability = (
                config.smoothing * frequency
                + (1 - config.smoothing) * probability
            )
            floor = config.probability_floor
            probability = probability * (1 - floor) + floor / 3

        self.probability = probability

        return int(best["actions"][0]), {
            "state": state,
            "best": best,
            "prepared": prepared,
            "evaluated": seen
        }

    def act(self, observation):
        return self.plan(observation)[0]


def first_action_summary(info):
    """Her ilk hareket icin bulunan en iyi dizinin puani ve cop riski."""

    first = torch.cat([item[0] for item in info["evaluated"]])
    score = torch.cat([item[1] for item in info["evaluated"]])
    risk = torch.cat([item[2] for item in info["evaluated"]])
    path = torch.cat([item[3] for item in info["evaluated"]])
    summary = []

    for action in range(3):
        rows = (first == action).nonzero().squeeze(-1)

        if len(rows) == 0:
            summary.append(None)
            continue

        row = rows[score[rows].argmax()]
        summary.append({
            "score": float(score[row]),
            "risk": float(risk[row]),
            "path": path[row].cpu().tolist()
        })

    return summary
