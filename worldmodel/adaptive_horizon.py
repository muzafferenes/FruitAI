"""Adaptive Horizon MPC (AH-MPC): karar basina tahmin ufku secimi.

Ufuk h, H = {4, 6, 8, 10} kumesinden su amac fonksiyonunu en azlayarak secilir:

    J(h) = R(h) + K(h) + L(h) + S(h)

  R(h)  tehdit riski      : ufkun disinda kalan, kacinilabilir cop riski (puan)
  K(h)  karar karmasikligi: ufkun disinda kalan meyve ve meyve-cop catismasi
  L(h)  gecikme bedeli    : tahmini hesaplama maliyeti ve butce asimi
  S(h)  gecis bedeli      : onceki ufka gore degisim (histerezis)

Secim YALNIZCA mevcut gozleme (101 boyutlu DQN gozlemi) ve gecmiste olculen
karar surelerine dayanir; gelecek bilgisi kullanilmaz. Planlama icin mevcut
CEMPlanner yeniden kullanilir (her ufuk icin bir ornek, ayni World Model).
Matematiksel ayrinti: AHMPC_ALGORITHM.md
"""

import math
import time
from dataclasses import dataclass, asdict, replace

import numpy as np
import torch

from game import PLAYER_Y, WIDTH
from reward_system import get_trash_penalty
from scenarios import get_scenario

from worldmodel.data_wrapper import CATCH_DEPTH
from worldmodel.dataset import FRAMES
from worldmodel.planner import (
    CEMPlanner, MPCConfig, RewardWeights, decode_observation
)

CPU = torch.device("cpu")
BUDGET_MS = 4 * 1000 / 60  # 66.67 ms

NO_GAIN, RISK, COMPLEXITY, LATENCY_BOUND, HOLD, CONTROL, FIXED = range(7)
REASON_NAMES = [
    "NO_GAIN", "RISK", "COMPLEXITY", "LATENCY_BOUND", "HOLD",
    "CONTROL", "FIXED"
]
SELECTORS = ("ahmpc", "random", "nearest")
MIN_GAIN = 0.05  # gerekce etiketleri icin en kucuk anlamli deger (puan)


@dataclass(frozen=True)
class AHConfig:
    horizons: tuple = (4, 6, 8, 10)
    selector: str = "ahmpc"
    budget_ms: float = BUDGET_MS

    # tehdit / karmasiklik modeli
    margin: float = 10.0            # cop icin guvenli yanal bosluk (px)
    softness: float = 8.0           # yapilabilirlik sigmoidinin olcegi (px)
    latent_weight: float = 0.3      # hareket gerektirmeyen nesnenin agirligi
    fruit_baseline: float = 1.0     # catismasiz meyvenin agirligi (catisma bunu artirir)
    conflict_window: float = 12.0   # catisma icin varis farki (kare)
    lead_steps: float = 3.0         # manevradan once gereken guvenlik payi (adim)
    urgency_scale: float = 0.5      # aciliyet sigmoidinin olcegi (adim)
    life_exponent: float = 1.0      # can kitligi carpani (3 / can) ** us

    # amac fonksiyonu agirliklari (ablasyon: 0 yapilir)
    risk_weight: float = 1.0
    complexity_weight: float = 1.0
    latency_weight: float = 6.0     # puan / butce birimi
    latency_barrier: float = 400.0  # butce payi asimi icin
    headroom: float = 0.8           # butcenin bu kesrinden sonra ceza
    quantile_z: float = 1.64        # ~p95 icin
    switch_cost: float = 0.3        # ufuk dizini basina puan
    down_patience: int = 2          # ufuk dusurmek icin ardisik karar

    # gecikme modeli: L(h) = a + b h, cevrimici ridge-RLS
    latency_mode: str = "measured"  # "measured" | "fixed" (deterministik)
    prior_intercept_ms: float = 8.0
    prior_slope_ms: float = 4.0
    forgetting: float = 0.98
    ridge: float = 5.0
    init_std_ms: float = 6.0

    def __post_init__(self):
        if self.selector not in SELECTORS:
            raise ValueError(f"selector {SELECTORS} olmali")
        if self.latency_mode not in ("measured", "fixed"):
            raise ValueError("latency_mode: measured | fixed")
        if list(self.horizons) != sorted(set(self.horizons)):
            raise ValueError("horizons artan ve tekil olmali")
        if min(self.horizons) < 1:
            raise ValueError("ufuk >= 1 olmali")


ABLATIONS = {
    "ahmpc": {},
    "ahmpc_norisk": {"risk_weight": 0.0},
    "ahmpc_nocomplexity": {"complexity_weight": 0.0},
    "ahmpc_nolatency": {
        "latency_weight": 0.0, "latency_barrier": 0.0,
        "latency_mode": "fixed"
    },
    "ahmpc_nohysteresis": {"switch_cost": 0.0, "down_patience": 0},
    "ctrl_random": {"selector": "random"},
    "ctrl_nearest": {"selector": "nearest"}
}


def make_config(overrides=None, base=None):
    """AHConfig; tuple alanlari JSON'dan liste gelirse duzeltilir."""

    values = dict(overrides or {})

    if "horizons" in values:
        values["horizons"] = tuple(values["horizons"])

    return replace(base or AHConfig(), **values)


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))


@dataclass
class ObjectFeature:
    kind: str          # "trash" | "fruit"
    k: int             # temasin gerceklesebilecegi ilk karar adimi (0 tabanli)
    arrival: float     # temas suresi (kare)
    gap: float         # gereken yanal hareket (px); inf = kacinilamaz
    capacity: float    # temasa kadar oyuncunun yanal kapasitesi (px)
    kappa: float       # yapilabilirlik
    psi: float         # hareket gerekliligi (1 ya da latent_weight)
    lead: float        # manevra suresi mu (adim)
    urgency: float     # u: manevra simdi baslamali mi
    phi: float         # meyve-cop catisma orani
    stake: float       # puan cinsinden deger
    weight: float      # karar agirligi
    x: float = 0.0     # konum (gosterim icin)
    y: float = 0.0


class LatencyModel:
    """L(h) ~ a + b h; unutmali ridge en kucuk kareler, onsel a0, b0'a cekili.

    Olcumler 3 x butce ile kirpilir (ilk CUDA cagrilari gibi aykiri degerler).
    Tahmin: ortalama ve ortalama + z * sigma (yaklasik p95).
    """

    def __init__(self, config):

        self.config = config
        self.prior = np.array(
            [config.prior_intercept_ms, config.prior_slope_ms], float
        )
        self.reset()

    def reset(self):
        self.S = np.zeros((2, 2))
        self.r = np.zeros(2)
        self.variance = self.config.init_std_ms ** 2
        self.count = 0

    @property
    def theta(self):

        lam = self.config.ridge
        return np.linalg.solve(
            self.S + lam * np.eye(2), self.r + lam * self.prior
        )

    def predict(self, horizon):

        mean = max(1.0, float(self.theta @ [1.0, horizon]))
        sigma = math.sqrt(self.variance)

        return mean, mean + self.config.quantile_z * sigma

    def update(self, horizon, milliseconds):

        if self.config.latency_mode == "fixed":
            return

        value = min(milliseconds, 3 * self.config.budget_ms)
        features = np.array([1.0, horizon])
        error = value - float(self.theta @ features)
        rho = self.config.forgetting
        self.variance = rho * self.variance + (1 - rho) * error ** 2
        self.S = rho * self.S + np.outer(features, features)
        self.r = rho * self.r + features * value
        self.count += 1


@dataclass
class Decision:
    horizon: int
    raw_horizon: int
    reason: int
    risk: dict
    complexity: dict
    latency: dict
    switch: dict
    total: dict
    predicted_ms: dict
    n_trash_in_range: int
    n_objects: int
    top_object: dict
    explanation: str

    def as_dict(self):

        data = asdict(self)
        data["reason_name"] = REASON_NAMES[self.reason]

        return data


class HorizonSelector:

    def __init__(self, config=None, weights=None, scenario="normal"):

        self.config = config or AHConfig()
        self.weights = weights or RewardWeights()
        scenario = get_scenario(scenario)
        self.half = scenario.player_width / 2
        self.speed = scenario.player_speed
        self.rng = np.random.default_rng(0)
        self.latency = LatencyModel(self.config)
        self.reset(0)

    def reset(self, seed, keep_latency=True):

        self.previous = None
        self.down_count = 0
        self.rng = np.random.default_rng(int(seed) + 31)

        if not keep_latency:
            self.latency.reset()

    # ---- ozellikler ----

    def trash_stake(self, lives, level):
        """Bir cop isabetinin puan cinsinden bedeli (can kitligiyle)."""

        weights, config = self.weights, self.config

        penalty = (
            get_trash_penalty(weights.group, lives, level)
            if weights.group else weights.trash
        )
        scarcity = (3.0 / lives) ** config.life_exponent
        over = abs(weights.game_over) if lives == 1 else 0.0

        return abs(penalty) * scarcity + over

    def avoid_distance(self, player_x, x, radius):
        """Copun yanal tehlike bolgesinden cikmak icin gereken yol (px)."""

        clear = self.half + radius + self.config.margin

        if abs(x - player_x) >= clear:
            return 0.0

        best = math.inf
        left, right = x - clear, x + clear

        if left >= self.half:
            best = min(best, player_x - left)
        if right <= WIDTH - self.half:
            best = min(best, right - player_x)

        return best

    def features(self, state):

        config = self.config
        lives = max(1, state.lives)
        player_x = state.player_x
        fruit_value = self.weights.fruit - self.weights.missed_fruit
        trash_stake = self.trash_stake(lives, state.level)
        items, shadows, catches = [], [], []

        for x, y, speed, radius, is_trash in zip(
            state.x.tolist(), state.y.tolist(), state.speed.tolist(),
            state.radius.tolist(), state.trash.tolist()
        ):

            if y - radius > PLAYER_Y + CATCH_DEPTH:
                continue  # sepeti gecti

            speed = max(speed, 1e-6)
            arrival = max(0.0, PLAYER_Y - y - radius) / speed
            frames = max(1, math.ceil(arrival))
            k = (frames - 1) // FRAMES
            capacity = self.speed * frames

            if is_trash:
                gap = self.avoid_distance(player_x, x, radius)
                stake = trash_stake
            else:
                gap = max(0.0, abs(x - player_x) - (self.half + radius))
                stake = fruit_value

            kappa = 0.0 if math.isinf(gap) else sigmoid(
                (capacity - gap) / config.softness
            )
            psi = 1.0 if gap > 0 else config.latent_weight
            lead = 0.0 if gap <= 0 else (
                math.inf if math.isinf(gap) else gap / (FRAMES * self.speed)
            )
            urgency = sigmoid(
                (lead + config.lead_steps - arrival / FRAMES)
                / config.urgency_scale
            ) if not math.isinf(lead) else 0.0
            item = ObjectFeature(
                "trash" if is_trash else "fruit", k, arrival, gap, capacity,
                kappa, psi, lead, urgency, 0.0, stake, 0.0
            )
            item.x, item.y = x, y
            items.append(item)

            if is_trash:
                clear = self.half + radius + config.margin
                shadows.append((arrival, x - clear, x + clear))
            else:
                catches.append((item, max(self.half, x - self.half - radius),
                                min(WIDTH - self.half, x + self.half + radius)))

        for item, low, high in catches:
            item.phi = conflict_fraction(
                item.arrival, low, high, shadows, config.conflict_window
            )

        for item in items:
            base = item.stake * item.kappa * item.psi * item.urgency

            if item.kind == "trash":
                item.weight = base
            else:
                item.weight = base * (config.fruit_baseline + item.phi)

        return items

    # ---- secim ----

    def terms(self, items):
        """R(h), K(h), L(h), tahmini sureler."""

        config = self.config
        horizons, top = config.horizons, max(config.horizons)
        visible = [i for i in items if i.k <= top - 1]
        risk, complexity, latency, predicted = {}, {}, {}, {}
        budget = config.budget_ms

        for h in horizons:

            risk[h] = config.risk_weight * sum(
                i.weight for i in visible if i.kind == "trash" and i.k > h - 1
            )
            complexity[h] = config.complexity_weight * sum(
                i.weight for i in visible if i.kind == "fruit" and i.k > h - 1
            )
            mean, upper = self.latency.predict(h)
            predicted[h] = mean
            excess = max(0.0, upper - config.headroom * budget) / budget
            latency[h] = (
                config.latency_weight * mean / budget
                + config.latency_barrier * excess ** 2
            )

        return risk, complexity, latency, predicted, visible

    def select(self, state):

        config = self.config
        horizons = list(config.horizons)
        items = self.features(state)
        risk, complexity, latency, predicted, visible = self.terms(items)

        index = {h: i for i, h in enumerate(horizons)}
        switch = {
            h: 0.0 if self.previous is None else config.switch_cost
            * abs(index[h] - index[self.previous])
            for h in horizons
        }
        total = {
            h: risk[h] + complexity[h] + latency[h] + switch[h]
            for h in horizons
        }

        if config.selector == "random":
            raw = int(self.rng.choice(horizons))
            reason = CONTROL
        elif config.selector == "nearest":
            raw, reason = self.nearest(items, horizons), CONTROL
        else:
            raw = min(horizons, key=lambda h: (total[h], h))
            reason = None

        chosen, held = raw, False

        if config.selector == "ahmpc" and self.previous is not None:
            if raw > self.previous:
                self.down_count = 0
            elif raw < self.previous:
                self.down_count += 1
                if self.down_count < config.down_patience:
                    chosen, held = self.previous, True
                else:
                    self.down_count = 0
            else:
                self.down_count = 0

        if reason is None:

            lowest = horizons[0]
            # Gecikme ve gecis bedeli olmadan en iyi ufuk (en kucuk esit)
            # 0,05 puandan kucuk farklar gerekce icin anlamsiz sayilir
            best = min(risk[h] + complexity[h] for h in horizons)
            free = min(h for h in horizons
                       if risk[h] + complexity[h] <= best + MIN_GAIN)
            gain = (
                risk[lowest] + complexity[lowest]
                - risk[chosen] - complexity[chosen]
            )

            if held:
                reason = HOLD
            elif chosen > lowest and gain <= MIN_GAIN:
                reason = HOLD          # gorulecek deger yok: gecis ataleti
            elif chosen < free:
                reason = LATENCY_BOUND
            elif chosen > lowest:
                gain_r = risk[lowest] - risk[chosen]
                gain_k = complexity[lowest] - complexity[chosen]
                reason = RISK if gain_r >= gain_k else COMPLEXITY
            else:
                reason = NO_GAIN

        self.previous = chosen
        trash_in_range = [i for i in visible if i.kind == "trash"]
        top_item = max(visible, key=lambda i: i.weight, default=None)

        decision = Decision(
            horizon=chosen, raw_horizon=raw, reason=reason, risk=risk,
            complexity=complexity, latency=latency, switch=switch,
            total=total, predicted_ms=predicted,
            n_trash_in_range=len(trash_in_range), n_objects=len(items),
            top_object=None if top_item is None else {
                "kind": top_item.kind, "k": top_item.k,
                "lead_steps": top_item.lead, "urgency": top_item.urgency,
                "weight": top_item.weight, "gap_px": (
                    None if math.isinf(top_item.gap) else top_item.gap
                ), "phi": top_item.phi
            },
            explanation=""
        )
        decision.explanation = self.explain(decision)

        return decision

    def nearest(self, items, horizons):
        """Basit esik kontrolu: en yakin copun varisini kapsayan en kucuk ufuk."""

        arrivals = [i.k for i in items if i.kind == "trash"]

        if not arrivals or min(arrivals) > max(horizons) - 2:
            return horizons[0]

        need = min(arrivals) + 2

        return next((h for h in horizons if h >= need), horizons[-1])

    def explain(self, decision):

        h = decision.horizon
        low = self.config.horizons[0]
        top = decision.top_object
        parts = [
            f"H={h} [{REASON_NAMES[decision.reason]}]",
            f"R={decision.risk[h]:.1f} K={decision.complexity[h]:.1f} "
            f"L={decision.latency[h]:.1f} S={decision.switch[h]:.1f}"
        ]

        if h > low:
            gain = (
                decision.risk[low] + decision.complexity[low]
                - decision.risk[h] - decision.complexity[h]
            )
            cost = decision.latency[h] - decision.latency[low]
            parts.append(
                f"H={low}'a gore gorulen deger {gain:.1f} puan, "
                f"gecikme bedeli {cost:.1f}"
            )

        if top:
            parts.append(
                f"en agir nesne: {top['kind']} (temas adimi {top['k']}, "
                f"agirlik {top['weight']:.1f})"
            )

        if decision.reason == HOLD:
            parts.append(f"ham secim H={decision.raw_horizon} bekletildi")

        return "; ".join(parts)


def conflict_fraction(arrival, low, high, shadows, window):
    """Meyvenin yakalama araliginin, ayni anda gelen coplerin gölgesinde kalan orani."""

    length = high - low

    if length <= 1e-9:
        return 0.0

    pieces = sorted(
        (max(low, a), min(high, b))
        for t, a, b in shadows
        if abs(t - arrival) <= window and min(high, b) > max(low, a)
    )
    covered, end = 0.0, -math.inf

    for a, b in pieces:
        a = max(a, end)
        if b > a:
            covered += b - a
            end = b

    return min(1.0, covered / length)


class AdaptivePlanner:
    """Her ufuk icin bir CEMPlanner; secilen ufukla planlar.

    Planlayicilar ayni LearnedPredictor'i paylasir (ayni agirliklar).
    Ufuk degisince CEM sicak baslangic dagilimi kirpilir/uzatilir.
    """

    def __init__(self, predictor, config=None, mpc=None, weights=None,
                 scenario="normal", clock=time.perf_counter):

        self.config = config or AHConfig()
        self.mpc = mpc or MPCConfig()
        self.weights = weights or RewardWeights()
        self.predictor = predictor
        self.device = predictor.device
        self.clock = clock
        self.selector = HorizonSelector(self.config, self.weights, scenario)
        self.planners = {
            h: CEMPlanner(predictor, replace(self.mpc, horizon=h),
                          self.weights)
            for h in self.config.horizons
        }
        self.current = None
        self.last = None

    def reset(self, seed, keep_latency=True):

        for planner in self.planners.values():
            planner.reset(seed)

        self.selector.reset(seed, keep_latency)
        self.current = None

    def warmup(self, observation):
        """Tum ufuklari bir kez calistirir (CUDA isinmasi); olcume girmez."""

        for planner in self.planners.values():
            planner.plan(observation)

    def transfer(self, old, new):

        source, target = self.planners[old], self.planners[new]

        if source.probability is None:
            target.probability = None
            return

        probability = source.probability
        rows = target.config.horizon

        if rows <= len(probability):
            target.probability = probability[:rows].clone()
        else:
            pad = torch.full(
                (rows - len(probability), 3), 1 / 3, device=probability.device
            )
            target.probability = torch.cat([probability, pad])

    def plan(self, observation):

        state = decode_observation(observation, CPU)
        decision = self.selector.select(state)
        horizon = decision.horizon

        if self.current is not None and self.current != horizon:
            self.transfer(self.current, horizon)

        self.current = horizon
        start = self.clock()
        action, info = self.planners[horizon].plan(observation)
        elapsed = 1000 * (self.clock() - start)
        self.selector.latency.update(horizon, elapsed)

        info["ah"] = decision
        info["horizon"] = horizon
        info["plan_ms"] = elapsed
        info["lives"] = state.lives
        info["level"] = state.level
        self.last = info

        return action, info

    def act(self, observation):
        return self.plan(observation)[0]
