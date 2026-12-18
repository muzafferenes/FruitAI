"""FruitEnv icin nesne kimligi takip eden kayit sarmalayicisi.

FruitEnv.step() yeniden yazilmaz. Yalnizca calisan oyun nesnesinin
(env.game) step metodu, orijinali cagirip once/sonra durumunu kaydeden bir
metotla ORNEK duzeyinde sarilir. game.py dosyasi ve FruitGame sinifi degismez.

Buradaki carpisma kosulu yalnizca ETIKETLEME (sinira yakinlik olcumu) icindir;
tahmin veya planlama icin kullanilmaz.
"""

import numpy as np

from game import (
    FRUIT_TYPES,
    TRASH_TYPES,
    HEIGHT,
    PLAYER_Y,
    MAX_LEVEL,
    MAX_OBJECTS,
    FPS
)


KINDS = list(FRUIT_TYPES) + list(TRASH_TYPES)
KIND_ID = {name: i for i, name in enumerate(KINDS)}

# game.py icinde sabit olarak yazili degerler (testlerle dogrulanir)
SPAWN_Y = 60
CATCH_DEPTH = 18
LEVEL_FRAMES = FPS * 15

ALIVE = 0
FRUIT_CAUGHT = 1
TRASH_CAUGHT = 2
FRUIT_MISSED = 3
TRASH_AVOIDED = 4

OUTCOME_NAMES = [
    "alive",
    "fruit_caught",
    "trash_caught",
    "fruit_missed",
    "trash_avoided"
]

COUNTER_NAMES = [
    "fruits_caught",
    "trash_caught",
    "fruits_missed",
    "trash_avoided"
]

GLOBAL_FIELDS = {
    "player_x": np.float32,
    "lives": np.int8,
    "level": np.int8,
    "frame": np.int32,
    "spawn_timer": np.int16,
    "spawn_interval": np.int16
}


def _globals(game):
    return {name: getattr(game, name) for name in GLOBAL_FIELDS}


class RecordingEnv:
    """reset()/step() imzasi FruitEnv ile aynidir.

    Her step() sonrasinda self.last_record bir karar adimini tutar.
    Nesne dizilerinde satirdaki j. slot, adimdan once ve sonra AYNI nesnedir
    (uid ile takip edilir; gozlemdeki varisa gore siralama kullanilmaz).
    """

    def __init__(self, env):

        game = env.game

        if "step" in game.__dict__:
            raise RuntimeError("Bu oyun nesnesi zaten sarilmis")

        self.env = env
        self._original_step = game.step
        game.step = self._recording_frame

        self.last_record = None
        self._reset_tracking()

    @property
    def game(self):
        return self.env.game

    def _reset_tracking(self):
        self._tracked = {}      # id(obj) -> (uid, obj)
        self._next_uid = 0
        self._step_objects = {}  # bu karar adimindaki uid -> bilgi
        self._spawns = []
        self._frame_offset = 0

    def reset(self, seed=None, options=None, start_level=1):
        """start_level > 1 ise oyun sayaci o seviyenin basina alinir."""

        if not 1 <= start_level <= MAX_LEVEL:
            raise ValueError("Gecersiz baslangic seviyesi")

        observation, info = self.env.reset(seed=seed, options=options)

        self._reset_tracking()
        self.last_record = None

        if start_level > 1:
            self.game.frame = (start_level - 1) * LEVEL_FRAMES
            self.game.level = start_level
            observation = self.env._get_obs()
            info = self.game.get_stats()

        return observation, info

    def _track(self, obj):
        uid = self._next_uid
        self._next_uid += 1
        self._tracked[id(obj)] = (uid, obj)
        return uid

    def _recording_frame(self, action):

        game = self.game

        if game.done:
            return self._original_step(action)

        before = [(obj, obj.y) for obj in game.objects]
        counters = [getattr(game, n) for n in COUNTER_NAMES]

        reward = self._original_step(action)

        new_objects = [
            obj for obj in game.objects
            if id(obj) not in self._tracked
        ]

        for obj in new_objects:
            uid = self._track(obj)
            self._spawns.append((uid, self._frame_offset, obj))
            self._step_objects[uid] = {
                "obj": obj,
                "outcome": ALIVE,
                "frames": 0,
                "margin": np.nan
            }
            before.append((obj, SPAWN_Y))

        remaining = {id(obj) for obj in game.objects}
        found = [0, 0, 0, 0]

        for obj, old_y in before:

            uid = self._tracked[id(obj)][0]
            entry = self._step_objects[uid]

            # Oyun bitince sonraki nesneler o karede hareket etmez
            if obj.y != old_y:

                entry["frames"] += 1

                if (
                    old_y - obj.radius <= PLAYER_Y + CATCH_DEPTH
                    and obj.y + obj.radius >= PLAYER_Y
                ):
                    margin = (
                        abs(obj.x - game.player_x)
                        - (game.player_width / 2 + obj.radius)
                    )
                    entry["margin"] = np.fmin(entry["margin"], margin)

            if id(obj) not in remaining:

                if obj.y - obj.radius > HEIGHT:
                    outcome = TRASH_AVOIDED if obj.is_trash else FRUIT_MISSED
                else:
                    outcome = TRASH_CAUGHT if obj.is_trash else FRUIT_CAUGHT

                entry["outcome"] = outcome
                found[outcome - 1] += 1
                del self._tracked[id(obj)]

        actual = [
            getattr(game, n) - old
            for n, old in zip(COUNTER_NAMES, counters)
        ]

        if actual != found:
            raise RuntimeError(
                f"Olay etiketleri oyun sayaclariyla uyusmuyor: "
                f"{found} != {actual}"
            )

        self._frame_offset += 1

        return reward

    def step(self, action):

        game = self.game

        if game.done:
            raise RuntimeError("Oyun bitti, once reset() cagirin")

        # Disaridan eklenmis, henuz takip edilmeyen nesneler
        for obj in game.objects:
            if id(obj) not in self._tracked:
                self._track(obj)

        current = sorted(
            (self._tracked[id(obj)] for obj in game.objects),
            key=lambda item: item[0]
        )

        start = _globals(game)
        frame_before = game.frame

        record = self._empty_objects()
        self._step_objects = {}
        self._spawns = []
        self._frame_offset = 0

        for i, (uid, obj) in enumerate(current):

            record["obj_uid"][i] = uid
            record["obj_x"][i] = obj.x
            record["obj_y"][i] = obj.y
            record["obj_speed"][i] = obj.speed
            record["obj_radius"][i] = obj.radius
            record["obj_kind"][i] = KIND_ID[obj.kind]

            self._step_objects[uid] = {
                "obj": obj,
                "outcome": ALIVE,
                "frames": 0,
                "margin": np.nan
            }

        result = self.env.step(action)

        _, reward, terminated, truncated, _ = result

        for i, (uid, _) in enumerate(current):

            entry = self._step_objects[uid]
            obj = entry["obj"]

            record["next_x"][i] = obj.x
            record["next_y"][i] = obj.y
            record["next_speed"][i] = obj.speed
            record["outcome"][i] = entry["outcome"]
            record["obj_frames"][i] = entry["frames"]
            record["contact_margin"][i] = entry["margin"]

        end = _globals(game)

        record.update(start)
        record.update({f"next_{k}": v for k, v in end.items()})
        record.update({
            "action": int(action),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "n_frames": game.frame - frame_before,
            "spawns": [
                self._spawn_row(uid, offset, obj)
                for uid, offset, obj in self._spawns
            ]
        })

        self.last_record = record

        return result

    def _spawn_row(self, uid, offset, obj):

        entry = self._step_objects[uid]

        return {
            "uid": uid,
            "frame_offset": offset,
            "kind": KIND_ID[obj.kind],
            "radius": obj.radius,
            "x": obj.x,
            "speed": obj.speed,
            "y_end": obj.y,
            "frames": entry["frames"]
        }

    @staticmethod
    def _empty_objects():

        def full(value, dtype):
            return np.full(MAX_OBJECTS, value, dtype=dtype)

        return {
            "obj_uid": full(-1, np.int32),
            "obj_x": full(0, np.float32),
            "obj_y": full(0, np.float32),
            "obj_speed": full(0, np.float32),
            "obj_radius": full(0, np.int8),
            "obj_kind": full(-1, np.int8),
            "next_x": full(0, np.float32),
            "next_y": full(0, np.float32),
            "next_speed": full(0, np.float32),
            "outcome": full(ALIVE, np.int8),
            "obj_frames": full(0, np.int8),
            "contact_margin": full(np.nan, np.float32)
        }

    def close(self):

        self.env.game.__dict__.pop("step", None)
        self.env.close()
