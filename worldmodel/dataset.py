"""Toplayicinin NPZ + manifest.json ciktisini egitim tensorlerine cevirir.

Veri formati degistirilmez. Parcalar birlestirilir (oyunlar parca sinirini
asabilir), spawn_step parca ici oldugu icin kaydirilir ve nesneler uid ile
sonraki satira baglanir.
"""

import json
from pathlib import Path

import numpy as np
import torch

FRAMES = 4                 # bir karar adimi = 4 kare
TRASH_KIND_START = 4       # kinds: ilk 4 meyve, son 4 cop

ALIVE, CAUGHT, EXITED = 0, 1, 2
# outcome kodu (0..4) -> olay sinifi
EVENT_OF_OUTCOME = np.array([ALIVE, CAUGHT, CAUGHT, EXITED, EXITED], np.int64)


def load_manifest(run_dir):

    with open(Path(run_dir) / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)

    if not manifest.get("completed"):
        raise RuntimeError(f"Veri toplama tamamlanmamis: {run_dir}")

    return manifest


class Split:

    def __init__(self, run_dir, name):

        load_manifest(run_dir)
        paths = sorted((Path(run_dir) / name).glob("shard_*.npz"))

        if not paths:
            raise FileNotFoundError(f"{run_dir}/{name} altinda parca yok")

        parts, offset = {}, 0

        for path in paths:
            with np.load(path) as data:
                for key in data.files:
                    value = data[key]
                    if key == "spawn_step":
                        value = value.astype(np.int64) + offset
                    parts.setdefault(key, []).append(value)
                offset += len(data["action"])

        a = {key: np.concatenate(value) for key, value in parts.items()}
        n = offset
        self.n = n
        t = torch.from_numpy

        same = (
            (a["episode_id"][1:] == a["episode_id"][:-1])
            & (a["step_idx"][1:] == a["step_idx"][:-1] + 1)
        )

        # remaining[i]: i dahil, ayni oyunda ardisik kalan satir sayisi
        ends = np.flatnonzero(np.append(~same, True))
        rows = np.arange(n)
        remaining = ends[np.searchsorted(ends, rows)] - rows + 1
        self.remaining = t(remaining.astype(np.int64))

        # next_slot[i, j]: ayni uid'nin i+1 satirindaki slotu (yoksa -1)
        uid = a["obj_uid"]
        next_slot = np.full(uid.shape, -1, np.int8)

        for start in range(0, n - 1, 50_000):
            stop = min(start + 50_000, n - 1)
            match = (
                (uid[start:stop, :, None] == uid[start + 1:stop + 1, None, :])
                & (uid[start:stop, :, None] >= 0)
                & same[start:stop, None, None]
            )
            next_slot[start:stop] = np.where(
                match.any(2), match.argmax(2), -1
            )

        self.next_slot = t(next_slot)

        self.valid = t(uid >= 0)
        self.x = t(a["obj_x"])
        self.y = t(a["obj_y"])
        self.speed = t(a["obj_speed"])
        self.radius = t(a["obj_radius"].astype(np.float32))
        self.trash = t(a["obj_kind"] >= TRASH_KIND_START)
        self.next_x = t(a["next_x"])
        self.next_y = t(a["next_y"])
        self.next_speed = t(a["next_speed"])
        self.event = t(EVENT_OF_OUTCOME[a["outcome"]].astype(np.int8))
        self.obj_frames = t(a["obj_frames"])
        self.margin = t(np.nan_to_num(a["contact_margin"], nan=1e6))

        self.action = t(a["action"].astype(np.int64))
        self.n_frames = t(a["n_frames"])
        self.episode_id = t(a["episode_id"].astype(np.int64))
        self.player_x = t(a["player_x"])
        self.next_player_x = t(a["next_player_x"])
        self.level = t(a["level"].astype(np.int64))
        self.phase = t(((a["frame"] % 900) / 900).astype(np.float32))

        # DQN gozlemindeki obs[4] ile ayni bilgi: timer / interval
        self.ratio = t(
            (a["spawn_timer"] / a["spawn_interval"]).astype(np.float32)
        )
        self.next_ratio = t(
            (a["next_spawn_timer"] / a["next_spawn_interval"])
            .astype(np.float32)
        )

        # Bir karar adiminda en fazla bir dogma (normal senaryo)
        step = a["spawn_step"]

        if len(np.unique(step)) != len(step):
            raise RuntimeError(
                "Bir karar adiminda birden fazla dogma var; "
                "bu model bunu desteklemiyor."
            )

        def column(key, dtype):
            out = np.zeros(n, dtype)
            out[step] = a[f"spawn_{key}"]
            return t(out)

        spawn_class = np.zeros(n, np.int64)  # 0: yok, 1..4: kare + 1
        spawn_class[step] = a["spawn_frame_offset"].astype(np.int64) + 1
        self.spawn_class = t(spawn_class)
        self.spawn_kind = column("kind", np.int64)
        self.spawn_x = column("x", np.float32)
        self.spawn_speed = column("speed", np.float32)
        self.spawn_y = column("y_end", np.float32)

        radius = np.zeros(8, np.float32)
        radius[a["spawn_kind"]] = a["spawn_radius"]
        self.kind_radius = t(radius)

    def windows(self, starts, horizon):
        """starts satirlarindan baslayan, oyun sinirini asmayan diziler.

        Nesne tensorleri (B, H, 16): j. slot, baslangictaki j. nesnedir.
        """

        starts = starts.long()
        offsets = torch.arange(horizon)
        step_mask = offsets[None] < self.remaining[starts][:, None]
        rows = (starts[:, None] + offsets[None]).clamp(max=self.n - 1)

        slot = torch.arange(16).expand(len(starts), 16).clone()
        slot[~self.valid[starts]] = -1
        status = torch.zeros(len(starts), 16, dtype=torch.long)

        keys = [
            "present", "event", "full", "next_x", "next_y",
            "next_speed", "cum", "known", "margin"
        ]
        out = {key: [] for key in keys}

        for k in range(horizon):

            row = rows[:, k]
            inside = step_mask[:, k][:, None]
            present = (slot >= 0) & inside
            column = slot.clamp(min=0)

            def take(tensor):
                return tensor[row].gather(1, column)

            event = take(self.event).long() * present
            full = present & (take(self.obj_frames) == FRAMES)
            resolved_before = status != ALIVE
            status = torch.where(present, event, status)

            # Oyun ortada bittiyse hareket etmeyen nesnenin etiketi bilinmez
            known = inside & (
                resolved_before | (present & ((event != ALIVE) | full))
            )

            out["present"].append(present)
            out["event"].append(event)
            out["full"].append(full)
            out["next_x"].append(take(self.next_x))
            out["next_y"].append(take(self.next_y))
            out["next_speed"].append(take(self.next_speed))
            out["margin"].append(take(self.margin))
            out["cum"].append(status.clone())
            out["known"].append(known)

            following = take(self.next_slot).long()
            slot = torch.where(present & (event == ALIVE), following, -1)

        batch = {key: torch.stack(value, 1) for key, value in out.items()}

        batch.update({
            "step_mask": step_mask,
            "x0": self.x[starts],
            "y0": self.y[starts],
            "speed0": self.speed[starts],
            "radius0": self.radius[starts],
            "trash0": self.trash[starts],
            "valid0": self.valid[starts],
            "player_x0": self.player_x[starts],
            "action": self.action[rows],
            "next_player_x": self.next_player_x[rows],
            "player_full": step_mask & (self.n_frames[rows] == FRAMES)
        })

        return batch
