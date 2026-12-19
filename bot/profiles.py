"""Player profiles: what a bot with a memory of its own remembers about one player, kept from one match to the next.

runs/profiles/<id>/profile.json      {"name", "created", "used"}
runs/profiles/<id>/memory-<bot>-<bot's character>-vs-<your character>.npz      the bot's memory at the end of the last round

Without a profile the bot starts every match with an empty memory, as in training. The habit notes of "Adapt to me" are separate
(runs/memory-*.json) and are kept either way.
"""
import json
import pathlib
import re
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILES = ROOT / "runs" / "profiles"


def default_name(now=None):
    return "Player " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))


def create(name=None, folder=None, now=None):
    """A new profile. Returns its id, made from the date and time, so it is new even when the name is not."""
    folder, now = folder or PROFILES, now or time.time()
    name = " ".join(str(name or "").split())[:60] or default_name(now)
    base = "p-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    ident, more = base, 1
    while (folder / ident).exists():
        more += 1
        ident = f"{base}-{more}"
    (folder / ident).mkdir(parents=True)
    write(folder / ident, {"name": name, "created": now, "used": None})
    return ident


def write(place, info):
    part = place / "profile.part"
    part.write_text(json.dumps(info), encoding="utf-8")
    part.replace(place / "profile.json")


def find(ident, folder=None):
    """The profile's folder. Only ids made by create() are accepted: nothing outside runs/profiles can be reached."""
    folder = folder or PROFILES
    if not re.fullmatch(r"p-\d{8}-\d{6}(-\d+)?", str(ident)) or not (folder / ident / "profile.json").exists():
        raise ValueError(f"there is no profile {ident}")
    return folder / ident


def info(ident, folder=None):
    return json.loads((find(ident, folder) / "profile.json").read_text(encoding="utf-8"))


def change(ident, folder=None, **values):
    place = find(ident, folder)
    write(place, {**info(ident, folder), **values})


def listed(folder=None):
    """[{id, name, created, used, memories}], the last used first."""
    folder = folder or PROFILES
    out = []
    for place in folder.glob("p-*/profile.json"):
        try:
            row = json.loads(place.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": place.parent.name, **row, "memories": len(list(place.parent.glob("memory-*.npz")))})
    return sorted(out, key=lambda row: -(row["used"] or row["created"]))


def clear(ident, folder=None):
    """Forget everything the bots remember about this player. The profile stays."""
    for file in find(ident, folder).glob("memory-*.npz"):
        file.unlink()


class Kept:
    """A bot's memory of one player, loaded at the start of a match and saved after every round."""

    def __init__(self, ident, folder=None):
        self.place, self.ident, self.folder = find(ident, folder), ident, folder

    def file(self, bot, matchup):
        return self.place / "memory-{}-{}-vs-{}.npz".format(re.sub(r"[^\w.-]", "_", bot), *matchup)

    def load(self, net, bot, matchup):
        """Gives the network what it remembered last time. True if there was something that fits."""
        net.forget()
        file = self.file(bot, matchup)
        if not net.remembers or not file.exists():
            return False
        with np.load(file) as saved:
            mind = {int(key[4:]): saved[key].astype(np.float32) for key in saved.files if key.startswith("side")}
        if any(value.shape != (net.remembers,) for value in mind.values()):
            return False                        # a network of another size: start empty
        net.mind.update(mind)
        return bool(mind)

    def save(self, net, bot, matchup):
        if not net.remembers or not net.mind:
            return False
        part = self.file(bot, matchup).with_suffix(".part.npz")
        np.savez(part, **{f"side{side}": np.asarray(value, np.float32) for side, value in net.mind.items()})
        part.replace(self.file(bot, matchup))
        change(self.ident, self.folder, used=time.time())
        return True
