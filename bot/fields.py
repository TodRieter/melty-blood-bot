"""Choose which parts of a player's record the bot sees, from census recordings (tools/census.py).

    py -3.13 -m bot.fields <census folder>        writes bot/fields.json

Kept: every dword that changes in play, except running timers, pointers and text. Small numbers are read
as they are, floats as floats, and large packed fields byte by byte. Fields whose sign follows the side the
player is on (positions and speeds) are mirrored, so the bot sees the fight the same way from either side.
The result is fixed for a training run: a new list means new observations.
"""
import json
import pathlib
import sys

import numpy as np

WORDS = 0xC44 // 4
MATCHUPS = ("arcueid-aoko", "neco-arcueid", "aoko-neco", "aoko-aoko")
X = 0x64 // 4
SMALL = 1 << 21


def kind(values):
    """'int', 'float', 'bytes', or None to leave it out."""
    v = values.astype(np.int64)
    if np.abs(v).max() < SMALL:
        return "int"
    nonzero = np.ascontiguousarray(values[values != 0]).view(np.uint32)
    as_float = nonzero.view(np.float32)
    if np.isfinite(as_float).all() and ((np.abs(as_float) > 1e-3) & (np.abs(as_float) < 1e6)).mean() > 0.95:
        return "float"
    if (nonzero % 4 == 0).all() and (nonzero >= 1 << 24).all():
        return None                     # addresses
    raw = nonzero.view(np.uint8).reshape(-1, 4)
    if ((raw >= 0x20) & (raw < 0x7F)).all(1).mean() > 0.5:
        return None                     # text
    return "bytes"


def build(folder):
    mine, facing = [], []
    for matchup in MATCHUPS:
        players = np.load(folder / f"players-{matchup}.npy")
        for side in (0, 1):
            me = players[:, side * WORDS:(side + 1) * WORDS]
            you = players[:, (1 - side) * WORDS:(2 - side) * WORDS]
            mine.append(me)
            facing.append(np.where(you[:, X] >= me[:, X], 1, -1))
    rows, facing = np.concatenate(mine), np.concatenate(facing)
    fields = []
    for word in np.flatnonzero((rows != rows[0]).any(0)):
        values = np.ascontiguousarray(rows[:, word])
        if word != X and len(np.unique(values)) > 3000:
            continue                    # timers that only count up
        what = kind(values)
        if what is None:
            continue
        if what == "bytes":
            parts = values.view(np.uint8).reshape(-1, 4)
            for index in range(4):
                if len(np.unique(parts[:, index])) > 1:
                    fields.append({"at": int(word * 4 + index), "kind": "byte", "mirror": False})
            continue
        number = values.view(np.float32) if what == "float" else values
        right, left = number[facing > 0].mean(), number[facing < 0].mean()
        mirror = bool(word == X) or bool((number < 0).any() and right * left < 0 and min(abs(right), abs(left)) > 1)
        fields.append({"at": int(word * 4), "kind": what, "mirror": mirror})
    return fields


if __name__ == "__main__":
    fields = build(pathlib.Path(sys.argv[1]))
    out = pathlib.Path(__file__).with_name("fields.json")
    out.write_text(json.dumps(fields, indent=0))
    kinds = {k: sum(f["kind"] == k for f in fields) for k in ("int", "float", "byte")}
    print(len(fields), "fields", kinds, "mirrored", [hex(f["at"]) for f in fields if f["mirror"]])
