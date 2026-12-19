"""Does a network read the habits? The odds of the tested replies (runs/habit-moments.npz) with and without the habit shown. Uses no game.

    py -3.13 tools/habit_probe.py NETWORK.pt ...
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import teach_habits
from bot import fight, habits
from bot.measure import load
from bot.model import Fast

rows = np.load("runs/habit-moments.npz")
at, every = slice(fight.OBS, fight.OBS + habits.HABITS), np.arange(len(rows["obs"]))
for path in sys.argv[1:]:
    net, out = Fast(load(pathlib.Path(path))), []
    for where in (rows["place"], []):
        x = rows["obs"].copy()
        x[:, at] = teach_habits.book(np.random.default_rng(0), where, len(x))
        z = net(x, rows["frames"])[1].astype(np.float64)
        p = np.exp(z - z.max(1, keepdims=True))
        out.append((p / p.sum(1, keepdims=True))[every, rows["action"][:, 1]].mean())
    print(f"{path}: habit shown {out[0]:.3f}, not shown {out[1]:.3f}", flush=True)
