"""What the Aoko bot presses: how often each choice, and how often a special is followed by holding its button (a held special)."""
import pathlib, sys, collections
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight
from bot.measure import load
from bot.model import Fast
game = fight.Fight(int(sys.argv[1]), seed=7, notes=True, listed=False); game.open()
nets = [Fast(load(pathlib.Path(sys.argv[2]))), Fast(load(pathlib.Path(sys.argv[3])))]
rng = np.random.default_rng(7)
me = 0 if "aoko" in game.names[0].lower() else 1
chosen, runs, moves = collections.Counter(), collections.Counter(), collections.Counter()
try:
    for m in range(int(sys.argv[4])):
        same = False
        for n in nets: n.forget()
        while True:
            obs, frames = game.reset(middle=False, same=same); done = False; held, last_special = 0, None
            while not done:
                acts = [tuple(int(x[0]) for x in nets[s].act(obs[s:s+1], frames[s:s+1], rng)[:2]) for s in (0, 1)]
                b = acts[me][1]; name = fight.NAMES_OF_BUTTONS[b]; chosen[name] += 1
                if last_special and name == "hold " + last_special[-1]:
                    held += 1
                else:
                    if last_special and held: runs[(last_special, min(held, 10))] += 1
                    held = 0
                    last_special = name if name[:3] in ("236", "214", "623") or name[:2] == "22" else None
                (obs, frames), _, done, info = game.step(acts)
                if not done:
                    moves[int(game.record().reshape(2, -1)[me, fight.PATTERN])] += 1
            if not info["more"]: break
            same = True
finally:
    game.close()
total = sum(chosen.values())
print("choices:", ", ".join(f"{k} {v / total:.1%}" for k, v in chosen.most_common()))
print("special then held its button (decisions held, capped 10):", dict(runs) or "never")
print("distinct Aoko moves seen:", len(moves), "specials (200-599):", sorted(p for p in moves if 200 <= p < 600))
