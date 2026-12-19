"""Every time a hit or block begins on Akiha: how far Aoko is, Aoko's move, and the nearest Aoko object (distance, pattern, 0x76C)."""
import pathlib, sys, collections
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight, reads
from bot.measure import load
from bot.model import Fast
game = fight.Fight(int(sys.argv[1]), seed=5, notes=True, listed=False); game.open()
nets = [Fast(load(pathlib.Path(sys.argv[2]))), Fast(load(pathlib.Path(sys.argv[3])))]
rng = np.random.default_rng(5); rows = []; gaps = []
try:
    for m in range(int(sys.argv[4])):
        same = False
        for n in nets: n.forget()
        while True:
            obs, frames = game.reset(middle=False, same=same); done = False; was = 0; near_before = None
            while not done:
                acts = [tuple(int(x[0]) for x in nets[s].act(obs[s:s+1], frames[s:s+1], rng)[:2]) for s in (0, 1)]
                (obs, frames), _, done, info = game.step(acts)
                if done: break
                rec = game.record().reshape(2, -1); mine = int(rec[0, fight.PATTERN]); ax, ay = float(rec[0, fight.X]), float(rec[0, fight.Y])
                gaps.append(abs(float(rec[1, fight.X]) - ax))
                contact = (reads.hurt(mine) or mine in reads.BLOCKING) and not (reads.hurt(was) or was in reads.BLOCKING)
                was = mine
                if contact:
                    rows.append((abs(float(rec[1, fight.X]) - ax), int(rec[1, fight.PATTERN]), *(near_before or (np.inf, -1, -1)), mine in reads.BLOCKING))
                game.env_shift(); best = None
                addresses, actors = game.env.actors()
                for address, actor in zip(addresses, actors):
                    if address - game.env_shift() in fight.PLAYER_ADDRESSES or actor[fight.OWNER] != 1: continue
                    w = actor.view("<i4"); d = float(np.hypot(w[fight.X] - ax, w[fight.Y] - ay))
                    if best is None or d < best[0]:
                        flag = int(np.frombuffer(game._peek.read(int(address) + 0x76C, 4, fixed=False), "<i4")[0] != 0)
                        best = (d, int(w[fight.PATTERN]), flag)
                near_before = best
            if not info["more"]: break
            same = True
finally:
    game.close()
g = np.array(gaps); print("player gap percentiles 5/25/50/75/95:", np.percentile(g, [5, 25, 50, 75, 95]).astype(int))
r = np.array(rows, float)
print(len(r), "contacts; Aoko gap at contact percentiles 10/50/90:", np.percentile(r[:, 0], [10, 50, 90]).astype(int))
far = r[:, 0] > 25000
print(f"far contacts {far.sum():.0f}: nearest object dist median {np.median(r[far, 2]):.0f}, flagged {np.mean(r[far, 4] == 1):.2f}, blocked {r[far, 5].mean():.2f}")
print(f"close contacts {(~far).sum():.0f}: blocked {r[~far, 5].mean():.2f}")
print("Aoko moves at far contacts:", collections.Counter(int(p) for p in r[far, 1]).most_common(10))
print("nearest object patterns at far contacts:", collections.Counter(int(p) for p in r[far, 3]).most_common(10))
