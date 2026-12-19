"""Do objects carry the 0x76C (0x700) and the frames-into-move timer (0x72C) like players do? Akiha bot vs the user's
Aoko copy on an idle copy; per decision every Aoko object near Akiha, and whether Akiha's being hit or blocking begins next."""
import pathlib, sys, collections
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight, reads
from bot.measure import load
from bot.model import Fast
game = fight.Fight(int(sys.argv[1]), seed=4, notes=True, listed=False); game.open()
nets = [Fast(load(pathlib.Path(sys.argv[2]))), Fast(load(pathlib.Path(sys.argv[3])))]
rng = np.random.default_rng(2)
rows, timers = [], collections.defaultdict(list)
try:
    for m in range(int(sys.argv[4])):
        same = False
        for n in nets: n.forget()
        while True:
            obs, frames = game.reset(middle=False, same=same); done = False; was = 0
            while not done:
                acts = [tuple(int(x[0]) for x in nets[s].act(obs[s:s+1], frames[s:s+1], rng)[:2]) for s in (0, 1)]
                (obs, frames), _, done, info = game.step(acts)
                if done: break
                rec = game.record().reshape(2, -1); mine = int(rec[0, fight.PATTERN]); ax = float(rec[0, fight.X]); ay = float(rec[0, fight.Y])
                contact = (reads.hurt(mine) or mine in reads.BLOCKING) and not (reads.hurt(was) or was in reads.BLOCKING)
                was = mine
                addresses, actors = game.env.actors()
                for address, actor in zip(addresses, actors):
                    if address - game.env_shift() in fight.PLAYER_ADDRESSES or actor[fight.OWNER] != 1: continue
                    w = actor.view("<i4")
                    d = np.hypot(w[fight.X] - ax, w[fight.Y] - ay)
                    game.env_shift()
                    tail = np.frombuffer(game._peek.read(int(address) + 0x700, 0x80, fixed=False), "<i4")
                    rows.append((len(rows), int(w[fight.PATTERN]), int(tail[(0x76C - 0x700) // 4] != 0), int(tail[(0x72C - 0x700) // 4]), d, int(contact)))
            if not info["more"]: break
            same = True
finally:
    game.close()
r = np.array(rows, float)
near = r[:, 4] < 15000
for lim in (4000, 8000, 15000):
    for flag in (1, 0):
        sel = (r[:, 4] < lim) & (r[:, 2] == flag)
        print(f'within {lim}: 0x76C {flag}: {sel.sum():6.0f} moments, contact begins {r[sel, 5].mean():.3f}')
for flag in (1, 0):
    sel = near & (r[:, 2] == flag)
    print(f"0x76C {'on ' if flag else 'off'}: {sel.sum():6.0f} near-Akiha object moments, contact begins then {r[sel, 5].mean():.3f}")
print("objects with the pointer ever on:", sorted({int(p) for p in r[r[:, 2] == 1, 1]})[:40])
print("share of object moments with the pointer on: %.2f" % r[:, 2].mean())
t = r[:, 3]
print("0x72C on objects: min %d max %d, distinct %d" % (t.min(), t.max(), len(np.unique(t))))
