"""Whole records (0x868 bytes) of the user's-Aoko objects each decision, the decision before a hit/block on Akiha began while
Aoko herself was far: which words tell the object that hit from the others."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight, reads
from bot.measure import load
from bot.model import Fast
game = fight.Fight(int(sys.argv[1]), seed=3, notes=True, listed=False); game.open()
nets = [Fast(load(pathlib.Path(sys.argv[2]))), Fast(load(pathlib.Path(sys.argv[3])))]
rng = np.random.default_rng(3)
hitters, others = [], []
try:
    for m in range(int(sys.argv[4])):
        same = False
        for n in nets: n.forget()
        while True:
            obs, frames = game.reset(middle=False, same=same); done = False; was = 0; before = []
            while not done:
                acts = [tuple(int(x[0]) for x in nets[s].act(obs[s:s+1], frames[s:s+1], rng)[:2]) for s in (0, 1)]
                (obs, frames), _, done, info = game.step(acts)
                if done: break
                rec = game.record().reshape(2, -1); mine = int(rec[0, fight.PATTERN]); ax, ay = float(rec[0, fight.X]), float(rec[0, fight.Y])
                far = abs(float(rec[1, fight.X]) - ax) > 25000
                contact = (reads.hurt(mine) or mine in reads.BLOCKING) and not (reads.hurt(was) or was in reads.BLOCKING)
                was = mine
                if contact and far and before:
                    d = [np.hypot(r[fight.X] - ax, r[fight.Y] - ay) for r in before]
                    i = int(np.argmin(d))
                    hitters.append(before[i]); others += [r for j, r in enumerate(before) if j != i]
                game.env_shift()
                addresses, actors = game.env.actors(); before = []
                for address, actor in zip(addresses, actors):
                    if address - game.env_shift() in fight.PLAYER_ADDRESSES or actor[fight.OWNER] != 1: continue
                    before.append(np.frombuffer(game._peek.read(int(address), fight.POOL_BYTES, fixed=False), "<i4").copy())
            if not info["more"]: break
            same = True
finally:
    game.close()
H, O = np.array(hitters), np.array(others)
print(len(H), "shot contacts,", len(O), "other objects then")
score = (H != 0).mean(0) - (O != 0).mean(0)
for w in np.argsort(-np.abs(score))[:14]:
    print(f"0x{w*4:X}: set in hitters {(H[:, w] != 0).mean():.2f}, in others {(O[:, w] != 0).mean():.2f}; hitter values {np.unique(H[:, w])[:5]}")
np.savez(pathlib.Path(__file__).with_name("objects_full.npz"), hitters=H, others=O)
