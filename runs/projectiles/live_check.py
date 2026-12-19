"""The new shots block, filled from the game: Akiha bot vs the user's Aoko copy, how often each slot is filled and with attacks."""
import pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight
from bot.measure import load
from bot.model import Fast
game = fight.Fight(int(sys.argv[1]), seed=6, notes=True, listed=False); game.open()
nets = [Fast(load(pathlib.Path(sys.argv[2]))), Fast(load(pathlib.Path(sys.argv[3])))]
rng = np.random.default_rng(6); block = []; start = time.time(); n = 0
try:
    obs, frames = game.reset(middle=False)
    print("obs width", obs.shape[1], "expected", fight.SEEN - 2 * fight.moves.LENGTH * fight.moves.FEATURES + fight.NOTES + fight.MORE + fight.TIMING + fight.SHOTS)
    while n < 1500:
        acts = [tuple(int(x[0]) for x in nets[s].act(obs[s:s+1], frames[s:s+1], rng)[:2]) for s in (0, 1)]
        (obs, frames), _, done, info = game.step(acts); n += 1
        if done:
            obs, frames = game.reset(middle=False, same=info["more"])
        block.append(obs[0, -fight.SHOTS:].reshape(fight.THEIRS + fight.OWN, fight.SHOT_FEATURES))
finally:
    game.close()
b = np.array(block)
print(f"{n / (time.time() - start):.0f} decisions/s")
print("slot filled:", np.round(b[:, :, 0].mean(0), 2))
print("slot is an attack:", np.round(b[:, :, 1].mean(0), 2))
print("their first slot when filled: dx mean %.2f, frames out mean %.2f, dist mean %.2f" % tuple(b[b[:, 0, 0] == 1][:, 0, [2, 6, 7]].mean(0)))
print("finite:", np.isfinite(b).all())
