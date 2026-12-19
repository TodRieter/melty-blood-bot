"""Random play on the research copy, every frame of both players kept (for finding stun and recovery timers)."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mbenv
from census import census
pid, frames = int(sys.argv[1]), int(sys.argv[2])
env = mbenv.Env(pid)
print("ready after", mbenv.ready(env), "frames", flush=True)
env.save(0)
players = census(pid, frames, np.random.default_rng(1))
players = players[0] if isinstance(players, tuple) else players
np.save(pathlib.Path(__file__).with_name("players.npy"), np.asarray(players))
print("saved", np.asarray(players).shape)
