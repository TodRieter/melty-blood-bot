"""Where a training decision spends its time (2026-12-18: ~12 ms a decision a copy; projectiles only ~0.5 ms of it).
Plays DECISIONS decisions on one copy the way a worker does (both sides from one network, notes and reads on) under
cProfile, while the rest of the copies train. Prints decisions a second and the top functions; keeps runs/profile.txt.

    py -3.13 -u runs/profile_step.py PID
"""
import cProfile, io, pathlib, pstats, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot import fight
from bot.measure import load
from bot.model import Fast

DECISIONS = 1500


def play(game, net, rng):
    obs, frames = game.reset()
    for _ in range(DECISIONS):
        d, b, _, _ = net.act(obs, frames, rng)
        (obs, frames), _, done, _ = game.step([(int(d[0]), int(b[0])), (int(d[1]), int(b[1]))])
        if done:
            net.forget()
            obs, frames = game.reset()


def main():
    pid = int(sys.argv[1])
    game = fight.Fight(pid, seed=3, notes=True, listed=False, reads=True)
    game.open()
    net = Fast(load(ROOT / "runs" / "reads-moves" / "latest.pt"))
    rng = np.random.default_rng(3)
    try:
        profile = cProfile.Profile()
        began = time.perf_counter()
        profile.enable()
        play(game, net, rng)
        profile.disable()
        took = time.perf_counter() - began
    finally:
        game.close()
    out = io.StringIO()
    stats = pstats.Stats(profile, stream=out)
    out.write(f"{DECISIONS / took:.0f} decisions a second on one copy ({1000 * took / DECISIONS:.2f} ms each), the others training\n\n")
    stats.sort_stats("tottime").print_stats(25)
    stats.sort_stats("cumulative").print_stats(30)
    (ROOT / "runs" / "profile.txt").write_text(out.getvalue())
    print(out.getvalue()[:6000])


if __name__ == "__main__":
    main()
