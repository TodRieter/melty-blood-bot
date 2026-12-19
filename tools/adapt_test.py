"""Does bot/adapt.py help? The bot (player 2) fights the same opponents with and without adapting.

    py -3.13 tools/adapt_test.py <pid> [rounds] [strength]

The copy must be held in a match (tools/launch.py). Prints, per opponent, the bot's life share minus the
opponent's at the end of each round, averaged over the later half of the rounds, both ways.
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import adapt, fight, styles
from bot.model import Fast


def opponents(net):
    out = {name: (lambda seed, f=styles.ALL[name]: f) for name in ("guard", "jump", "rush", "mash")}
    for seed in range(6):
        out[f"habits{seed}"] = lambda s, seed=seed: styles.Habits(np.random.default_rng(seed))
    for seed in range(4):
        out[f"leaning{seed}"] = lambda s, seed=seed: styles.Leaning(net, np.random.default_rng(100 + seed), 2.0)
    return out


def main():
    pid = int(sys.argv[1])
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    strength = float(sys.argv[3]) if len(sys.argv) > 3 else adapt.STRENGTH
    net = Fast(torch.load(pathlib.Path(__file__).parents[1] / "runs/first/latest.pt", weights_only=False)["policy"])
    game = fight.Fight(pid)
    game.env.hold()
    try:
        game.env.load(fight.START)
    except mbenv.EnvError:
        mbenv.ready(game.env)
        game.env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
        game.env.save(fight.START)
    game.open()
    late = {"plain": [], "adapting": []}
    for name, make in opponents(net).items():
        line = []
        for way in ("plain", "adapting"):
            rng = np.random.default_rng(7)
            opponent = make(0)
            adapter = adapt.Adapter(strength) if way == "adapting" else None
            scores = []
            for _ in range(rounds):
                obs, frames = game.reset(middle=False)
                done = False
                while not done:
                    lean = adapter.lean(obs[1]) if adapter else None
                    d, b, _, _ = net.act(obs[1:2], frames[1:2], rng, lean)
                    mine = (int(d[0]), int(b[0]))
                    theirs = (styles.Leaning.__call__(opponent, obs[0], frames[0], rng)
                              if isinstance(opponent, styles.Leaning) else opponent(obs[0], rng))
                    before = obs[1]
                    (obs, frames), _, done, info = game.step([theirs, mine])
                    if adapter:
                        adapter.chose(before, *mine, game.lives[1] / game.full[1], game.lives[0] / game.full[0])
                if adapter:
                    adapter.round_over(game.lives[1] / game.full[1], game.lives[0] / game.full[0])
                scores.append(info["lives"][1] / game.full[1] - info["lives"][0] / game.full[0])
            later = float(np.mean(scores[rounds // 2:]))
            late[way].append(later)
            line.append(f"{way} {later:+.2f}")
            if adapter:
                line.append("; ".join(adapter.summary()))
        print(f"{name:10s}", "  ".join(line), flush=True)
    print(f"average   plain {np.mean(late['plain']):+.3f}  adapting {np.mean(late['adapting']):+.3f}  "
          f"better in {sum(a > p for a, p in zip(late['adapting'], late['plain']))}/{len(late['plain'])}")
    game.close()


if __name__ == "__main__":
    main()
