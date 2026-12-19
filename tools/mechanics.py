"""Which of the game's mechanics does a bot use in real fights? How often a fight, against itself and against the CPU.

    py -3.13 tools/mechanics.py <pid> <network.pt> [fights]

Counts the start of each move by the game's own move number, so a press that gave something else is not counted.
"""
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, grow_moves
from bot.model import Fast

def span(*parts):
    return frozenset(n for part in parts for n in (range(part[0], part[1] + 1) if isinstance(part, tuple) else (part,)))

KINDS = {"walk": span((11, 12)), "jump": span((35, 37)), "ground dash": span(43, 44), "back-dash": span(46, 47), "air dash": span(87),
         "standing normal": span((1, 3)), "low normal": span((4, 6)), "air normal": span((7, 9)),
         "throw tried": span(55), "throw landed": span(56, 57), "block": span(17, 18, 19), "shield": span(80, 81, 82),
         "after shield": span((93, 98)), "moon drive": span(147, 148), "heat": span(75), "arc drive": span((300, 359)),
         "special": span((100, 146), (149, 299), (360, 589)), "gets hit": span((600, 647)), "air recovery": span(32)}


def count(moves):
    """How often each kind begins in one player's moves, one a decision."""
    out = collections.Counter()
    for before, now in zip([None] + moves, moves):
        for name, numbers in KINDS.items():
            out[name] += now in numbers and before not in numbers
    return out


if __name__ == "__main__":
    saved = torch.load(sys.argv[2], weights_only=False)
    state = saved.get("policy", saved)
    if len(state["button.bias"]) < len(fight.BUTTONS):
        state = grow_moves.grow(state, -20)
    net, fights = Fast(state), int(sys.argv[3]) if len(sys.argv) > 3 else 60
    game = fight.Fight(int(sys.argv[1]), seed=1)
    game.open()
    rng, tables = np.random.default_rng(1), {}
    for cpu in (False, True):
        game.cpu(cpu)
        for _ in range(fights):
            obs, frames = game.reset(middle=False)
            rows, done = ([], []), False
            while not done:
                d, b, _, _ = net.act(obs, frames, rng)
                (obs, frames), _, done, _ = game.step([(int(d[i]), int(b[i])) for i in (0, 1)])
                for side in (0, 1):
                    rows[side].append(int(game.record()[side * fight.WORDS + fight.PATTERN]))
            for side in (0, 1):
                who = "CPU" if cpu and side else "bot vs CPU" if cpu else "bot vs itself"
                tables.setdefault((who, game.names[side]), []).append(count(rows[side]))
    game.cpu(False)
    game.close()
    print(f"{'starts a fight':16}" + "".join(f"{who + ' ' + name:>24}" for who, name in tables))
    for kind in KINDS:
        print(f"{kind:16}" + "".join(f"{np.mean([row[kind] for row in rows]):24.2f}" for rows in tables.values()))
