"""What do both players go through when an attack hits, is blocked, is shielded or misses?

    py -3.13 tools/contact_test.py <pid>
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import fight

A, B, C, D = 1, 2, 4, 8
CLOSE = 62                      # slot


def moves_of(game, one, two, frames=50, start=CLOSE):
    """Both players' [move, frames in it] lists and the health they lost. one, two: inputs by frame, then the last stays."""
    game.env.load(start)
    before, out = [game.life(0), game.life(1)], ([], [])
    for i in range(frames):
        game.env.run([(one[min(i, len(one) - 1)], two[min(i, len(two) - 1)])])
        record = game.record()
        for side in (0, 1):
            move = int(record[side * fight.WORDS + fight.PATTERN])
            if out[side] and out[side][-1][0] == move:
                out[side][-1][1] += 1
            else:
                out[side].append([move, 1])
    return out, [b - game.life(s) for s, b in enumerate(before)]


def walk_close(game, gap=13000):
    game.env.load(fight.START)
    for _ in range(400):
        record = game.record()
        if record[fight.WORDS + fight.X] - record[fight.X] < gap:
            break
        game.env.run([(mbenv.pad(6), mbenv.pad(4))])
    for _ in range(20):
        game.env.run([(mbenv.pad(), mbenv.pad())])
    game.env.save(CLOSE)
    record = game.record()
    return int(record[fight.WORDS + fight.X] - record[fight.X])


if __name__ == "__main__":
    game = fight.Fight(int(sys.argv[1]))
    game.open()
    try:
        print(game.names, "distance", walk_close(game))
        pad = mbenv.pad
        idle = [pad()]
        guards = {"nothing": idle, "stand block": [pad(6)], "crouch block": [pad(3)],
                  "shield": [pad(5, D)] * 30 + idle, "low shield": [pad(2, D)] * 30 + idle, "back off": [pad(6), pad(), pad(6)]}
        tries = {f"{way}{name}": [pad(way, b)] * 3 + [pad(way if way == 2 else 5)] for way in (5, 2)
                 for name, b in (("A", A), ("B", B), ("C", C))}
        tries["throw"] = [pad(6, A | D)] * 3 + idle
        for name, inputs in tries.items():
            for guard, answer in guards.items():
                (own, their), lost = moves_of(game, inputs, answer)
                print(f"{name:6} on {guard:12} attacker {own}  defender {their}  health lost {lost}")
    finally:
        game.close()
