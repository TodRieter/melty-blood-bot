"""Can the bot do what the game's tutorial teaches? Does each thing in the real game with the bot's own choices.

    py -3.13 tools/tutorial_check.py PID
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import fight

AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
SLOT = 63


def main():
    game = fight.Fight(int(sys.argv[1]), seed=1, notes=True, listed=False)
    game.open()
    rows = lambda: game.record().reshape(2, -1)

    def give(side, word, value):
        game.env_shift()
        game._peek.write(mbenv.PLAYER + side * mbenv.PLAYER_BYTES + 4 * word, int(value).to_bytes(4, "little"))
        game.env.view()

    def do(mine, theirs=(), side=0, after=12):
        """Plays both lists of (direction, name) and gives the moves of `side`, and the records."""
        seen, out = [], []
        for i in range(max(len(mine), len(theirs)) + after):
            pick = lambda part: (part[i][0], AT[part[i][1]]) if i < len(part) else (0, 0)
            actions = [pick(mine), pick(theirs)] if side == 0 else [pick(theirs), pick(mine)]
            _, _, done, _ = game.step(actions)
            row = rows().copy()
            out.append(row)
            move = int(row[side, fight.PATTERN])
            if not seen or seen[-1] != move:
                seen.append(move)
            if done:
                break
        return seen, out

    game.reset(middle=False)
    before = rows()[0].copy()
    give(0, fight.METER, 0)
    give(0, fight.MOON, 3000)
    moves, out = do([(3, "moon charge")] * 25)
    print("moon charge: moves", moves[:6], "| meter 0 ->", out[-1][0, fight.METER], "| moon 3000 ->", out[-1][0, fight.MOON],
          "| health", before[fight.HEALTH], "->", out[-1][0, fight.HEALTH])
    for name, first in (("jump", (7, "no button")), ("super jump", (0, "super jump"))):
        game.reset(middle=False)
        moves, out = do([first], after=20)
        print(f"{name}: moves {moves[:6]}, highest {-min(int(r[0, fight.Y]) for r in out)}")
    game.reset(middle=False)
    moves, out = do([(8, "no button"), (0, "no button"), (0, "dash")], after=10)
    print("air dash: moves", moves[:8])
    game.prepare_close()
    game.reset(close=True)
    moves, out = do([(0, "A+shield")], [(0, "no button"), (0, "no button"), (0, "A+shield"), (0, "A+shield")], after=20)
    print("throw, and a throw break after 8 frames: thrower", moves, "| other", [int(r[1, fight.PATTERN]) for r in out][:12], "| damage", game.full[1] - out[-1][1, fight.HEALTH])
    game.reset(close=True)
    moves, out = do([(0, "A+shield")], after=20)
    print("throw without a break: damage", game.full[1] - out[-1][1, fight.HEALTH])
    for how in ("no button", "hold A", "hold D"):
        game.reset(close=True)
        _, out = do([(0, "C"), (2, "C")], [(0, "no button")] * 3 + [(0, how)] * 40, after=10)
        print(f"recovering with {how}: their moves", list(dict.fromkeys(int(r[1, fight.PATTERN]) for r in out))[:14])

    # A lost round gives a fourth bar.
    game.reset(middle=False)
    give(1, fight.HEALTH, 1)
    for _ in range(900):
        row, near = rows(), abs(int(rows()[0, fight.X]) - int(rows()[1, fight.X])) < 24000
        _, _, done, info = game.step([(0, int(game.rng.choice([1, 2, 3]))) if near else (1, 0), (0, 0)])
        if done:
            break
    if not info["more"]:
        raise SystemExit("the first round did not end in a knockout")
    game.reset(same=True)
    game.env.save(SLOT)
    for meter, name in ((40000, "last arc"), (30000, "last arc"), (40000, "heat"), (30000, "236B+C"), (10000, "heat")):
        for side in (1, 0):
            game.env.load(SLOT)
            give(side, fight.METER, meter)
            give(side, fight.HEALTH_KEPT, 9000)
            give(side, fight.HEALTH, 6000)
            moves, out = do([(0, name)], side=side, after=30)
            print(f"{name} with {meter // 10000} bars, {'lost' if side else 'won'} a round: moves {moves[:7]}, meter left {out[-1][side, fight.METER]}, "
                  f"heat left {out[-1][side, fight.HEAT_LEFT]}, health 6000 -> {out[-1][side, fight.HEALTH]}")
    game.close()


if __name__ == "__main__":
    main()
