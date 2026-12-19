"""Force every choice on purpose, as player 2, and see whether bot/reads.py calls it what it was.

    py -3.13 tools/reads_test.py <pid> [-v]
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import fight
from bot.reads import Reader
from contact_test import CLOSE, walk_close

A, B, C, D = 1, 2, 4, 8
pad = mbenv.pad
N = pad()


def press(way, buttons, rest=5, gap=5):
    """Pressed over and over, so it comes out on the first frame it can."""
    return [pad(way, buttons)] * 3 + [pad(rest)] * gap


# Player 2 stands on the right: 6 is back, 4 is forward.
CHOICES = {"attack": press(5, A), "low attack": press(2, A, 2), "shield": press(5, D), "throw": press(4, A | D, 4),
           "jump": [pad(8)] * 8, "back-dash": [pad(6)] * 2 + [N] * 2 + [pad(6)] * 2 + [N] * 8,
           "dash": [pad(4)] * 2 + [N] * 2 + [pad(4)] * 2 + [N] * 8, "wait": [N] * 8}
EXPECT = {"low attack": "attack"}


def again(inputs, frames):
    return (inputs * (frames // len(inputs) + 1))[:frames]


def run(game, one, two, start=CLOSE):
    """Play both inputs and return (choices read, moves of player 2 by decision)."""
    game.env.load(start)
    reader, events, seen = Reader(me=0), [], []
    frames = max(len(one), len(two))
    one, two = one + [N] * (frames - len(one)), two + [two[-1]] * (frames - len(two))
    for at in range(0, frames - 3, 4):
        record = game.record().reshape(2, -1)
        seen.append(int(record[1, fight.PATTERN]))
        events += reader.see([int(v) for v in record[:, fight.PATTERN]], [int(v) for v in record[:, 0xB2C // 4]],
                             [int(v) for v in record[:, fight.X]], [int(v) for v in record[:, fight.Y]])
        game.env.run(list(zip(one[at:at + 4], two[at:at + 4])))
    return [(e.moment, e.option) for e in events], seen


def scenes():
    """(moment, expected choice, player 1's inputs, player 2's inputs, where from)"""
    sweep, jab = press(2, C, 2), press(5, A)
    strong = press(5, B)
    for name, inputs in CHOICES.items():
        option = EXPECT.get(name, name)
        # Pressing an attack or a throw after a successful shield gives the game's own follow-up instead.
        counter = "shield counter" if option in ("attack", "throw") else option
        yield "wake-up", option, sweep, [N] * 45 + again(inputs, 150), CLOSE
        yield "after blocking", option, jab, [pad(6)] * 12 + again(inputs, 90), CLOSE
        yield "after they shield", counter, jab, [pad(5, D)] * 8 + [N] * 2 + again(inputs, 110), CLOSE
        yield "after being shielded", option, [pad(5, D)] * 30, strong + again(inputs, 190), CLOSE
        dash = [pad(6)] * 2 + [N] * 2 + [pad(6)] * 2
        yield "when I dash in", option, [N] * 8 + dash, [N] * 20 + again(inputs, 70), "middle"
        yield "when I jump", option, [N] * 8 + [pad(8)] * 4, [N] * 20 + again(inputs, 70), "middle"
    yield "wake-up", "block", sweep + [N] * 60 + again(jab, 60), [N] * 45 + [pad(3)] * 150, CLOSE
    jump = [pad(7)] * 4
    yield "jump-in", "early attack", [N], jump + [N] * 6 + press(5, A) + [N] * 60, "middle"
    yield "jump-in", "late attack", [N], jump + [N] * 26 + press(5, A) + [N] * 50, "middle"
    yield "jump-in", "air shield", [N], jump + [N] * 12 + press(5, D) + [N] * 60, "middle"
    yield "jump-in", "empty jump", [N], jump + [N] * 80, "middle"
    throw = [pad(6, A | D)] * 3
    for way, option in ((4, "forward"), (6, "back"), (5, "straight up")):
        yield "recovery", option, throw, [N] * 20 + again([pad(way, A)] * 3 + [pad(way)] * 3, 130), CLOSE
    yield "recovery", "none", throw, [N] * 190, CLOSE
    for name, hit, at in (("lows", press(2, A, 2), CLOSE), ("other attacks", jab, CLOSE)):
        yield f"against my {name}", "crouch block", hit, [pad(3)] * 50, at
        yield f"against my {name}", "hit", hit, [N] * 50, at
    yield "against my other attacks", "stand block", jab, [pad(6)] * 50, CLOSE
    yield "against my lows", "shield", press(2, A, 2), [pad(2, D)] * 12 + [N] * 40, CLOSE
    yield "against my jump attacks", "stand block", [pad(9)] * 4 + [N] * 18 + press(5, B) + [N] * 40, [pad(6)] * 70, "middle"


if __name__ == "__main__":
    game = fight.Fight(int(sys.argv[1]))
    game.open()
    right = total = 0
    try:
        walk_close(game, 45000)
        game.env.save(CLOSE + 1)
        walk_close(game)
        for moment, option, one, two, start in scenes():
            events, seen = run(game, one, two, CLOSE + 1 if start == "middle" else start)
            got = [o for m, o in events if m == moment]
            good = got[:1] == [option]
            total, right = total + 1, right + good
            if not good or "-v" in sys.argv:
                short = [m for i, m in enumerate(seen) if not i or m != seen[i - 1]]
                print(f"{'ok   ' if good else 'WRONG'} {moment}: did {option}, read {got[:3]}   moves {short[:14]}")
        print(f"{game.names}: {right} of {total} right")
    finally:
        game.close()
