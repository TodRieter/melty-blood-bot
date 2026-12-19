"""Is there a reply that beats each habit? Real moments are saved, and every reply is tried against every option.

    py -3.13 tools/habit_check.py OUT.json --minutes 5

Each try starts from the same position. The opponent does the option, the bot the reply (or what the network would do),
then the networks play on; what counts is the health won minus lost until a second and a half after the moment.
"""
import argparse
import collections
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, play, reads, styles
from bot.model import Fast

AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
REPLIES = {"A": (0, AT["A"]), "low A": (3, AT["A"]), "B": (0, AT["B"]), "throw": (0, AT["A+shield"]), "shield": (0, AT["shield"]),
           "block low": (4, AT["block low"]), "jump": (7, 0)}
WAITS, KEEP, LENGTH, OWN = (0, 2, 4), 2, 24, 2       # decisions after they can act
MOMENTS = ("wake-up", "after blocking")
SLOT = 63


def swing(game, nets, rng, side, moment, option, reply, wait, rows=None):
    """rows: gets (what the bot saw, its move numbers, the reply) for every decision of the reply."""
    keep = rows
    game.env.load(SLOT)
    game.commit.clear()
    game.decisions, game.history[:], game.seen = 0, 0, []
    game.lives = [game.life(0), game.life(1)]
    before, them = list(game.lives), 1 - side
    other = styles.Planted(nets[them], rng, them)
    other.plan, other.loyal, other.change = {moment: (option, styles.Planted.ANSWERS[option][0])}, 1.0, None
    other.plan[moment] = (option, (styles.Planted.ANSWERS[option][0][0], AT[styles.Planted.ANSWERS[option][0][1]]))
    other.before, other.moment, other.left = (0, 0, 0, 0, 0), moment, other.HOLD
    obs, frames = game.observe()
    acted = 0 if moment == "after blocking" else None      # when they could act
    for at in range(2 * LENGTH):
        rows = game.record().reshape(2, -1)
        if acted is None and int(rows[them, fight.PATTERN]) not in reads.UP | reads.RISEN:
            acted = at
        if acted is not None and at >= acted + LENGTH:
            break
        d, b, _, _ = nets[side].act(obs[side:side + 1], frames[side:side + 1], rng)
        actions = [None, None]
        if reply and (acted is None or at < acted + wait):
            actions[side] = (0, 0)
        elif reply and at < acted + wait + KEEP:
            actions[side] = reply
            if keep is not None and game.commit.free(side):
                keep.append((obs[side].copy(), frames[side].copy(), reply))
        else:
            actions[side] = int(d[0]), int(b[0])
        if other.before[0] == 0 and at == 0:
            rows = game.record().reshape(2, -1)
            other.before = (int(rows[them, fight.PATTERN]), int(rows[side, fight.PATTERN]), int(rows[them, fight.SHIELDS]),
                            int(rows[side, fight.SHIELDS]), int(rows[them, fight.Y]))
        actions[them] = other(obs[them], frames[them], game.record(), rng)
        (obs, frames), _, done, _ = game.step(actions)
        if done:
            break
    lost = [(b - game.life(s)) / f for s, (b, f) in enumerate(zip(before, game.full))]
    return lost[them] - lost[side]


def work(pid, minutes, seed, out):
    game, rows = fight.Fight(pid, seed=seed), []
    try:
        game.open()
        rng, live = np.random.default_rng(seed), play.Live(busy=lambda: [])
        nets = [Fast(live.state(c)[0]) for c in game.characters]
        end, found = time.time() + 60 * minutes, collections.Counter()
        while time.time() < end:
            obs, frames = game.reset(middle=False)
            done, last, moment = False, None, None
            side = int(rng.integers(2))
            while not done and not moment:
                actions = []
                for s in (0, 1):
                    d, b, _, _ = nets[s].act(obs[s:s + 1], frames[s:s + 1], rng)
                    actions.append((int(d[0]), int(b[0])))
                (obs, frames), _, done, _ = game.step(actions)
                rec = game.record().reshape(2, -1)
                them = int(rec[1 - side, fight.PATTERN])
                if last is not None and not done and min(game.lives) > 2500 and rng.random() < 0.4:
                    if them in reads.UP and last not in reads.UP:
                        moment = "wake-up"
                    elif last in reads.BLOCKING and them not in reads.BLOCKING and not reads.hurt(them) and not reads.attacking(int(rec[side, fight.PATTERN])):
                        moment = "after blocking"
                    if moment and (abs(int(rec[0, fight.X]) - int(rec[1, fight.X])) > 24000 or found[moment] > min(found[m] for m in MOMENTS) + 2):
                        moment = None
                last = them
            if not moment:
                continue
            game.env.save(SLOT)
            found[moment] += 1
            table = {}
            for option in ("attack", "shield", "block", "throw", "jump"):
                table[option] = [{f"{name}+{wait}": swing(game, nets, rng, side, moment, option, reply, wait)
                                 for name, reply in REPLIES.items() for wait in WAITS} for _ in range(2)]
                for one in table[option]:
                    one["own"] = float(np.mean([swing(game, nets, rng, side, moment, option, None, 0) for _ in range(OWN)]))
            rows.append({"moment": moment, "character": game.characters[side], "table": table})
    finally:
        game.close()
        out.put(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--minutes", type=float, default=5)
    args = parser.parse_args()
    queue = mp.Queue()
    pids = list(fight.matchups())
    for i, pid in enumerate(pids):
        mp.Process(target=work, args=(pid, args.minutes, int(time.time()) + i, queue)).start()
    rows = [row for _ in pids for row in queue.get()]
    args.out.write_text(json.dumps(rows))
    report(rows)


def report(rows):
    """Picked on one try of a position, scored on the other, so luck does not count."""
    for moment in MOMENTS:
        here = [row["table"] for row in rows if row["moment"] == moment]
        print(f"\n{moment}: {len(here)} positions")
        if len(here) < 6:
            continue
        options, names = list(here[0]), list(here[0]["attack"][0])
        data = np.array([[[[try_[n] for n in names] for try_ in t[o]] for o in options] for t in here])     # position, option, try, reply
        at = np.arange(len(here))
        every = []
        for o, option in enumerate(options):
            gain, know = np.zeros(len(here)), np.zeros(len(here))
            for a, b in ((0, 1), (1, 0)):
                knowing = data[:, o, a].argmax(1)
                others = [x for x in range(len(options))]
                blind = data[:, others, a].mean(1).argmax(1)
                gain += (data[at, o, b, knowing] - data[at, o, :, -1].mean(1)) / 2
                know += (data[at, o, b, knowing] - data[at, o, b, blind]) / 2
            every.append((gain, know))
            print(f"  they {option:10} the bot now {data[:, o, :, -1].mean():+.3f} | best reply instead {say(gain)} | knowing the habit, beyond the best reply without knowing {say(know)}")
        print(f"  all: best reply instead {say(np.mean([g for g, _ in every], 0))} | knowing the habit {say(np.mean([k for _, k in every], 0))}")


def say(x):
    return f"{np.mean(x):+.3f} +-{1.96 * np.std(x) / len(x) ** 0.5:.3f}"


if __name__ == "__main__":
    main()
