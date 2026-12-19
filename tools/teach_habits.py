"""Teaches a network to answer habits, from replies that were tested in the game. Like the throw drill: only a push.

    py -3.13 tools/teach_habits.py collect MOMENTS.npz --network N.pt --minutes 20       in every open copy
    py -3.13 tools/teach_habits.py teach MOMENTS.npz N.pt RUNFOLDER

collect: real moments with the opponent getting up or done blocking, close by. From each, every reply is tried against every
habit, the best five again, and the winner is kept if it clearly beats what the network does. teach: where the network is
shown that habit, the winner gets a share of the odds. The same moment without it, or with another habit that this reply was
not best against, keeps the odds it had. So the only way to lower the loss is to read the habit.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import habit_check
from bot import fight, habits, reads
from bot.model import Fast

OPTIONS = ("attack", "shield", "block", "throw", "jump")
CLEAR = 0.04                    # health bars better than what the network does
SHARE = 0.5                     # odds of the tested reply once the habit is sure
AGAIN = 5


def near_moment(record, side, last):
    """Has the other player just begun to get up, or stopped blocking, close by?"""
    rows = record.reshape(2, -1)
    them = int(rows[1 - side, fight.PATTERN])
    if last is None or abs(int(rows[0, fight.X]) - int(rows[1, fight.X])) > 24000:
        return None
    if them in reads.UP and last not in reads.UP:
        return "wake-up"
    if last in reads.BLOCKING and them not in reads.BLOCKING and not reads.hurt(them) and not reads.attacking(int(rows[side, fight.PATTERN])):
        return "after blocking"
    return None


def work(pid, state, minutes, seed, out):
    game, kept = fight.Fight(pid, seed=seed, notes=True, listed=False), []
    tried = {moment: 0 for moment in habit_check.MOMENTS}
    try:
        game.open()
        rng, net = np.random.default_rng(seed), Fast(state)
        nets, end = [net, net], time.time() + 60 * minutes
        while time.time() < end:
            obs, frames = game.reset(middle=False)
            done, last, side = False, None, int(rng.integers(2))
            while not done and time.time() < end:
                d, b, _, _ = net.act(obs, frames, rng)
                (obs, frames), _, done, _ = game.step([(int(d[s]), int(b[s])) for s in (0, 1)])
                moment = None if done or min(game.lives) < 2500 else near_moment(game.record(), side, last)
                last = int(game.record().reshape(2, -1)[1 - side, fight.PATTERN])
                if not moment:
                    continue
                game.env.save(habit_check.SLOT)
                tried[moment] += 1
                for option in OPTIONS:
                    run = lambda reply, wait, rows=None: habit_check.swing(game, nets, rng, side, moment, option, reply, wait, rows)
                    first = {(name, wait): run(reply, wait) for name, reply in habit_check.REPLIES.items() for wait in habit_check.WAITS}
                    best = sorted(first, key=first.get, reverse=True)[:AGAIN]
                    # Judged on new tries only: the first was picked for being lucky too.
                    second = {key: np.mean([run(habit_check.REPLIES[key[0]], key[1]) for _ in range(2)]) for key in best}
                    key = max(second, key=second.get)
                    own = np.mean([run(None, 0) for _ in range(3)])
                    if second[key] > own + CLEAR:
                        rows = []
                        run(habit_check.REPLIES[key[0]], key[1], rows)
                        kept.append((moment, option, key, float(second[key] - own), rows))
                break                                   # one moment a fight, so they differ
    finally:
        game.close()
        out.put((tried, kept))


def collect(args):
    from bot.measure import load
    queue, pids = mp.Queue(), list(fight.matchups())
    for i, pid in enumerate(pids):
        mp.Process(target=work, args=(pid, load(args.network), args.minutes, int(time.time()) + i, queue)).start()
    answers = [queue.get() for _ in pids]
    kept = [one for _, rows in answers for one in rows]
    place = [habits.PLACE[moment, option] for moment, option, _, _, rows in kept for _ in rows]
    flat = [row for *_, rows in kept for row in rows]
    np.savez_compressed(args.file, obs=np.array([row[0] for row in flat], np.float32), frames=np.array([row[1] for row in flat]),
                        action=np.array([row[2] for row in flat]), place=np.array(place),
                        group=np.array([i for i, (*_, rows) in enumerate(kept) for _ in rows]))
    print({m: sum(t[m] for t, _ in answers) for m in habit_check.MOMENTS}, "moments,", len(kept), "clear winners,", len(flat), "choices to learn")
    for moment in habit_check.MOMENTS:
        for option in OPTIONS:
            here = [(key[0], gain) for m, o, key, gain, _ in kept if (m, o) == (moment, option)]
            names = sorted({name for name, _ in here}, key=lambda n: -sum(x == n for x, _ in here))
            print(f"  {moment}, they {option}: " + ", ".join(f"{name} {sum(x == name for x, _ in here)}" for name in names))


def book(rng, at, count):
    """Habit numbers with one sure habit at `at` (the rest as in real matches: little or other things). at None: not that one."""
    out = np.zeros((count, habits.HABITS), np.float32)
    for row in habits.ROWS.values():
        size = row.stop - row.start
        out[:, row] = rng.dirichlet([0.4] * size, count) * rng.choice([0, 0.5, 0.75, 0.85], (count, 1))
    for i, where in enumerate(at):
        row = next(row for row in habits.ROWS.values() if row.start <= where < row.stop)
        sure = rng.uniform(0.6, 0.87)
        out[i, row] = rng.dirichlet([0.4] * (row.stop - row.start)) * (0.87 - sure)
        out[i, where] += sure
    return out


def teach(policy, rows, steps=3000, seed=0, fast=1e-2, entry=1e-3, slow=1e-4, play=None):
    """fast: the learning rate of what reads the habits. entry: of the rest of the first layer. slow: of everything after it.
    play: (obs, frames) of ordinary fights, where nothing may change.
    With one rate for all, the network learned the moments by heart instead of reading the habit."""
    import torch
    from bot.model import Policy
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    net, old = Policy.like(policy), Policy.like(policy)
    net.load_state_dict(policy)
    old.load_state_dict(policy)
    groups = rows["group"]
    held = groups % 8 == 0                              # whole moments are kept back for the check
    obs, frames, action, place = rows["obs"], rows["frames"], rows["action"], rows["place"]
    at = slice(fight.OBS, fight.OBS + habits.HABITS)

    def batch(pick, kind):
        """kind: the habit shown, another one in the same moment, or a book without it."""
        x, where = obs[pick].copy(), place[pick]
        if kind == "other":
            first = np.array([next(r.start for r in habits.ROWS.values() if r.start <= w < r.stop) for w in where])
            where = first + (where - first + rng.integers(1, len(habits.OPTIONS), len(where))) % len(habits.OPTIONS)
        x[:, at] = book(rng, where if kind != "none" else [], len(pick))
        return torch.as_tensor(x), torch.as_tensor(frames[pick])

    def goal(x, f, pick):
        with torch.no_grad():
            d, b, v = old(x, f)
            d, b = torch.softmax(d, 1), torch.softmax(b, 1)
        if pick is not None:
            for odds, chosen in ((d, action[pick, 0]), (b, action[pick, 1])):
                chosen = torch.as_tensor(chosen)
                share = torch.maximum(odds[torch.arange(len(odds)), chosen], torch.tensor(SHARE))
                rest = (1 - share) / (1 - odds[torch.arange(len(odds)), chosen]).clamp(min=1e-6)
                odds *= rest[:, None]
                odds[torch.arange(len(odds)), chosen] = share
        return d, b, v

    first, seen = net.body[0].weight, np.flatnonzero(~held)
    optimizer = torch.optim.Adam([{"params": [first], "base": fast},
                                  {"params": [p for p in net.parameters() if p is not first], "base": slow}])
    keep = torch.full_like(first, entry / fast)         # Adam takes no notice of smaller gradients, so its steps are made smaller
    keep[:, fight.OBS:fight.OBS + fight.NOTES] = 1
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = group["base"] * (1 - step / steps)
        loss = 0
        for kind, size in (("shown", 256), ("other", 128), ("none", 128)):
            pick = rng.choice(seen, size)
            x, f = batch(pick, kind)
            d, b, v = goal(x, f, pick if kind == "shown" else None)
            got = net(x, f)
            loss = loss + size / 512 * (-(d * torch.log_softmax(got[0], 1)).sum(1).mean() - (b * torch.log_softmax(got[1], 1)).sum(1).mean()
                                        + 0.5 * ((got[2] - v) ** 2).mean())
        if play is not None:
            pick = rng.integers(len(play[0]) // 10, len(play[0]), 768)      # the first tenth is for the check
            x, f = torch.as_tensor(play[0][pick]), torch.as_tensor(play[1][pick])
            d, b, v = goal(x, f, None)
            got = net(x, f)
            loss = loss + 2 * (-(d * torch.log_softmax(got[0], 1)).sum(1).mean() - (b * torch.log_softmax(got[1], 1)).sum(1).mean()
                               + 0.5 * ((got[2] - v) ** 2).mean())
        optimizer.zero_grad()
        loss.backward()
        was = first.detach().clone()
        optimizer.step()
        with torch.no_grad():
            first.copy_(was + (first - was) * keep)
    report, pick = {"choices": len(obs), "kept back": int(held.sum())}, np.flatnonzero(held)
    for kind in ("shown", "other", "none"):
        x, f = batch(pick, kind)
        with torch.no_grad():
            report[f"odds of the tested reply, {kind}"] = [round(float(torch.softmax(m(x, f)[1], 1)[torch.arange(len(pick)), torch.as_tensor(action[pick, 1])].mean()), 3)
                                                           for m in (old, net)]
            report[f"other choices changed, {kind}"] = round(float((torch.softmax(net(x, f)[1], 1) - torch.softmax(old(x, f)[1], 1)).abs().sum(1).mean() / 2), 3)
    if play is not None:
        x, f = (torch.as_tensor(part[:min(len(part) // 10, 8000)]) for part in play)
        with torch.no_grad():
            report["choices changed in ordinary play"] = round(float((torch.softmax(net(x, f)[1], 1) - torch.softmax(old(x, f)[1], 1)).abs().sum(1).mean() / 2), 3)
    return {name: tensor.clone() for name, tensor in net.state_dict().items()}, report


def ordinary(pid, state, minutes, seed, out):
    """What the network sees in its own matches, habits book included."""
    game, rows = fight.Fight(pid, seed=seed, notes=True, listed=False), []
    try:
        game.open()
        rng, net, end = np.random.default_rng(seed), Fast(state), time.time() + 60 * minutes
        same = False
        while time.time() < end:
            obs, frames = game.reset(same=same)
            done = False
            while not done:
                rows.append((obs.copy(), frames.copy()))
                d, b, _, _ = net.act(obs, frames, rng)
                (obs, frames), _, done, info = game.step([(int(d[s]), int(b[s])) for s in (0, 1)])
            same = info["more"]
    finally:
        game.close()
        out.put((np.concatenate([o for o, _ in rows]).astype(np.float32), np.concatenate([f for _, f in rows])) if rows else None)


def collect_play(args):
    from bot.measure import load
    queue, pids = mp.Queue(), list(fight.matchups())
    for i, pid in enumerate(pids):
        mp.Process(target=ordinary, args=(pid, load(args.network), args.minutes, int(time.time()) + i, queue)).start()
    answers = [a for a in (queue.get() for _ in pids) if a]
    np.savez(args.file, obs=np.concatenate([o for o, _ in answers]), frames=np.concatenate([f for _, f in answers]))
    print(sum(len(o) for o, _ in answers), "ordinary choices")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["collect", "play", "teach"])
    parser.add_argument("file", type=pathlib.Path)
    parser.add_argument("paths", nargs="*", type=pathlib.Path)
    parser.add_argument("--play", type=pathlib.Path, help="teach: ordinary play, from `play`")
    parser.add_argument("--network", type=pathlib.Path)
    parser.add_argument("--minutes", type=float, default=20)
    args = parser.parse_args()
    if args.what == "collect":
        return collect(args)
    if args.what == "play":
        return collect_play(args)
    import torch
    source, folder = args.paths
    saved = torch.load(source, weights_only=False)
    play = None
    if args.play:
        kept = np.load(args.play)
        order = np.random.default_rng(0).permutation(len(kept["obs"]))[:80000]
        play = kept["obs"][order], kept["frames"][order]
    taught, report = teach(saved["policy"], dict(np.load(args.file)), play=play)
    print(json.dumps(report), flush=True)
    for place in (folder, folder.with_name(folder.name + "-start")):
        place.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": taught, "pool": saved.get("pool", []), "obs": fight.OBS, "notes": True}, folder.with_name(folder.name + "-start") / "latest.pt")
    torch.save(saved["policy"], folder / "start.pt")


if __name__ == "__main__":
    main()
