"""Throw drill: does the bot throw somebody who blocks right next to it? Also prepares a network for the practice.

    py -3.13 tools/drill.py measure <network.pt> [...] --games 6 --fights 60     exchanges per copy
    py -3.13 tools/drill.py prepare <network.pt> <run folder> --games 6          teaches it to try throws and heat where they work
"""
import argparse
import json
import multiprocessing
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, styles, train
from bot.model import Fast

WISH = {"A+shield": 0.20, "heat": 0.05}     # the odds each gets to begin with, only in moments where it works
THROW, HEAT = (fight.NAMES_OF_BUTTONS.index(name) for name in ("A+shield", "heat"))
TRY = 63                        # slot
MOMENTS = 2500                  # a copy, to teach from


def works(game, side, button, theirs, moves, decisions=4):
    """Try this button from right here: does one of these moves start? The game goes back to where it was."""
    keep = (list(game.lives), game.decisions, game.history.copy(), list(game.commit.going), list(game.commit.left),
            list(game.seen), len(game.played), game.inputs.copy())
    game.env.save(TRY)
    found = False
    for at in range(decisions):
        actions = [theirs, theirs]
        actions[side] = (0, button if at == 0 else 0)
        game.step(actions)
        found = found or int(game.record()[side * fight.WORDS + fight.PATTERN]) in moves
    game.env.load(TRY)
    game.lives, game.decisions, game.history, game.commit.going, game.commit.left, game.seen = keep[:6]
    del game.played[keep[6]:]
    game.inputs = keep[7]
    return found


def wanted(odds, throw, heat):
    """The odds to teach: as they are, but with a share for a throw or heat in the rows where it works. Never less than now."""
    out = odds.copy()
    for rows, at, share in ((throw, THROW, WISH["A+shield"]), (heat, HEAT, WISH["heat"])):
        less = rows & (out[:, at] < share)
        rest = (1 - share) / np.maximum(1 - out[less, at], 1e-9)
        out[less] *= rest[:, None]
        out[less, at] = share
    return out


def moments(game, net, rng, want):
    """Situations close to the other player, and whether a throw and heat work in each."""
    obs_rows, frame_rows, throws, heats = [], [], [], []
    while len(obs_rows) < want:
        drill, side = rng.random() < 0.7, int(rng.integers(2))
        player = styles.Turtle(rng) if drill else None
        obs, frames = game.reset(close=drill)
        if rng.random() < 0.5:
            game.fill_meters()
            obs, frames = game.observe()
        done = waiting = False
        while not done and len(obs_rows) < want:
            d, b, _, _ = net.act(obs, frames, rng)
            actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
            if player:
                actions[1 - side] = player(obs[1 - side], rng)
            # The bot hardly ever stands still, but that is when a throw works. So make it wait now and then.
            waiting = rng.random() < (0.75 if waiting else 0.2)
            if waiting:
                actions[side] = (int(rng.choice([0, 0, 1, 3])), 0)
            if game.commit.free(side) and obs[side][styles.DISTANCE] < 0.35 and rng.random() < 0.6:
                rich = int(game.record()[side * fight.WORDS + fight.METER]) >= 10000
                throws.append(works(game, side, THROW, actions[1 - side], train.THROWN))
                heats.append(rich and works(game, side, HEAT, actions[1 - side], train.HEATED))
                obs_rows.append(obs[side].copy())
                frame_rows.append(frames[side].copy())
            (obs, frames), _, done, _ = game.step(actions)
    return np.array(obs_rows), np.array(frame_rows), np.array(throws), np.array(heats)


def teach(policy, obs, frames, throw, heat, steps=1500, seed=0):
    """The network with those odds. Direction, value and all other choices stay as they were, as well as that goes."""
    import torch
    from bot.model import Policy
    net = Policy.like(policy)
    net.load_state_dict(policy)
    soft = lambda z: torch.softmax(z, 1)
    with torch.no_grad():
        obs, frames = torch.as_tensor(obs), torch.as_tensor(frames)
        before = [torch.cat(parts) for parts in zip(*(net(o, f) for o, f in zip(obs.split(2048), frames.split(2048))))]
        direction, button, value = soft(before[0]), soft(before[1]).numpy().astype(np.float64), before[2]
    target = torch.as_tensor(wanted(button, throw, heat), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(obs), generator=generator)
    unseen, seen = order[:len(obs) // 10], order[len(obs) // 10:]
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 3e-4 * (1 - step / steps)
        pick = seen[torch.randint(len(seen), (512,), generator=generator)]
        d, b, v = net(obs[pick], frames[pick])
        loss = (-(target[pick] * torch.log_softmax(b, 1)).sum(1).mean() - (direction[pick] * torch.log_softmax(d, 1)).sum(1).mean()
                + 0.5 * ((v - value[pick]) ** 2).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        d, b, v = net(obs[unseen], frames[unseen])
    got, was, t, h = soft(b).numpy(), button[unseen.numpy()], throw[unseen.numpy()], heat[unseen.numpy()]
    mean = lambda rows: round(float(rows.mean()), 4) if len(rows) else None
    other = ~t & ~h
    report = {"moments": len(obs), "a throw works": mean(throw), "heat works": mean(heat),
              "throw odds where it works": [mean(was[t, THROW]), mean(got[t, THROW])],
              "throw odds elsewhere": [mean(was[~t, THROW]), mean(got[~t, THROW])],
              "heat odds where it works": [mean(was[h, HEAT]), mean(got[h, HEAT])],
              "other choices changed": mean(np.abs(got[other] - was[other]).sum(1) / 2)}
    return {name: tensor.clone() for name, tensor in net.state_dict().items()}, report


def exchange(game, net, rng, side):
    """One drill. (throws tried, throws landed, health swing)."""
    player, bonus = styles.Turtle(rng), train.Bonus()
    obs, frames = game.reset(close=True)
    begin, tried, landed, done = list(game.lives), 0, 0, False
    while not done:
        d, b, _, _ = net.act(obs, frames, rng)
        actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
        actions[1 - side] = player(obs[1 - side], rng)
        if game.commit.free(side):
            tried += actions[side][1] == THROW
        (obs, frames), _, done, info = game.step(actions)
        record = game.record()
        landed += bonus.give([int(record[s * fight.WORDS + fight.PATTERN]) for s in (0, 1)])[side] >= train.THROW_BONUS
    lost = [(b - l) / f for b, l, f in zip(begin, info["lives"], game.full)]
    return tried, landed, lost[1 - side] - lost[side]


def one_copy(job):
    pid, states, fights, seed, teaching = job
    game, out = fight.Fight(pid, seed=seed, listed=False), []
    game.open()
    try:
        game.prepare_close()
        if teaching:
            return moments(game, Fast(states[0]), np.random.default_rng(seed), MOMENTS)
        for state in states:
            rng = np.random.default_rng(seed)
            out.append([exchange(game, Fast(state), rng, i % 2) for i in range(fights)])
    finally:
        game.close()
    return out


def run(states, games, fights=0, teaching=False):
    """For each network the exchanges of every copy; teaching: every copy's moments instead."""
    jobs = [(pid, states, fights, 100 + i, teaching) for i, pid in enumerate(train.copies(games))]
    with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
        answers = pool.map(one_copy, jobs)
    return answers if teaching else [[answer[i] for answer in answers] for i in range(len(states))]


def read(path):
    import torch
    saved = torch.load(path, weights_only=False)
    return saved, saved.get("policy", saved)


def watch(folder):
    """The odds of a throw and heat where they work, from the newest save: does training keep them? Uses no copy."""
    rows, latest = np.load(folder / "moments.npz"), folder / "latest.pt"
    while not 1 <= time.time() - latest.stat().st_mtime <= 60:      # only right after a save, or the trainer may fail
        time.sleep(1)
    import io
    import torch
    saved = torch.load(io.BytesIO(latest.read_bytes()), weights_only=False)
    net, out = Fast(train.plain(saved["policy"])), {"minutes": round(saved["progress"]["seconds"] / 60, 1)}
    for name, at in (("throw", THROW), ("heat", HEAT)):
        z = net(rows[name + "_obs"], rows[name + "_frames"])[1].astype(np.float64)
        p = np.exp(z - z.max(1, keepdims=True))
        out[name] = round(float((p / p.sum(1, keepdims=True))[:, at].mean()), 4)
    print(json.dumps(out), flush=True)


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("measure", "prepare", "watch"))
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--fights", type=int, default=60)
    args = parser.parse_args()
    if args.what == "watch":
        return watch(args.paths[0])
    if args.what == "measure":
        states = [train.plain(read(path)[1]) for path in args.paths]
        for path, answers in zip(args.paths, run(states, args.games, args.fights)):
            rows = np.array([row for answer in answers for row in answer], float)
            sure = 1.96 * rows.std(0) / len(rows) ** 0.5
            print(json.dumps({"network": str(path), "exchanges": len(rows), "tried": round(rows[:, 0].mean(), 3),
                              "landed": round(rows[:, 1].mean(), 3), "landed_sure": round(sure[1], 3),
                              "with_a_throw": round(float((rows[:, 1] > 0).mean()), 3),
                              "swing": round(rows[:, 2].mean(), 4), "swing_sure": round(sure[2], 4),
                              "landed_by_copy": [round(float(np.mean([r[1] for r in a])), 2) for a in answers]}), flush=True)
        return
    path, folder = args.paths
    saved, policy = read(path)
    obs, frames, throw, heat = (np.concatenate(parts) for parts in zip(*run([train.plain(policy)], args.games, teaching=True)))
    taught, report = teach(policy, obs, frames, throw, heat)
    print(json.dumps(report), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "moments.npz", **{name: rows[:1500] for name, rows in (
        ("throw_obs", obs[throw]), ("throw_frames", frames[throw]), ("heat_obs", obs[heat]), ("heat_frames", frames[heat]))})
    begin = folder.with_name(folder.name + "-start")
    for place in (folder, begin):
        place.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": taught, "pool": saved.get("pool", []), "obs": fight.OBS}, begin / "latest.pt")
    torch.save(policy, folder / "start.pt")         # the opponent and yardstick: as it was


if __name__ == "__main__":
    main()
