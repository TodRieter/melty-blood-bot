"""Self-play training with PPO, on the real Melty Blood simulation. Adapted from the Skullgirls bot.

    py -3.13 -m bot.train runs/first --minutes 60 --games 4

The copies in E:\\MeltyBlood-Bot\\copies.txt must be running, muted and held at a round start
(tools/launch.py). Each copy has its own pair of characters, listed in matchups.txt.

One network plays both fighters. Most fights are against itself, some against
its own older versions and some against the scripts in styles.py. It stops and
saves when time is up, on Ctrl+C, or when runs/<name>/stop exists. Running it
again on the same folder carries on.
"""
import argparse
import json
import multiprocessing
import multiprocessing.connection
import os
import pathlib
import signal
import threading
import time
import traceback

import numpy as np
import torch

from . import fight, helpers, meter_score, scoring, progress as judge, pulse, read_score, reads, styles
from .model import MEMORY, Fast, Policy, more_buttons, widen, with_danger, with_memory

COPIES_FILE = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot")) / "copies.txt"     # MB_GAME: the bot copy of the game

PIECES = 2              # a collect is handed out in this many pieces a copy: one done early takes another (2026-12-18: 26% idle)
HORIZON = 4096          # decisions per update, both players together when it plays itself
GAMMA, LAMBDA = 0.995, 0.95
# With --ahead. What comes later counts for half after 46 seconds instead of 9, and a choice is credited with what happens over
# the next 3 seconds instead of 1.2, so keeping the meter for later can pay. Winning the match counts too, not only its rounds.
AHEAD_GAMMA, AHEAD_LAMBDA, MATCH_WON = 0.999, 0.98, 1.0
WARM_UP = 10            # updates that only teach it the new worth of positions, before its choices change
EPOCHS, BATCH = 4, 1024
RATE, CLIP_RANGE, ENTROPY, VALUE_COST, MAX_GRAD, MAX_KL = 3e-4, 0.2, 0.01, 0.5, 0.5, 0.03
POOL = 12               # older versions kept as opponents
POOL_EVERY = 25         # updates
# What the fights are against. The anchor is the network the run started from: always there, so the run cannot
# drift away from beating it. Without an anchor or older versions, their share goes to fights against itself.
SHARES = {"cpu": 0.30, "scripts": 0.05, "strings": 0.10, "anchor": 0.10, "pool": 0.20, "self": 0.25}
PRACTICE = {"turtle": 0.12}     # with --practice: share of fights against styles.Turtle, taken evenly from all others
THROWN, HEATED = (56, 57), range(75, 79)        # moves: a throw that landed, heat starting
THROW_BONUS, HEAT_BONUS = 0.10, 0.05            # in health bars. Fades to nothing, so in the end only winning counts
EXCHANGES = 7                   # drills in a row against the turtle, each starting next to it
METER_CHANCE = 0.3              # with --practice: fights that begin with meter for heat
PLANTED = 0.60                  # with --notes: share of matches against styles.Planted
# With --rivals: what the matches are against at first, and after RAMP seconds. The share of "you" goes to the bot where nobody
# plays that character, and others that are not there yet to matches against itself.
EARLY = {"scripts": 0.15, "strings": 0.10, "cpu": 0.05, "punisher": 0.10, "bot": 0.05, "you": 0.05, "planted": 0.0, "pool": 0.10, "self": 0.40}
LATER = {"scripts": 0.02, "strings": 0.05, "cpu": 0.18, "punisher": 0.22, "bot": 0.13, "you": 0.10, "planted": 0.05, "pool": 0.12, "self": 0.13}
RAMP = 3600
# A network with a memory meets more players who differ from match to match, because only then is remembering worth something.
DIFFERENT = {"scripts": 0.02, "strings": 0.03, "cpu": 0.14, "punisher": 0.15, "bot": 0.10, "you": 0.10, "planted": 0.18, "leaning": 0.08,
             "pool": 0.12, "self": 0.08}
STRETCH = 128           # decisions (8.5 s) it learns through in one piece. What it remembers lasts longer: every piece begins with
                        # the memory it really had then
TOGETHER = 2048         # decisions in a batch then. Fewer, larger batches: one stretch after the other is slow, side by side is not
READS_FADE = 0.0         # millions of decisions until the reads bonus is gone (bot/scoring.py), 0: never
GUESS = 0.1             # how much foreseeing what the opponent begins next counts in what it learns
NEW_BUTTON = -3.0       # where choices a network does not know yet begin (2026-12-18, held moves: -5 left them at 0.2% in all)
DANGER_COST = 0.1       # with the danger head (train --danger): how much foreseeing an attack reaching it counts
CPU = "the game's own CPU"      # always player 2
KNOWN, KEEP_WAKE_UP = 0.5, 0.10    # with --notes: matches that begin with the habits known; chance to keep a wake-up close by
KEEP, KEEP_PRESSURE = 0.0005, 0.01    # chance a decision that the position is kept to start later fights from
KEEP_ZONING = 0.01      # with train --zoning, also from a shot coming at long range (2026-12-18: the bots lost most to Aoko's beams)
ZONING = os.environ.get("MB_ZONING") == "1"    # set by train --zoning, read in the copies' own processes too
ZONERS = os.environ.get("MB_ZONERS") == "1"    # train --zoners: styles.Zoner among the rivals, also in the copies' processes
ZONER_SHARE = 0.15      # of matches against rivals
METERING = lambda: os.environ.get("MB_METER") == "1"     # train --meter: bot/meter_score.py, also in the copies' processes
ENDED = 3               # exit code when the run ended itself for not improving
CHECK_EVERY = 20        # minutes between progress checks
CHECK_FIGHTS = 200      # against each yardstick
KEEP_EVERY = 500        # updates between versions kept for good, to compare later
NORMALIZE_UPDATES = 50  # the input scale is fixed after this many updates
DEVICE = torch.device("cpu")    # where it learns: train --device cuda for the graphics card (2026-12-18). Everything else stays on cpu


def on_cpu(value):
    """Weights or optimizer state as they are saved and sent: on the cpu, so a cpu-only torch can read them."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: on_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(on_cpu(item) for item in value)
    return value


class Scale:
    """Running mean and spread of every feature."""

    def __init__(self):
        self.mean, self.square, self.count = np.zeros(fight.OBS), np.ones(fight.OBS), 1e-4

    def add(self, rows):
        rows = rows[:, :fight.OBS].astype(np.float64)
        total = self.count + len(rows)
        mean, var = rows.mean(0), rows.var(0)
        delta = mean - self.mean
        self.square = (self.square * self.count + var * len(rows)
                       + delta ** 2 * self.count * len(rows) / total) / total
        self.mean += delta * len(rows) / total
        self.count = total

    def copy_to(self, policy):
        policy.mean[:fight.OBS] = torch.tensor(self.mean, dtype=torch.float32)
        policy.std[:fight.OBS] = torch.tensor(np.sqrt(self.square) + 1e-2, dtype=torch.float32)


def fade(done, steady=False):
    """What is left of the bonus when this part of the run (0 to 1) is over. steady: all of it."""
    return 1.0 if steady else max(0.0, 1 - done / 0.6)


class Bonus:
    """A little extra for landing a throw and for starting heat, so that the bot tries them often enough to learn."""

    def __init__(self):
        self.before = (0, 0)

    def give(self, moves):
        out = []
        for was, now in zip(self.before, moves):
            out.append(THROW_BONUS * (now in THROWN and was not in THROWN) + HEAT_BONUS * (now in HEATED and was not in HEATED))
        self.before = tuple(moves)
        return out


def choose_opponent(rng, pool, net, notes, anchors=(), practice=False):
    """(name, player). None as the player means the current network itself."""
    roll = rng.random()
    if practice:
        if roll < PRACTICE["turtle"]:
            return "turtle", styles.Turtle(rng)
        roll = (roll - PRACTICE["turtle"]) / (1 - PRACTICE["turtle"])
    if notes:
        # Players with habits, because those are the ones worth adapting to. All others have none on purpose.
        if roll < PLANTED:
            return "planted", "planted"
        roll = (roll - PLANTED) / (1 - PLANTED)
    for kind, share in SHARES.items():
        if roll < share:
            break
        roll -= share
    if kind == "cpu":
        return "cpu", CPU
    if kind == "scripts":
        name = str(rng.choice(list(styles.ALL)))
        return name, styles.ALL[name]
    if kind == "strings":
        return "strings", styles.Strings(rng)
    if kind == "anchor" and anchors:
        return "anchor", anchors[int(rng.integers(len(anchors)))]
    if kind == "pool" and pool:
        return "pool", pool[int(rng.integers(len(pool)))]
    return "self", None


def choose_rival(rng, pool, net, rivals, stage, characters):
    """(name, player, the side it has to play or None) with --rivals. stage: 0 at the start of the training, 1 after RAMP."""
    remembers = getattr(net, "remembers", 0)
    kinds = list(DIFFERENT if remembers else LATER)
    odds = np.array([DIFFERENT[kind] if remembers else EARLY[kind] + (LATER[kind] - EARLY[kind]) * stage for kind in kinds])
    kind = str(rng.choice(kinds, p=odds / odds.sum()))
    if (ZONERS or os.environ.get("MB_ZONERS") == "1") and rng.random() < ZONER_SHARE:
        kind = "zoner"
    side = None
    if kind == "you":
        seats = [s for s in (0, 1) if characters[s] == rivals.get("you", (None, None))[1]]
        if seats:
            return "you", rivals["you"][0], int(rng.choice(seats))
        kind = "bot"
    if kind == "cpu":
        return "cpu", CPU, 1
    if kind == "scripts":
        name = str(rng.choice(list(styles.ALL)))
        return name, styles.ALL[name], side
    if kind == "strings":
        return "strings", styles.Strings(rng), side
    if kind == "bot" and "bot" in rivals:
        return "bot", rivals["bot"][0], side
    if kind in ("punisher", "planted", "leaning", "zoner"):
        return kind, kind, side
    if kind == "pool" and pool:
        return "pool", pool[int(rng.integers(len(pool)))], side
    return "self", None, side


def play(opponent, obs, frames, side, rng, record=None):
    if opponent is CPU:
        return 0, 0                 # the game does not listen to us
    if isinstance(opponent, Fast):
        d, b, _, _ = opponent.act(obs[side:side + 1], frames[side:side + 1], rng)
        return int(d[0]), int(b[0])
    if isinstance(opponent, (styles.Planted, styles.Punisher, styles.Zoner)):
        return opponent(obs[side], frames[side], record, rng)
    if isinstance(opponent, styles.Leaning):
        return opponent(obs[side], frames[side], rng)
    return opponent(obs[side], rng)


class Collector:
    """Keeps one fight going and cuts it into training data."""

    ahead, sight = False, (GAMMA, LAMBDA)
    pulse = None                # tells the training window about the fight, see bot/pulse.py
    scores, guess = {}, None    # with --reads: a ReadScore for each player that learns, and the network's last guesses

    def __init__(self, game, rng):
        self.game, self.rng = game, rng
        if getattr(game, "ahead", False):
            self.ahead, self.sight = True, (AHEAD_GAMMA, AHEAD_LAMBDA)
        self.fresh = True
        self.rounds = 0             # left against the same opponent
        self.anchors = []           # fixed opponents that never leave
        self.rivals, self.stage = {}, 1.0       # {name: (network, the character it plays or None)}, see choose_rival
        self.mind = {}              # the memories of the network that learns. Its weights change during a match, these stay
        self.practice, self.extra, self.bonus = False, 0.0, Bonus()      # throws and heat; extra: weight of the bonus
        self.scoring = getattr(game, "reads", False)     # extra reward for reads, needs a network with a memory
        self.scores, self.guess = {}, None

    def start(self, pool, net):
        same = self.rounds > 0
        if not same:
            self.mind.clear()
            seat = None
            if self.rivals:
                self.name, self.opponent, seat = choose_rival(self.rng, pool, net, self.rivals, self.stage, self.game.characters)
            else:
                self.name, self.opponent = choose_opponent(self.rng, pool, net, self.game.notes, self.anchors, self.practice)
            self.side = 1 - seat if seat is not None else 0 if self.opponent is CPU else int(self.rng.integers(2))
            if self.opponent == "punisher":
                base = self.rivals["bot"][0] if "bot" in self.rivals and self.rng.random() < 0.6 else net
                self.opponent = styles.Punisher(base, self.rng, 1 - self.side)
            if self.opponent == "planted":
                base = pool[int(self.rng.integers(len(pool)))] if pool and self.rng.random() < 0.3 else net
                self.opponent = styles.Planted(base, self.rng, 1 - self.side)
            if self.opponent == "zoner":
                base = self.rivals["bot"][0] if "bot" in self.rivals and self.rng.random() < 0.5 else net
                self.opponent = styles.Zoner(base, self.rng, 1 - self.side)
            if self.opponent == "leaning":
                base = pool[int(self.rng.integers(len(pool)))] if pool and self.rng.random() < 0.3 else net
                self.opponent = styles.Leaning(base, self.rng)
            if isinstance(self.opponent, Fast):
                self.opponent = styles.own(self.opponent)
            self.game.cpu(self.opponent is CPU)
            self.sides = (0, 1) if self.opponent is None else (self.side,)
            self.drill = self.practice and self.name == "turtle"
            self.rounds = EXCHANGES if self.drill else 1
        elif isinstance(self.opponent, (styles.Planted, styles.Punisher, styles.Zoner)):
            self.opponent.next_round()
        self.rounds -= 1
        self.obs, self.frames = self.game.reset(same=same, close=self.drill)
        if not same and isinstance(self.opponent, styles.Planted) and self.rng.random() < KNOWN:
            self.game.tell(self.side, self.opponent.habits(), self.rng)
        self.bonus, self.openings = Bonus(), pulse.Openings()
        self.scores = {side: read_score.ReadScore(side) for side in self.sides} if self.scoring else {}
        self.meters = {side: meter_score.MeterScore(side) for side in self.sides} if METERING() else {}
        self.pulse = pulse.careful(self.pulse, "over", self.name, None, "none")       # one that was not finished
        self.fresh = False

    def collect(self, net, pool, want):
        data = {key: [] for key in ("obs", "frames", "direction", "button", "logp", "adv", "ret", "value")}
        results, count = [], 0
        remembers = getattr(net, "remembers", 0)
        if remembers:
            net.mind = self.mind
            data.update({key: [] for key in ("mask", "at", "memory", "next", "danger")})
        while count < want:
            if self.fresh:
                self.start(pool, net)
            track = {side: [] for side in self.sides}
            openings = getattr(self, "openings", None) or pulse.Openings()     # of this round: start() below begins a new count
            every, patterns = {side: [] for side in self.sides}, []      # with a memory: all decisions, also those inside a block
            done = False
            while not done and (count < want or not all(self.game.commit.free(s) for s in self.sides)):
                d, b, logp, value = net.act(self.obs, self.frames, self.rng)
                self.guess = net.foreseen if remembers and self.scores else None
                actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
                if self.opponent is not None:
                    actions[1 - self.side] = play(self.opponent, self.obs, self.frames, 1 - self.side, self.rng, self.game.record())
                free = [self.game.commit.free(s) for s in (0, 1)]
                if remembers:
                    patterns.append([int(row[fight.PATTERN]) for row in self.game.record().reshape(2, -1)])
                    for s in self.sides:
                        every[s].append((self.obs[s], self.frames[s], net.before[s], free[s]))
                mind = net.before if remembers else None
                if self.pulse:
                    lives = [l / f for l, f in zip(self.game.lives, self.game.full)]
                    self.pulse = pulse.careful(self.pulse, "beat", self.name, None if self.opponent is None else self.side, self.obs,
                                               self.frames, actions, lives, self.game.score, mind)
                    self.pulse = pulse.careful(self.pulse, "keep", self.obs, self.frames, actions, lives, self.game.record(), mind)
                obs, frames, reward, done, info = self.advance(actions)
                if not done:                        # else the record may be of the next round already
                    openings.see(self.game.record())
                for s in self.sides:
                    if free[s]:
                        track[s].append([self.obs[s], self.frames[s], d[s], b[s], logp[s], value[s], reward[s]])
                        count += 1
                    elif track[s]:
                        track[s][-1][6] += reward[s]        # still the block chosen before
                self.obs, self.frames = obs, frames
            if done:
                self.pulse = pulse.careful(self.pulse, "over", self.name, None if self.opponent is None else self.side, info["winner"])
            more = done and info.get("more") and not self.drill
            round_reads = {**self.read_results(), **self.meter_results()}      # before start() below begins the next round's count
            if more:
                # The match goes on: what is left of the meters is worth what the next round is worth.
                self.rounds = 1
                self.start(pool, net)
            last = net(self.obs, self.frames)[2] if more or not done or info["cut"] else np.zeros(2)
            for s in self.sides:
                if remembers:
                    self.finish_all(track[s], every[s], reads.coming([row[1 - s] for row in patterns], done), float(last[s]), data, *self.sight,
                                    danger=reads.danger([row[s] for row in patterns], done))
                else:
                    self.finish(track[s], float(last[s]), data, *self.sight)
            if done:
                score = None if info["winner"] is None else float(info["winner"] == self.side)
                results.append({"against": self.name, "won": score, "ko": info["ko"], "side": self.side,
                                "length": info["decisions"], "hit": openings.hit, "swinging": openings.swinging,
                                "lives": [round(l / f, 3) for l, f in zip(info["lives"], self.full)],
                                "dealt": self.start_lives[1 - self.side] - info["lives"][1 - self.side],
                                "taken": self.start_lives[self.side] - info["lives"][self.side],
                                **round_reads})
                self.fresh = not more
        arrays = {key: np.array(value) for key, value in data.items()}
        return arrays, results

    def advance(self, actions):
        if self.game.decisions == 0:
            self.start_lives, self.full = list(self.game.lives), list(self.game.full)
        scoring = self.scores and self.guess is not None
        if scoring:
            was = self.moves()
            before = [life / full for life, full in zip(self.game.lives, self.game.full)]
        meters = getattr(self, "meters", {})
        if meters:
            record = self.game.record()
            gauge = [int(record[side * fight.WORDS + fight.METER]) for side in (0, 1)]
            lives_then = [life / full for life, full in zip(self.game.lives, self.game.full)]
        (obs, frames), reward, done, info = self.game.step(actions)
        if meters:
            record = self.game.record()
            lives_now = [life / full for life, full in zip(info["lives"] if done else self.game.lives, self.game.full)]
            reward = list(reward)
            for side, m in meters.items():
                other = 1 - side
                reward[side] += m.step(gauge[side], int(record[side * fight.WORDS + fight.METER]), (lives_then[side], lives_then[other]),
                                       (lives_now[side], lives_now[other]), int(record[side * fight.WORDS + fight.PATTERN]))
                if done:
                    reward[side] += m.finish()
        if scoring:
            after = info["lives"] if done else self.game.lives
            lost = [max(0.0, b - life / full) for b, life, full in zip(before, after, self.game.full)]
            reward = list(reward)
            for side, score in self.scores.items():
                reward[side] += score.finish(lost) if done else score.step(was, self.moves(), lost, self.guess[side])
        if self.ahead and done and not info["more"] and max(self.game.score) >= fight.WINS:
            reward = [r + (MATCH_WON if self.game.score[side] >= fight.WINS else -MATCH_WON) for side, r in enumerate(reward)]
        if self.extra:
            record = self.game.record()
            more = self.bonus.give([int(record[side * fight.WORDS + fight.PATTERN]) for side in (0, 1)])
            reward = [r + self.extra * m for r, m in zip(reward, more)]
        # Keep some positions from real play to start later fights from.
        # Mostly moments under pressure, to practise defence.
        zoned = (ZONING or os.environ.get("MB_ZONING") == "1") and getattr(self.game, "zoned", bool)()
        odds = KEEP_PRESSURE if self.game.under_pressure() else KEEP_ZONING if zoned else KEEP
        if self.game.notes and not done:
            rows = self.game.record().reshape(2, -1)
            rising = any(int(row[fight.PATTERN]) in reads.UP for row in rows)
            if rising and abs(int(rows[0, fight.X]) - int(rows[1, fight.X])) < reads.NEAR:
                odds = KEEP_WAKE_UP
        if not done and self.rng.random() < odds and min(l / f for l, f in zip(self.game.lives, self.game.full)) > 0.15:
            self.game.keep_middle()
        return obs, frames, reward, done, info

    def moves(self):
        record = self.game.record()
        return tuple(int(record[side * fight.WORDS + fight.PATTERN]) for side in (0, 1))

    def meter_results(self):
        meters = getattr(self, "meters", {})
        if not meters:
            return {}
        out = {key: sum(m.counts[key] for m in meters.values()) for key in next(iter(meters.values())).counts}
        return {**out, "meter_extra": sum(m.total for m in meters.values())}

    def read_results(self):
        """How the reads of the round went, for the log."""
        if not self.scores:
            return {}
        return {"reads_right": sum(s.right for s in self.scores.values()), "reads_wrong": sum(s.wrong for s in self.scores.values()),
                "read_extra": sum(s.total for s in self.scores.values())}

    @staticmethod
    def finish(track, last, data, gamma=GAMMA, lam=LAMBDA):
        if not track:
            return
        obs, frames, d, b, logp, value, reward = zip(*track)
        value = np.array(value, np.float32)
        after = np.append(value[1:], last)
        adv, run = np.zeros(len(track), np.float32), 0.0
        for t in reversed(range(len(track))):
            run = reward[t] + gamma * after[t] - value[t] + gamma * lam * run
            adv[t] = run
        for key, rows in (("obs", obs), ("frames", frames), ("direction", d), ("button", b), ("logp", logp),
                          ("adv", adv), ("ret", adv + value), ("value", value)):
            data[key].extend(rows)


    @classmethod
    def finish_all(cls, track, every, coming, last, data, gamma, lam, danger=None):
        """For a network with a memory: every decision in order, so it can be replayed. mask: which of them were choices."""
        chosen = {key: [] for key in ("obs", "frames", "direction", "button", "logp", "adv", "ret", "value")}
        cls.finish(track, last, chosen, gamma, lam)
        obs, frames, memory, free = zip(*every)
        free = np.array(free)
        for key, rows in (("obs", obs), ("frames", frames), ("memory", memory), ("mask", free), ("at", range(len(free))), ("next", coming)):
            data[key].extend(rows)
        if "danger" in data:
            data["danger"].extend(danger if danger is not None else [-1] * len(free))
        for key in ("direction", "button", "logp", "adv", "ret", "value"):
            rows = np.zeros(len(free), np.int64 if key in ("direction", "button") else np.float32)
            rows[free] = chosen[key]
            data[key].extend(rows)


def set_stretch(decisions):
    """train --stretch: learn through longer pieces of a fight (512 is 34 s), so habits that show over longer are learned too.
    A batch keeps at least 8 pieces side by side."""
    global STRETCH, TOGETHER
    STRETCH, TOGETHER = decisions, max(2048, 8 * decisions)


def stretches(at, rng=None):
    """Pieces of at most STRETCH decisions in a row, some together in every batch. at: place of each row in its round.
    Yields (rows, their place, shape, first row of every piece), as Policy.sequence wants them."""
    first = np.flatnonzero(at % STRETCH == 0)
    length = np.diff(np.append(first, len(at)))
    group, size = [], 0
    order = np.random.permutation(len(first)) if rng is None else rng.permutation(len(first))
    for number, piece in enumerate(order):
        group.append(piece)
        size += length[piece]
        if size >= TOGETHER or number == len(order) - 1:
            rows = np.concatenate([first[p] + np.arange(length[p]) for p in group])
            place = np.concatenate([np.arange(length[p]) * len(group) + column for column, p in enumerate(group)])
            yield rows, torch.as_tensor(place), (int(length[group].max()), len(group)), first[group]
            group, size = [], 0


def update_memory(policy, optimizer, data, heat=ENTROPY):
    """As update(), for a network with a memory: it learns through stretches of a fight, so also what is worth remembering."""
    tensors = {key: torch.as_tensor(value).to(DEVICE) for key, value in data.items()}
    chosen, adv = tensors["mask"], tensors["adv"].float()
    adv = (adv - adv[chosen].mean()) / (adv[chosen].std() + 1e-8)
    ret, old, coming = tensors["ret"].float(), tensors["logp"].float(), tensors["next"]
    stats, steps = np.zeros(6), 0
    warns = hasattr(policy, "danger") and "danger" in tensors
    soon = tensors["danger"] if warns else None
    for _ in range(EPOCHS):
        kls = []
        for rows, place, shape, first in stretches(data["at"]):
            if not data["mask"][rows].any():
                continue                # all inside blocks or held moves: nothing chosen to learn from (crashed 2026-12-19)
            rows, place, first = (torch.as_tensor(x).to(DEVICE) for x in (rows, place, first))
            *heads, value, guess = policy.sequence(tensors["obs"][rows], tensors["frames"][rows], place, shape, tensors["memory"][first])
            use = chosen[rows]
            pick = rows[use]
            heads = [torch.distributions.Categorical(logits=x[use]) for x in heads]
            logp = heads[0].log_prob(tensors["direction"][pick]) + heads[1].log_prob(tensors["button"][pick])
            entropy = (heads[0].entropy() + heads[1].entropy()).mean()
            ratio = (logp - old[pick]).exp()
            gain = torch.min(ratio * adv[pick], ratio.clamp(1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv[pick]).mean()
            miss = ((value[use] - ret[pick]) ** 2).mean()
            known = coming[rows] >= 0
            wrong = torch.nn.functional.cross_entropy(guess[known], coming[rows][known]) if known.any() else guess.sum() * 0
            loss = -gain + VALUE_COST * miss - heat * entropy + GUESS * wrong
            late = guess.sum() * 0
            if warns:
                told = soon[rows] >= 0
                if told.any():
                    late = torch.nn.functional.binary_cross_entropy_with_logits(policy.danger(policy.seen)[told, 0],
                                                                                soon[rows][told].float())
                    loss = loss + DANGER_COST * late
            if not torch.isfinite(loss):
                raise RuntimeError("loss is not finite")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - (logp - old[pick])).mean().item()
            kls.append(kl)
            stats += (gain.item(), miss.item(), entropy.item(), kl, wrong.item(), late.item())
            steps += 1
        if np.mean(kls) > MAX_KL:
            break
    stats /= steps
    odds = torch.bincount(coming[coming >= 0], minlength=len(reads.NEXT)).float()
    odds = odds[odds > 0] / odds.sum()
    ret, value = ret[chosen], tensors["value"].float()[chosen]
    return {"gain": stats[0], "value_loss": stats[1], "entropy": stats[2], "kl": stats[3],
            "explained": 1 - ((ret - value).var() / ret.var().clamp(min=1e-8)).item(),
            # How much better it foresees the opponent than somebody who only knows how often each thing happens: 0 to 1.
            "foresees": 1 - stats[4] / max(float(-(odds * odds.log()).sum()), 1e-8),
            **({"warned": warned(soon, stats[5])} if warns else {})}


def warned(soon, loss):
    """How much better it foresees an attack reaching it than somebody who only knows how often that happens: 0 to 1."""
    p = float(soon[soon >= 0].float().mean()) if (soon >= 0).any() else 0.0
    if not 0 < p < 1:
        return 0.0
    return 1 - loss / -(p * np.log(p) + (1 - p) * np.log(1 - p))


def update(policy, optimizer, data, heat=ENTROPY):
    if getattr(policy, "remembers", 0):
        return update_memory(policy, optimizer, data, heat)
    tensors = {key: torch.as_tensor(value).to(DEVICE) for key, value in data.items()}
    adv = tensors["adv"].float()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret, old = tensors["ret"].float(), tensors["logp"].float()
    count, stats, steps = len(adv), np.zeros(4), 0
    for _ in range(EPOCHS):
        kls = []
        for pick in torch.randperm(count, device=DEVICE).split(BATCH):
            direction, button, value = policy(tensors["obs"][pick], tensors["frames"][pick])
            heads = [torch.distributions.Categorical(logits=x) for x in (direction, button)]
            logp = heads[0].log_prob(tensors["direction"][pick]) + heads[1].log_prob(tensors["button"][pick])
            entropy = (heads[0].entropy() + heads[1].entropy()).mean()
            ratio = (logp - old[pick]).exp()
            gain = torch.min(ratio * adv[pick], ratio.clamp(1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv[pick]).mean()
            miss = ((value - ret[pick]) ** 2).mean()
            loss = -gain + VALUE_COST * miss - heat * entropy
            if not torch.isfinite(loss):
                raise RuntimeError("loss is not finite")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - (logp - old[pick])).mean().item()
            kls.append(kl)
            stats += (gain.item(), miss.item(), entropy.item(), kl)
            steps += 1
        if np.mean(kls) > MAX_KL:
            break
    spread = ret.var().item()
    stats /= steps
    return {"gain": stats[0], "value_loss": stats[1], "entropy": stats[2], "kl": stats[3],
            "explained": 1 - ((ret - tensors["value"].float()).var().item() / spread) if spread > 0 else 0.0}


def make_optimizer(policy, saved=None):
    """Adam, the danger head (if any) in a group of its own after the rest: a save from before the head carries on."""
    head = list(policy.danger.parameters()) if hasattr(policy, "danger") else []
    rest = [p for p in policy.parameters() if all(p is not h for h in head)]
    if saved is not None and len(saved["param_groups"]) == 1:
        optimizer = torch.optim.Adam(rest, lr=RATE, eps=1e-5)
        optimizer.load_state_dict(saved)
        if head:
            optimizer.add_param_group({"params": head})
        return optimizer
    optimizer = torch.optim.Adam([{"params": rest}] + ([{"params": head}] if head else []), lr=RATE, eps=1e-5)
    if saved is not None:
        optimizer.load_state_dict(saved)
    return optimizer


def warm_up(policy, data):
    """Only the last layer of the value learns: with --ahead positions are worth other amounts than the network was taught, and
    until it knows them every choice would look good or bad for the wrong reason."""
    obs, frames, ret = (torch.as_tensor(data[key]).to(DEVICE) for key in ("obs", "frames", "ret"))
    kept = []
    hook = policy.value.register_forward_hook(lambda layer, given, out: kept.append(given[0]))
    with torch.no_grad():
        for o, f in zip(obs.split(4096), frames.split(4096)):
            policy(o, f)
    hook.remove()
    x, ret = torch.cat(kept), ret.float()
    optimizer = torch.optim.Adam(policy.value.parameters(), lr=1e-3)
    for _ in range(10):
        for pick in torch.randperm(len(x), device=DEVICE).split(BATCH):
            miss = ((policy.value(x[pick]).squeeze(1) - ret[pick]) ** 2).mean()
            optimizer.zero_grad()
            miss.backward()
            optimizer.step()
    left = ret - torch.as_tensor(data["value"]).float().to(DEVICE)
    return {"gain": 0.0, "value_loss": miss.item(), "entropy": 0.0, "kl": 0.0, "explained": 1 - (left.var() / ret.var()).item()}


def evaluate(game, net, opponents, rng, fights=8):
    opponents = {name: styles.own(opponent) for name, opponent in opponents.items()}
    return _evaluate(game, net, opponents, rng, fights)


def _evaluate(game, net, opponents, rng, fights):
    """Fights from the start of a round, half on each side. Returns results per opponent."""
    table = {}
    for name, opponent in opponents.items():
        won = knocked = drew = 0
        swings = []
        game.cpu(opponent is CPU)
        dealt = taken = 0.0
        for index in range(fights):
            side = 0 if opponent is CPU else index % 2
            for player in (net, opponent):
                if isinstance(player, Fast):
                    player.forget()
            obs, frames = game.reset(middle=False)
            done = False
            while not done:
                d, b, _, _ = net.act(obs, frames, rng)
                actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
                actions[1 - side] = play(opponent, obs, frames, 1 - side, rng)
                (obs, frames), _, done, info = game.step(actions)
            won += info["winner"] == side
            drew += info["winner"] is None
            knocked += info["winner"] == side and info["ko"]
            dealt += (game.full[1 - side] - info["lives"][1 - side]) / game.full[1 - side]
            taken += (game.full[side] - info["lives"][side]) / game.full[side]
            swings.append(round(info["lives"][side] / game.full[side]
                                - info["lives"][1 - side] / game.full[1 - side], 4))
        table[name] = {"fights": fights, "won": won, "by_ko": knocked, "drew": drew,
                       "dealt": round(dealt / fights, 3), "taken": round(taken / fights, 3), "swings": swings}
    game.cpu(False)
    return table


def adaptation(game, net, rng, opponents=10, rounds=5):
    """Do the notes help? The same players with habits, with notes kept and with notes wiped every round.

    Returns {"kept": [opponents, rounds], "wiped": ...} of damage dealt minus taken, in life bars.
    """
    table = {"kept": [], "wiped": []}
    for index in range(opponents):
        seed, side = int(rng.integers(2 ** 31)), index % 2
        for way in table:
            own = np.random.default_rng(seed)
            opponent = styles.Habits(own) if index % 4 < 2 else styles.Leaning(net, own)
            row = []
            for number in range(rounds):
                if way == "wiped" or number == 0:
                    net.forget()
                obs, frames = game.reset(middle=False, same=way == "kept" and number > 0)
                done = False
                while not done:
                    d, b, _, _ = net.act(obs, frames, rng)
                    actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
                    actions[1 - side] = play(opponent, obs, frames, 1 - side, rng)
                    (obs, frames), _, done, info = game.step(actions)
                row.append(info["lives"][side] / game.full[side] - info["lives"][1 - side] / game.full[1 - side])
            table[way].append(row)
    return table


PROFILED = 8


def lineage(folder):
    """Decisions a bot had learned before its folder began: before.txt, or the base of runs/twin_chain.py's folder."""
    folder = pathlib.Path(folder)
    try:
        return int((folder / "before.txt").read_text())
    except (OSError, ValueError):
        pass
    try:
        chain = json.loads((folder.parent / "twin-chain.json").read_text())
    except (OSError, ValueError):
        return 0
    return int(chain.get("base", 0)) if chain.get("folder") == folder.name else 0


def work(pipe, pid, seed, options, number=0, run=None, weights=None):
    """One process per copy of the game. Does what the trainer asks until told to close."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if weights is None:
        scoring.apply(os.environ.get("MB_SCORING") or None)    # a fresh process: the run's weights again
    else:
        scoring.put(weights)        # a helper on another PC: the trainer's weights
    game = None
    try:
        game = fight.Fight(seed=seed, pid=pid, **options)
        game.open()
        if options.get("meter_chance"):
            game.prepare_close()
            game.env.load(fight.START)
        rng = np.random.default_rng(seed)
        collector, pool = Collector(game, rng), []
        reads_kappa = read_score.KAPPA      # the full reads bonus, before any fading
        if run:
            collector.pulse = pulse.Pulse(run.name, number, game.characters, game.names, folder=run)
        names = [f"{name} (#{number})" for name, number in zip(game.names, game.characters)]
        pipe.send(("ok", " vs ".join(names)))
        # Speed check: with <run>/profile-worker there, worker 0 profiles its first PROFILED collects -> worker-profile.txt.
        profiled = run is not None and number == 0 and (pathlib.Path(run) / "profile-worker").exists()
        if profiled:
            import cProfile, io, pstats
            profile, timing = cProfile.Profile(), {"collects": 0, "waited": 0.0, "collecting": 0.0, "steps": 0}
        while True:
            asked = time.time()
            name, *details = pipe.recv()
            if profiled:
                timing["waited"] += time.time() - asked
            if name == "close":
                break
            if name == "collect":
                state, want, *practice = details
                collector.practice, collector.extra = practice or (False, 0.0)
                if profiled:
                    began = time.time()
                    profile.enable()
                answer = collector.collect(Fast(state), pool, want)
                if profiled:
                    profile.disable()
                    timing["collecting"] += time.time() - began
                    timing["collects"] += 1
                    timing["steps"] += len(answer[0]["obs"])
                    if timing["collects"] == PROFILED:
                        out = io.StringIO()
                        out.write(f"{timing}\n{1000 * timing['collecting'] / max(timing['steps'], 1):.2f} ms a kept decision; "
                                  f"waited for the trainer {timing['waited']:.1f} s of {timing['waited'] + timing['collecting']:.1f} s\n\n")
                        stats = pstats.Stats(profile, stream=out)
                        stats.sort_stats("tottime").print_stats(30)
                        stats.sort_stats("cumulative").print_stats(40)
                        (pathlib.Path(run) / "worker-profile.txt").write_text(out.getvalue())
                        (pathlib.Path(run) / "profile-worker").unlink(missing_ok=True)
                        profiled = False
            elif name == "pool":
                drop, state = details
                if drop is not None:
                    del pool[drop]
                pool.append(Fast(state))
                answer = None
            elif name == "rival":
                kind, state, character = details
                collector.rivals[kind] = Fast(state), character
                answer = None
            elif name == "stage":
                collector.stage, = details
                answer = None
            elif name == "fade":            # the reads bonus, faded (READS_FADE)
                read_score.KAPPA = reads_kappa * details[0]
                answer = None
            elif name == "anchor":
                collector.anchors.append(Fast(details[0]))
                answer = None
            elif name == "evaluate":
                state, opponents, fights = details
                players = {key: CPU if key == "cpu" else styles.ALL[key] if value is None else Fast(value)
                           for key, value in opponents.items()}
                answer = evaluate(game, Fast(state), players, rng, fights)
                collector.fresh, collector.rounds = True, 0
            elif name == "adaptation":
                state, count = details
                answer = adaptation(game, Fast(state), rng, count)
                collector.fresh, collector.rounds = True, 0
            pipe.send(("ok", answer))
    except (EOFError, BrokenPipeError):
        pass                        # the trainer is gone
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        if game:
            game.close()


def together(rows):
    """Evaluation results of several sets of fights as one."""
    fights = sum(row["fights"] for row in rows)
    out = {key: sum(row[key] for row in rows) for key in ("fights", "won", "by_ko", "drew")}
    out["swings"] = [swing for row in rows for swing in row["swings"]]
    return {**out, **{key: round(sum(row[key] * row["fights"] for row in rows) / fights, 3) for key in ("dealt", "taken")}}


class Crew:
    """The worker processes, one for each copy of the game."""

    def __init__(self, pids, seed, run=None, **options):
        # One thread each. The copies of the game need the rest.
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
        context = multiprocessing.get_context("spawn")
        self.pipes, self.workers = [], []
        for index, pid in enumerate(pids):
            ours, theirs = context.Pipe()
            worker = context.Process(target=work, args=(theirs, pid, seed + 1000 * index, options, index, run), daemon=True)
            worker.start()
            theirs.close()
            self.pipes.append(ours)
            self.workers.append(worker)
        self.local, self.dead, self.ready, self.lock = len(self.pipes), set(), [], threading.Lock()
        self.options, self.seed, self.schedule = options, seed, None
        self.kinds = {"pool": [], "anchor": [], "rival": {}, "stage": None, "fade": None}
        self.matchups = self.answers(self.pipes)            # the trainer's own copies (tests and checkpoints use these)
        self.names, self.pairs = list(self.matchups), helpers.local_pairs(pids)
        self.got_names = list(self.names)

    # ---- helpers on other PCs (bot/helpers.py): they join between collects and may leave at any time
    def remote(self, pipe):
        return pipe not in self.pipes[:self.local]

    def remember(self, message):
        kind = message[0]
        if kind == "pool":
            if message[1] is not None:
                del self.kinds["pool"][message[1]]
            self.kinds["pool"].append(message[2])
        elif kind == "anchor":
            self.kinds["anchor"].append(message[1])
        elif kind == "rival":
            self.kinds["rival"][message[1]] = message
        elif kind in ("stage", "fade"):
            self.kinds[kind] = message

    def replay(self):
        out = [("pool", None, state) for state in self.kinds["pool"]] + [("anchor", state) for state in self.kinds["anchor"]]
        out += list(self.kinds["rival"].values()) + [self.kinds[kind] for kind in ("stage", "fade") if self.kinds[kind]]
        return out

    def welcome(self, connection, name, pair):
        """From the door's thread: catch the newcomer up, then it waits for the next collect."""
        with self.lock:
            for message in self.replay():
                connection.send(message)
                if connection.recv()[0] != "ok":
                    raise RuntimeError("the helper failed to catch up")
            self.ready.append((connection, name, pair))

    def admit(self):
        with self.lock:
            for connection, name, pair in self.ready:
                self.pipes.append(connection)
                self.names.append(name)
                self.pairs.append(pair)
            self.ready = []

    def prune(self):
        if not self.dead:
            return
        keep = [at for at, pipe in enumerate(self.pipes) if pipe not in self.dead]
        for pipe in self.dead:
            try:
                pipe.close()
            except OSError:
                pass
        self.pipes, self.names, self.pairs = ([row[at] for at in keep] for row in (self.pipes, self.names, self.pairs))
        self.dead = set()

    def playing(self):
        return list(self.pairs) + [pair for *_, pair in list(self.ready)]

    def tell(self, pipes, message):
        """Sends to each; a helper that is gone is let go. True if every one got it."""
        sent = True
        for pipe in pipes:
            try:
                pipe.send(message)
            except OSError:
                if not self.remote(pipe):
                    raise
                self.dead.add(pipe)
                sent = False
        return sent

    def answers(self, pipes):
        out = []
        for pipe in pipes:
            if pipe in self.dead:
                out.append(None)
                continue
            try:
                status, answer = pipe.recv()
            except (EOFError, OSError):
                status, answer = "gone", None
            if status != "ok" and getattr(self, "local", None) is not None and self.remote(pipe):
                print(f"a helper left ({status})" + (f"\n{answer}" if status == "error" else ""), flush=True)
                self.dead.add(pipe)
                out.append(None)
                continue
            if status == "gone":
                raise RuntimeError("a worker died")
            if status != "ok":
                raise RuntimeError("a worker failed\n" + answer)
            out.append(answer)
        return out

    waiting, kept = False, None      # with --overlap: a collect sent and not yet answered; its answers if another request came first

    def send(self, *message):
        """The same request to every worker, answered later by receive(): the trainer learns meanwhile. A collect goes out
        in pieces: every copy starts on one, and one that is done takes the next while the total is not reached."""
        self.message = message
        if message[0] == "collect":
            self.prune()
            self.admit()
            self.piece = max(message[2] // PIECES, 1)
            message = (message[0], message[1], self.piece, *message[3:])
        self.tell(self.pipes, message)
        self.waiting = True

    def gather(self):
        message = getattr(self, "message", ("",))
        if message[0] != "collect":
            return self.answers(self.pipes)
        # The same total as with the trainer's copies alone: helpers fill a round sooner, the learning is unchanged.
        total, piece = message[2] * self.local, self.piece
        busy = {at for at, pipe in enumerate(self.pipes) if pipe not in self.dead}
        coming, got, done, idle = piece * len(busy), [[] for _ in self.pipes], 0, []
        again = (message[0], message[1], piece, *message[3:])
        while busy:
            for pipe in multiprocessing.connection.wait([self.pipes[i] for i in busy]):
                at = self.pipes.index(pipe)
                answer, = self.answers([pipe])
                coming -= piece
                if answer is None:      # a helper left: its piece is lost, copies that are done make up for it
                    busy.discard(at)
                    while done + coming < total and idle:
                        other = idle.pop(0)
                        if self.tell([self.pipes[other]], again):
                            coming += piece
                            busy.add(other)
                    continue
                got[at].append(answer)
                data = answer[0]
                decisions = int(data["mask"].sum()) if "mask" in data else len(data["adv"])
                done += decisions
                if self.schedule:
                    self.schedule.add(self.pairs[at], decisions)
                if done + coming < total and self.tell([pipe], again):
                    coming += piece
                else:
                    busy.discard(at)
                    idle.append(at)
        if self.schedule:
            self.schedule.save()
        kept = [at for at in range(len(self.pipes)) if got[at]]
        self.got_names = [self.names[at] for at in kept]
        self.prune()
        return [({key: np.concatenate([part[0][key] for part in got[at]]) for key in got[at][0][0]},
                 [row for part in got[at] for row in part[1]]) for at in kept]

    def receive(self):
        if self.waiting:
            self.kept, self.waiting = self.gather(), False
        out, self.kept = self.kept, None
        return out

    def ask(self, *message, pipes=None):
        """The same request to every worker (or to these pipes)."""
        if self.waiting:                # answers come in order: first those of the collect that was sent
            self.kept, self.waiting = self.gather(), False
        with self.lock:
            if pipes is None and message[0] in self.kinds:
                self.remember(message)  # for helpers that join later
                for entry in list(self.ready):
                    try:
                        entry[0].send(message)
                        entry[0].recv()
                    except (EOFError, OSError):
                        self.ready.remove(entry)
            targets = list(self.pipes if pipes is None else pipes)
            self.tell(targets, message)
            out = self.answers(targets)
        self.prune()
        return out

    def evaluate(self, state, opponents, fights):
        """Every copy plays its share against every opponent. Opponents are {name: network state, or None for a script}.

        Returns {matchup: {opponent: results}}. Copies with the same matchup are added up.
        """
        each = -(-fights // self.local)
        each += each % 2            # as many on each side
        tables = {}
        for matchup, answer in zip(self.matchups, self.ask("evaluate", state, opponents, each, pipes=self.pipes[:self.local])):
            table = tables.setdefault(matchup, {})
            for name, row in answer.items():
                table[name] = together([table[name], row]) if name in table else row
        return tables

    def adaptation(self, state, opponents):
        each = -(-opponents // self.local)
        answers = self.ask("adaptation", state, each, pipes=self.pipes[:self.local])
        return {way: [row for answer in answers for row in answer[way]] for way in ("kept", "wiped")}

    def close(self):
        if self.waiting:
            try:
                self.receive()
            except (RuntimeError, OSError):
                pass
        for pipe in self.pipes + [entry[0] for entry in self.ready]:
            try:
                pipe.send(("close",))
            except OSError:
                pass
        for worker in self.workers:
            worker.join(20)


def copies(count):
    """Process ids of the first running copies of the game, from copies.txt."""
    pids = [int(word) for word in COPIES_FILE.read_text().split()]
    if len(pids) < count:
        raise SystemExit(f"only {len(pids)} copies are listed in {COPIES_FILE}")
    return pids[:count]


def plain(state):
    """Network weights as numpy arrays, to send to the workers."""
    return {name: value.detach().cpu().numpy().copy() for name, value in state.items()}


def put_in_place(part, target):
    """Windows refuses while somebody reads the old file, such as the live bot. That takes a moment, not the run."""
    for _ in range(50):
        try:
            return part.replace(target)
        except PermissionError:
            time.sleep(0.2)
    part.replace(target)


def save(folder, policy, optimizer, scale, progress, pool, options):
    part = folder / "latest.part"
    torch.save({"policy": on_cpu(policy.state_dict()), "optimizer": on_cpu(optimizer.state_dict()), "progress": progress,
                "scale": (scale.mean, scale.square, scale.count), "pool": pool, "obs": fight.OBS, **options}, part)
    put_in_place(part, folder / "latest.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--decisions", type=int, default=0, help="also stop once the run has learned from this many in all")
    parser.add_argument("--device", default="cpu", help="where it learns: cpu, or cuda for the graphics card (AMD's torch for ROCm too)")
    parser.add_argument("--scoring", type=pathlib.Path, help="this run's scoring weights (as runs/scoring.json); trials use it")
    parser.add_argument("--alone", action="store_true", help="no helpers even with runs/helpers-on (trials run several at once)")
    parser.add_argument("--helpers", action="store_true", help="let other PCs help (tools/helper.py); also with runs/helpers-on")
    parser.add_argument("--overlap", action="store_true",
                        help="the copies play the next batch while the trainer learns from the last (one update behind)")
    parser.add_argument("--entropy", type=float, default=ENTROPY, help="temperature: how much trying other moves is worth")
    parser.add_argument("--unjudged", action="store_true", help="no progress checks: something else judges it (tools/night.py)")
    parser.add_argument("--games", type=int, default=1, help="how many copies of the game to use")
    parser.add_argument("--zoners", action="store_true", help="practise against zoners (styles.Zoner), 15%% of rival matches")
    parser.add_argument("--meter", action="store_true", help="score meter use and Forced Release like reads (bot/meter_score.py)")
    parser.add_argument("--pids", default="", help="the copies to use, comma separated, instead of the first of copies.txt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--danger", action="store_true",
                        help="with a memory: also learn to foresee an attack reaching it (a head of its own, nothing plays from it)")
    parser.add_argument("--zoning", action="store_true", help="also start fights from moments a shot comes at long range")
    parser.add_argument("--stretch", type=int, default=STRETCH,
                        help="with a memory: decisions it learns through in one piece (128 is 8.5 s, 512 is 34 s)")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--delay", type=int, default=0, help="new run: see the fight this many decisions late, 4 is 222 ms")
    parser.add_argument("--notes", action="store_true", help="new run: keep notes on the opponent during a match")
    parser.add_argument("--memory", type=int, nargs="?", const=MEMORY, default=0, metavar="SIZE",
                        help="new run, with --notes: give the network a memory of its own that lasts a match")
    parser.add_argument("--ahead", action="store_true", help="new run, with --notes: look further ahead, and value the match")
    parser.add_argument("--reads", action="store_true",
                        help="new run, with --memory: extra reward for a right read that paid off, less for a wrong one punished")
    parser.add_argument("--rivals", nargs=2, type=pathlib.Path, metavar=("BOT", "YOU"),
                        help="other opponents: punishers, this bot, and this copy of a player (tools/learn_player.py)")
    parser.add_argument("--practice", action="store_true", help="practise throws and heat")
    parser.add_argument("--steady", action="store_true", help="with --practice: the bonus does not fade in this part of the run")
    parser.add_argument("--start", type=pathlib.Path, help="new run: begin with the network of this one")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    set_stretch(args.stretch)
    if args.zoning:
        os.environ["MB_ZONING"] = "1"           # before the copies' processes start
    if args.meter:
        os.environ["MB_METER"] = "1"
    if args.zoners:
        os.environ["MB_ZONERS"] = "1"

    rng = np.random.default_rng(args.seed + int(time.time()))
    args.folder.mkdir(parents=True, exist_ok=True)
    (args.folder / "stop").unlink(missing_ok=True)
    # The weights set in the Melty Bot window (bot/scoring.py); the game processes apply them too.
    if args.scoring:
        os.environ["MB_SCORING"] = str(args.scoring.resolve())     # the copies' processes use the same weights
    # The weights, and which of the extra scores this run turns on (Melty Bot's Bots page shows them)
    rules = {"reads": args.reads, "meter": args.meter, "zoning": args.zoning, "zoners": args.zoners, "danger": args.danger}
    (args.folder / "scoring-used.json").write_text(json.dumps({**scoring.apply(args.scoring), "rules": rules}, indent=1))
    if helpers.SWITCH.exists() and not args.alone:
        args.helpers = True
    if (args.folder / "overlap").exists():
        args.overlap = True         # the user, 2026-12-18 22:40: the copies keep playing while it learns (twin_chain adds no flag)

    latest = args.folder / "latest.pt"
    saved = torch.load(latest, weights_only=False) if latest.exists() else None
    options = ({"delay": saved.get("delay", 0), "notes": saved.get("notes", False), "ahead": saved.get("ahead", False),
                "reads": saved.get("reads", False)} if saved
               else {"delay": args.delay, "notes": args.notes, "ahead": args.ahead, "reads": args.reads})
    if saved and ((args.delay and args.delay != options["delay"]) or (args.notes and not options["notes"])
                  or (args.ahead and not options["ahead"]) or (args.reads and not options["reads"])):
        raise SystemExit(f"that run has {options}. Use a new folder with --start to change it.")
    inputs = fight.OBS + (fight.NOTES + fight.MORE + fight.TIMING + fight.SHOTS if options["notes"] else 0)
    earlier = torch.load(args.start / "latest.pt", weights_only=False) if args.start and not saved else None
    # The size of the network it carries on or starts from.
    has_memory = args.memory or (saved and "recall.weight" in saved["policy"]) or (earlier and "recall.weight" in earlier["policy"])
    if options["reads"] and not has_memory:
        raise SystemExit("--reads needs a network with a memory: add --memory")
    if args.memory and saved and "recall.weight" not in saved["policy"]:
        raise SystemExit("that run has no memory. Use a new folder with --start to give it one.")
    begin = None
    if earlier:
        begin = more_buttons(widen(earlier["policy"], inputs), NEW_BUTTON)
        begin = with_memory(begin, args.memory) if args.memory else begin
        begin = with_danger(begin) if args.danger else begin
    if saved and args.danger:
        saved["policy"] = with_danger(saved["policy"])
    policy = (Policy.like(saved["policy"] if saved else begin) if saved or earlier
              else Policy(inputs, reads_list=False, memory=args.memory, danger=args.danger))
    scale = Scale()
    global DEVICE
    DEVICE = torch.device(args.device)
    policy.to(DEVICE)
    optimizer = make_optimizer(policy, saved["optimizer"] if saved else None)
    progress, pool, scaling = {"updates": 0, "decisions": 0, "seconds": 0.0}, [], not args.start
    if saved:
        if saved["obs"] != fight.OBS:
            raise SystemExit("that run used different observations")
        policy.load_state_dict(saved["policy"])
        scale.mean, scale.square, scale.count = saved["scale"]
        progress, pool = saved["progress"], saved["pool"]
    else:
        if args.start:
            # Keep its input scale too. The network only makes sense with it.
            policy.load_state_dict(begin)
            pool = earlier["pool"]
            # What it learned before this folder: the log here counts from 0 (the window shows the sum).
            (args.folder / "before.txt").write_text(str(lineage(args.start) + earlier.get("progress", {}).get("decisions", 0)))
        torch.save(on_cpu(policy.state_dict()), args.folder / "untrained.pt")
    # start.pt, if there: the starting network without the trial odds on new moves.
    plain_start = args.folder / "start.pt"
    first = torch.load(plain_start if plain_start.exists() else args.folder / "untrained.pt")

    crew = Crew([int(p) for p in args.pids.split(",")][:args.games] if args.pids else copies(args.games), int(rng.integers(2 ** 31)), listed=policy.reads_list,
                run=args.folder, meter_chance=METER_CHANCE if args.practice else 0.0, **options)
    diary = pulse.Diary(args.folder, crew.matchups)
    crew.schedule, door = helpers.Schedule(args.folder), None
    if args.helpers:
        door = helpers.Door(crew, crew.schedule, {
            "seed": crew.seed, "options": crew.options, "weights": json.loads((args.folder / "scoring-used.json").read_text()),
            "env": {name: os.environ[name] for name in helpers.ENV if name in os.environ}})
        print(f"Helpers can join on port {helpers.PORT} at {', '.join(helpers.addresses()) or 'this PC'}", flush=True)
    for state in pool:
        crew.ask("pool", None, plain(state))
    if args.start or plain_start.exists():
        crew.ask("anchor", plain(first))
    if args.rivals:
        bot, you = (torch.load(path, weights_only=False) for path in args.rivals)
        crew.ask("rival", "bot", plain(bot["policy"]), None)
        crew.ask("rival", "you", plain(you["policy"]), you["character"])
    elif not saved and not args.start:
        print("no --rivals: the opponents of before 2026-12-17", flush=True)
    # Fixed networks to measure against, so a gain is not only against the anchor it trains with.
    compare = {path.stem: plain(torch.load(path)) for path in sorted(args.folder.glob("compare-*.pt"))}
    log = open(args.folder / "log.jsonl", "a", encoding="utf-8", buffering=1)
    write = lambda row: log.write(json.dumps(row) + "\n")
    began, recent = time.time(), []
    already = progress["seconds"]

    try:
        readings, best = judge.read(args.folder, crew.matchups)
    except SystemExit:
        crew.close()
        raise
    pressed = np.zeros(len(fight.BUTTONS))

    def check():
        """Fight every yardstick, keep the best version, and say whether to go on."""
        diary.say("testing", games=crew.matchups)
        started = time.time()
        now = plain(policy.state_dict())
        yardsticks = {"cpu": None, "start": plain(first), **compare}

        def measure():
            tables = crew.evaluate(now, yardsticks, CHECK_FIGHTS)
            return tables, {name: together([rows[name] for rows in tables.values()]) for name in yardsticks}

        def read(table):
            return judge.Reading(progress["seconds"] / 60, {name: judge.score(row["swings"]) for name, row in table.items()})

        tables, table = measure()
        reading, new_best = read(table), best is None
        if best is not None and judge.better(reading, best):
            # It may just have been lucky. Only a second, separate measurement makes it the best version.
            more, again = measure()
            new_best = judge.better(read(again), best)
            tables = {pair: {name: together([rows[name], more[pair][name]]) for name in rows} for pair, rows in tables.items()}
            table = {name: together([table[name], again[name]]) for name in table}
            reading = read(table)
        if new_best:
            part = args.folder / "best.part"
            torch.save({"policy": on_cpu(policy.state_dict()), "obs": fight.OBS, **options, **progress}, part)
            part.replace(args.folder / "best.pt")
        judge.add(args.folder, reading, new_best, crew.matchups)
        readings.append(reading)
        word, why = judge.verdict(readings)
        used = {fight.NAMES_OF_BUTTONS[i]: round(n / max(pressed.sum(), 1), 4) for i, n in enumerate(pressed)}
        short = lambda row: {key: value for key, value in row.items() if key != "swings"}
        write({"evaluation": {name: short(row) for name, row in table.items()}, "verdict": word, "why": why, "used": used,
               "by_matchup": {pair: {name: short(row) for name, row in rows.items()} for pair, rows in tables.items()},
               **progress})
        print(f"check at {reading.minutes:.0f} min: " + ", ".join(
            f"{name} won {row['won']}/{row['fights']} swing {reading.scores[name][0]:+.3f} "
            f"+-{judge.SURE * reading.scores[name][1]:.3f}" for name, row in table.items())
            + f" | new moves {pressed[fight.OLD_BUTTONS:].sum() / max(pressed.sum(), 1):.1%}"
            + (" | best so far" if new_best else "") + f" | {word}: {why} ({time.time() - started:.0f} s)", flush=True)
        pressed[:] = 0
        return word, reading if new_best else best

    word, checked = "go on", time.time()
    try:
        if not readings and not args.unjudged:
            word, best = check()
            checked = time.time()
        while (word == "go on" and time.time() - began < args.minutes * 60 and not (args.folder / "stop").exists()
               and not (args.decisions and progress["decisions"] >= args.decisions)):
            start = time.time()
            # More copies give more fights per update, with the same time spent waiting.
            def collect():
                if READS_FADE:
                    faded = round(max(0.0, 1 - progress["decisions"] / (READS_FADE * 1e6)), 2)
                    if faded != (crew.kinds["fade"] or (None, None))[1]:     # only when it changes
                        crew.ask("fade", faded)
                if args.rivals:
                    crew.ask("stage", 1.0 if args.start else min(1.0, (already + time.time() - began) / RAMP))
                crew.send("collect", plain(policy.state_dict()), max(HORIZON // args.games, 2048), args.practice,
                          fade((time.time() - began) / (args.minutes * 60), args.steady) if args.practice else 0.0)
            diary.weights(policy)
            diary.say("playing", games=crew.matchups)
            if not crew.waiting and crew.kept is None:
                collect()
            parts = crew.receive()
            data = {key: np.concatenate([part[0][key] for part in parts]) for key in parts[0][0]}
            results = [result for part in parts for result in part[1]]
            collected = time.time()
            ahead = args.decisions - progress["decisions"] - int(data["mask"].sum() if "mask" in data else len(data["adv"]))
            if (args.overlap and time.time() - began < args.minutes * 60 and not (args.folder / "stop").exists()
                    and not (args.decisions and ahead <= 0)):
                collect()               # with the weights before this update
            diary.say("learning", games=crew.matchups)
            diary.write(already + time.time() - began, [part[1] for part in parts], crew.got_names)
            if door:
                (args.folder / "helpers.json").write_text(json.dumps(crew.names[crew.local:]))
            warm = options["ahead"] and progress["updates"] < WARM_UP
            stats = warm_up(policy, data) if warm else update(policy, optimizer, data, args.entropy)
            if scaling and progress["updates"] < NORMALIZE_UPDATES:
                scale.add(data["obs"])
                scale.copy_to(policy)
            count = int(data["mask"].sum()) if "mask" in data else len(data["adv"])
            pressed += np.bincount(data["button"][data["mask"]] if "mask" in data else data["button"], minlength=len(pressed))
            progress["updates"] += 1
            progress["decisions"] += count
            progress["seconds"] = already + time.time() - began
            recent = (recent + results)[-200:]
            known = [row["won"] for row in recent if row["against"] != "self" and row["won"] is not None]
            row = {**progress, **stats, "rate": count / (time.time() - start),
                   "collect": collected - start, "fights": len(results),
                   "ko": np.mean([r["ko"] for r in recent]) if recent else None,
                   "length": np.mean([r["length"] for r in recent]) if recent else None,
                   "won_vs_others": np.mean(known) if known else None}
            if options["reads"]:
                right, wrong = (sum(r.get(key, 0) for r in results) for key in ("reads_right", "reads_wrong"))
                row.update({"reads_right": right / max(right + wrong, 1), "read_extra": sum(r.get("read_extra", 0) for r in results) / max(len(results), 1)})
            if METERING():
                total = lambda key: sum(r.get(key, 0) for r in results)
                spent, released = total("meter"), total("release")
                row.update({"meter_per_round": spent / max(len(results), 1), "meter_good": total("meter_good") / max(spent, 1),
                            "meter_bad": total("meter_bad") / max(spent, 1), "release_per_round": released / max(len(results), 1), "moon_per_round": total("moon") / max(len(results), 1),
                            "moon_hit": total("moon_bad") / max(total("moon"), 1),
                            "release_good": total("release_good") / max(released, 1), "release_bad": total("release_bad") / max(released, 1),
                            "meter_extra": total("meter_extra") / max(len(results), 1)})
            write({key: float(value) if isinstance(value, np.floating) else value for key, value in row.items()})
            if progress["updates"] % 10 == 0:
                print(" ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}"
                               for key, value in row.items()), flush=True)
            if progress["updates"] % POOL_EVERY == 0:
                state = on_cpu({key: value.clone() for key, value in policy.state_dict().items()})
                # When full, drop one at random but keep the newest, so old styles stay around.
                drop = int(rng.integers(len(pool) - 1)) if len(pool) >= POOL else None
                if drop is not None:
                    del pool[drop]
                pool.append(state)
                crew.ask("pool", drop, plain(state))
                save(args.folder, policy, optimizer, scale, progress, pool, options)
            if progress["updates"] % KEEP_EVERY == 0:
                torch.save(on_cpu(policy.state_dict()), args.folder / f"version-{progress['updates']:05d}.pt")
            if not args.unjudged and time.time() - checked >= CHECK_EVERY * 60:
                word, best = check()
                checked = time.time()
        if word == "go on" and not args.unjudged and not (args.folder / "stop").exists() and time.time() - checked > 5 * 60:
            word, best = check()            # time is up: judge the last stretch too
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        save(args.folder, policy, optimizer, scale, progress, pool, options)
        crew.close()
        log.close()
        diary.close()
    print("saved", progress, flush=True)
    if word != "go on":
        print(f"ended by itself ({word}). The best version is {args.folder / 'best.pt'}", flush=True)
        raise SystemExit(ENDED)


if __name__ == "__main__":
    main()
