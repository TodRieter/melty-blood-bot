"""Scoring trials (2026-12-20): several ways of scoring, side by side, and evolving them.

Every variant goes on from the same bot, on the same matchups (a copy of each for each variant), for the same number of
decisions, at the same time. Then every variant and the bot they started from play the same matches against the same
fixed opponents (tools/match_test.py). They are judged by those wins, never by their own scores.

With more than one generation the scoring evolves (asked for by the user): after each judging the better half are kept and go
on training, and each of the others is replaced by a child of a kept one, with one or two weights changed, going on from its
parent's network. <trial>/family.json holds the family tree; Melty Bot's Train page draws it.

Queued like a training (bot/runner.py, a row with "kind": "trial"); Melty Bot's Train page adds them.
"""
import json
import math
import shutil
import pathlib
import re
import subprocess
import time

import numpy as np

from . import scoring
from .trainer import GPU_PYTHON, HIDDEN, PYTHON, ROOT, Job, Stopped, same

# key: (title, weights over the Scoring card's, extra training flags)
VARIANTS = {
    "today": ("Today's scoring: the Scoring card, with the meter, Forced Release and moon charge rules", {}, ["--meter"]),
    "meter_value": ("Meter value: position = health lead + 0.15 x meter lead, healing counts, reads bonus fades over 20M",
                    {"meter_value": {"value": 0.15, "on": True}, "healing": {"value": 1.0, "on": True},
                     "reads_fade": {"value": 20.0, "on": True}, "meter": {"value": 0.25, "on": False},
                     "moon": {"value": 0.5, "on": False}}, []),
}
OPPONENTS = ("habits2", "zoner", "you")      # fixed yardsticks, if there
WON = re.compile(r"^(\S+) vs (\S+): matches won ([\d.]+)% \+-([\d.]+)% of (\d+)")


def groups(copies, pairs, count):
    """[[pid, ...] for each variant]: each gets one copy of every pair that all of them can have."""
    free, out = list(copies), [[] for _ in range(count)]
    for pair in pairs:
        found = [row for row in free if (same(row[1]), same(row[2])) == tuple(map(same, pair))][:count]
        if len(found) < count:
            continue                    # not for one, so for none: the same matchups for every variant
        for at, row in enumerate(found):
            free.remove(row)
            out[at].append(row[0])
    return out


GENES = ("meter_value", "healing", "reads", "reads_fade", "pressure", "meter", "moon")     # what evolution may change
LETTERS = "abcdefghijklmnop"


RUNS = ROOT / "runs"


def known(key, runs=None):
    """A way of scoring a trial can start from: one of VARIANTS, or "from:<folder>[+<folder>...]", the weights earlier
    trial members trained with (2026-12-21, asked for: rerun two children of an evolution), several of them together."""
    if key in VARIANTS:
        return True
    return key.startswith("from:") and all((((runs or RUNS) / name) / "scoring.json").exists() for name in key[5:].split("+"))


def changes(folder, card=None):
    """What a member's weights changed from the Scoring card's: {name: {"value", "on"}}."""
    mine = {row["name"]: {"value": row["value"], "on": row["on"]} for row in scoring.table(card)}
    used = json.loads((folder / "scoring.json").read_text())
    return {name: row for name, row in used.items() if mine.get(name) != row}


def title(key, runs=None, card=None):
    if key in VARIANTS:
        return VARIANTS[key][0]
    names = {name: scoring.WEIGHTS[scoring.NAMES.index(name)][2].lower() for name in scoring.NAMES}
    parts = [", ".join(f"{names[n]} {r['value'] if r['on'] else 0:g}" for n, r in changes((runs or RUNS) / folder, card).items())
             or "the Scoring card" for folder in key[5:].split("+")]
    return "Like " + " + ".join(key[5:].split("+")) + ": " + "; ".join(parts)


def weights(key, card=None, runs=None):
    """The Scoring card's weights with the variant's own on top (as runs/scoring.json)."""
    mine = {row["name"]: {"value": row["value"], "on": row["on"]} for row in scoring.table(card)}
    if key in VARIANTS:
        return {**mine, **VARIANTS[key][1]}
    for folder in key[5:].split("+"):
        mine.update(changes((runs or RUNS) / folder, card))
    return mine


def read_results(lines):
    """{network: {opponent: [won share, plus or minus, matches]}} from match_test's lines."""
    out = {}
    for line in lines:
        found = WON.match(line)
        if found:
            name, against, won, plus, count = found.groups()
            out.setdefault(name, {})[against] = [float(won) / 100, float(plus) / 100, int(count)]
    return out


def mutate(full, rng):
    """A child's weights: one or two GENES changed by up to about a third, switched on, or now and then off.
    Returns (weights, what changed in words)."""
    child = {name: dict(row) for name, row in full.items()}
    words = []
    for name in rng.choice(GENES, size=int(rng.integers(1, 3)), replace=False):
        name = str(name)
        _, _, label, _, _, default, most, _ = scoring.WEIGHTS[scoring.NAMES.index(name)]
        row = child.setdefault(name, {"value": default, "on": True})
        old = row["value"] if row["on"] else 0.0
        if not old:
            new = round(default or most * 0.15, 3)                 # switched on
        elif rng.random() < 0.1:
            new = 0.0                                              # switched off
        else:
            new = round(min(most, old * math.exp(rng.normal(0, 0.3))), 3)
        child[name] = {"value": new or row["value"], "on": bool(new)}
        words.append(f"{label.lower()} {old:g} to {new:g}")
    return child, ", ".join(words)


def mean(rows):
    return sum(row[0] for row in rows.values()) / len(rows) if rows else 0.0


def breed(family, rng):
    """The next generation: the better half of the last one kept, the rest children of the kept ones."""
    gen = max(m["gen"] for m in family["members"])
    last = [m for m in family["members"] if m["gen"] == gen]
    kept = sorted(last, key=lambda m: -m["mean"])[:max(1, len(last) // 2)]
    for member in last:
        member["kept"] = member in kept
    new = [{"id": f"{gen + 1}{LETTERS[at]}", "gen": gen + 1, "parent": m["id"], "change": "kept, trains on", "weights": m["weights"],
            "from": m["folder"]} for at, m in enumerate(kept)]
    while len(new) < len(last):
        parent = kept[(len(new) - len(kept)) % len(kept)]
        child, words = mutate(parent["weights"], rng)
        new.append({"id": f"{gen + 1}{LETTERS[len(new)]}", "gen": gen + 1, "parent": parent["id"], "change": words,
                    "weights": child, "from": parent["folder"]})
    family["members"] += new
    return new


def best(family):
    judged = [m for m in family["members"] if "mean" in m]
    return max(judged, key=lambda m: m["mean"]) if judged else None


def family_of(folder):
    """A trial's family tree: its family.json, or one made from a plain trial's results.json (generation 1)."""
    if (folder / "family.json").exists():
        return json.loads((folder / "family.json").read_text())
    if not (folder / "results.json").exists():
        return None
    results, members = json.loads((folder / "results.json").read_text()), []
    for key in [k for k in results["variants"] if k != "start"]:
        part = folder.with_name(f"{folder.name}-{key}")
        rows = results["won"].get(key, {})
        members.append({"id": f"1{LETTERS[len(members)]}", "gen": 1, "parent": None, "change": results["variants"][key],
                        "variant": key, "weights": json.loads((part / "scoring.json").read_text()) if (part / "scoring.json").exists() else {},
                        "from": f"{folder.name}-start", "folder": part.name, "won": rows, "mean": mean(rows), "state": "judged"})
    return {"trial": folder.name, "pairs": results["pairs"], "decisions": results["decisions"], "members": members,
            "start": results["won"].get("start", {}), "generations": 1}


class Trial(Job):
    def __init__(self, pairs, variants=("today", "meter_value"), decisions=3_000_000, matches=100, generations=1, population=None,
                 **job):
        job.update(minutes=7 * 24 * 60, give=False, throws=False)
        super().__init__(pairs, **job)
        self.variants, self.decisions, self.matches = [key for key in variants if known(key, self.runs)], int(decisions), int(matches)
        self.generations, self.wanted = int(generations), [tuple(p) for p in pairs]
        family = family_of(self.folder)
        if family:
            self.size = len([m for m in family["members"] if m["gen"] == max(x["gen"] for x in family["members"])])
        else:
            self.size = max(int(population or 0), len(self.variants))
        self.pairs = self.wanted * self.size             # a copy of every matchup for every member
        self.programs, self.current, self.rng = [], [], np.random.default_rng()

    def stop(self):
        self.stopping = True
        for member in self.current:
            folder = self.runs / member["folder"]
            if folder.exists():
                (folder / "stop").touch()
        if self.program and self.program.poll() is None and "match_test" in " ".join(map(str, self.program.args)):
            self.program.kill()

    def save(self, family):
        (self.folder / "family.json").write_text(json.dumps(family, indent=1))

    def first(self):
        """Generation 1: the chosen ways of scoring, and children of them to fill the population."""
        members = [{"id": f"1{LETTERS[at]}", "gen": 1, "parent": None, "change": title(key, self.runs), "variant": key,
                    "weights": weights(key, runs=self.runs), "from": f"{self.folder.name}-start"} for at, key in enumerate(self.variants)]
        while len(members) < self.size:
            parent = members[len(members) % len(self.variants)]
            child, words = mutate(parent["weights"], self.rng)
            members.append({"id": f"1{LETTERS[len(members)]}", "gen": 1, "parent": parent["id"], "change": words,
                            "weights": child, "from": f"{self.folder.name}-start"})
        return {"trial": self.folder.name, "start_from": self.start_from, "pairs": self.wanted, "decisions": self.decisions,
                "matches": self.matches, "generations": self.generations, "members": members, "start": {}}

    def train_all(self, members, teams, family):
        words = ["--minutes", self.minutes, "--unjudged", "--notes", "--alone", "--decisions", self.decisions, "--meter",
                 *(["--memory"] if self.memory else []), *(["--rivals", *self.rival_files] if self.with_rivals else []),
                 *(["--reads"] if self.reads else []), *(["--zoning"] if self.shots else []),
                 *(["--danger"] if self.shots and self.memory else []), *(["--device", "cuda"] if self.gpu else [])]
        self.programs = []
        for member, pids in zip(members, teams):
            member["folder"] = f"{self.folder.name}-{member['id']}"
            folder = self.runs / member["folder"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "title.txt").write_text(f"Trial {self.folder.name}, generation {member['gen']}, {member['id']}: "
                                              f"{member['change']}", encoding="utf-8")
            (folder / "scoring.json").write_text(json.dumps(member["weights"], indent=1))
            member["state"] = "training"
            out = open(folder / "train.out", "w", encoding="utf-8")
            command = [GPU_PYTHON if self.gpu else PYTHON, "-u", "-m", "bot.train", f"runs/{folder.name}", "--games", len(pids),
                       "--pids", ",".join(map(str, pids)), "--start", f"runs/{member['from']}", *words,
                       "--scoring", folder / "scoring.json"]
            self.programs.append(subprocess.Popen(list(map(str, command)), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, creationflags=HIDDEN))
        self.save(family)
        self.say(f"Generation {members[0]['gen']}: training {len(members)} ways of scoring side by side, "
                 f"{self.decisions / 1e6:g} million decisions each.")
        shown = time.time()
        while any(program.poll() is None for program in self.programs):
            time.sleep(10)
            if time.time() - shown > 600:
                shown = time.time()
                self.say("  " + ", ".join(f"{m['id']} {self.done(m) / 1e6:.2f}M" for m in members))
        if self.stopping:
            raise Stopped
        failed = [m["id"] for m, program in zip(members, self.programs) if program.returncode]
        if failed:
            raise RuntimeError(f"the training of {', '.join(failed)} failed: see runs/{self.folder.name}-{failed[0]}/train.out")
        for member in members:
            member["state"] = "trained"
        self.save(family)

    def done(self, member):
        out = self.runs / member["folder"] / "train.out"
        lines = [line for line in out.read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.startswith("updates")] if out.exists() else []
        found = re.search(r"decisions (\d+)", lines[-1]) if lines else None
        return int(found[1]) if found else 0

    def judge(self, members, pids, family):
        networks = [self.runs / m["folder"] / "latest.pt" for m in members]
        if not family["start"]:
            networks.append(self.runs / f"{self.folder.name}-start" / "latest.pt")      # the yardstick, once
        opponents = [self.runs / name / "latest.pt" for name in OPPONENTS if (self.runs / name / "latest.pt").exists()]
        self.say(f"Judging generation {members[0]['gen']}: each plays {self.matches} matches against "
                 f"{', '.join(o.parent.name for o in opponents)}.")
        for member in members:
            member["state"] = "judging"
        self.save(family)
        lines = []
        for against in opponents:
            lines += list(self.lines("tools/match_test.py", *networks, "--against", against, "--matches", self.matches,
                                     "--pids", ",".join(map(str, pids))))
            if self.stopping:
                raise Stopped
        found = read_results(lines)
        for member in members:
            member.update(won=found.get(member["folder"], {}), state="judged")
            member["mean"] = mean(member["won"])
            self.say(f"  {member['id']} ({member['change']}): {member['mean']:.0%} on average, "
                     + ", ".join(f"vs {o} {w:.0%} (+-{p:.0%})" for o, (w, p, _) in member["won"].items()))
        if not family["start"]:
            family["start"] = found.get(f"{self.folder.name}-start", {})
        top = best(family)
        family["best"] = top["id"]
        self.save(family)
        self.say(f"Best so far: {top['id']}, {top['mean']:.0%} on average.")

    def run(self):
        from .trainer import others
        if others():
            self.say("Another training is running already. Stop it first, or wait until it is done.")
            return
        try:
            if not self.start_from:
                raise RuntimeError("a trial needs a bot to start from")
            have = self.open_copies()
            teams = groups(have, self.wanted, self.size)
            if not teams[0]:
                raise RuntimeError("no matchup could be opened for every member")
            family = family_of(self.folder)
            self.folder.mkdir(parents=True, exist_ok=True)
            self.keep_muted()
            shutil.rmtree(self.folder.with_name(self.folder.name + "-start"), ignore_errors=True)     # made again, the same
            self.prepare()
            if family is None:
                family = self.first()
            family.update(generations=self.generations, start_from=self.start_from, decisions=self.decisions,
                          matches=self.matches, pairs=self.wanted)
            (self.folder / "trial.json").write_text(json.dumps({"variants": self.variants, "pairs": self.wanted,
                                                                "decisions": self.decisions, "teams": teams}, indent=1))
            pids = [pid for team in teams for pid in team]
            while True:
                gen = max(m["gen"] for m in family["members"])
                members = [m for m in family["members"] if m["gen"] == gen]
                self.current = members
                if any(m.get("state") != "judged" for m in members):
                    if any(m.get("state") not in ("trained", "judging") for m in members):
                        self.train_all(members, teams, family)
                    self.judge(members, pids, family)
                if gen >= self.generations or self.stopping:
                    break
                breed(family, self.rng)
                self.save(family)
            top = best(family)
            self.say(f"Trial done after {gen} generation{'s' * (gen > 1)}. Best: {top['id']} ({top['change']}), "
                     f"{top['mean']:.0%} on average. Melty Bot's Train page shows the family tree.")
            return True
        except Stopped:
            self.say("Trial stopped. What each member learned is in its folder; the family tree is saved.")
        except (Exception, SystemExit) as problem:
            self.say(f"The trial stopped because of a problem:\n{problem}")
        finally:
            for program in self.programs:
                if program.poll() is None:
                    program.wait()
            if self.folder.exists():
                (self.folder / "muted.log.stop").touch()
