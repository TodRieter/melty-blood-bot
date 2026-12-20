"""Scoring trials (2026-12-20): several ways of scoring, side by side.

Every variant goes on from the same bot, on the same matchups (a copy of each for each variant), for the same number of
decisions, at the same time. Then every variant and the bot they started from play the same matches against the same
fixed opponents (tools/match_test.py). They are judged by those wins, never by their own scores.

Queued like a training (bot/runner.py, a row with "kind": "trial"); Melty Bot's Train page adds them.
"""
import json
import pathlib
import re
import subprocess
import time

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


def weights(key, card=None):
    """The Scoring card's weights with the variant's own on top (as runs/scoring.json)."""
    mine = {row["name"]: {"value": row["value"], "on": row["on"]} for row in scoring.table(card)}
    return {**mine, **VARIANTS[key][1]}


def read_results(lines):
    """{network: {opponent: [won share, plus or minus, matches]}} from match_test's lines."""
    out = {}
    for line in lines:
        found = WON.match(line)
        if found:
            name, against, won, plus, count = found.groups()
            out.setdefault(name, {})[against] = [float(won) / 100, float(plus) / 100, int(count)]
    return out


class Trial(Job):
    def __init__(self, pairs, variants=("today", "meter_value"), decisions=3_000_000, matches=100, **job):
        job.update(minutes=7 * 24 * 60, give=False, throws=False)
        super().__init__(pairs, **job)
        self.variants, self.decisions, self.matches = [key for key in variants if key in VARIANTS], int(decisions), int(matches)
        self.wanted = [tuple(p) for p in pairs]
        self.pairs = self.wanted * len(self.variants)          # a copy of every matchup for every variant
        self.programs = []

    def stop(self):
        self.stopping = True
        for key in self.variants:
            folder = self.part(key)
            if folder.exists():
                (folder / "stop").touch()
        if self.program and self.program.poll() is None and "match_test" in " ".join(map(str, self.program.args)):
            self.program.kill()

    def part(self, key):
        return self.runs / f"{self.folder.name}-{key}"

    def train_all(self, teams):
        words = ["--minutes", self.minutes, "--unjudged", "--notes", "--alone", "--decisions", self.decisions,
                 "--start", f"runs/{self.folder.name}-start", *(["--memory"] if self.memory else []),
                 *(["--rivals", *self.rival_files] if self.with_rivals else []), *(["--reads"] if self.reads else []),
                 *(["--zoning"] if self.shots else []), *(["--danger"] if self.shots and self.memory else []),
                 *(["--device", "cuda"] if self.gpu else [])]
        for key, pids in zip(self.variants, teams):
            folder = self.part(key)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "title.txt").write_text(f"Trial {self.folder.name}: {VARIANTS[key][0]}", encoding="utf-8")
            (folder / "scoring.json").write_text(json.dumps(weights(key), indent=1))
            out = open(folder / "train.out", "w", encoding="utf-8")
            command = [GPU_PYTHON if self.gpu else PYTHON, "-u", "-m", "bot.train", f"runs/{folder.name}", "--games", len(pids),
                       "--pids", ",".join(map(str, pids)), *words, "--scoring", folder / "scoring.json", *VARIANTS[key][2]]
            self.programs.append(subprocess.Popen(list(map(str, command)), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, creationflags=HIDDEN))
        self.say(f"Training {len(self.variants)} ways of scoring side by side, {self.decisions / 1e6:g} million decisions each.")
        shown = time.time()
        while any(program.poll() is None for program in self.programs):
            time.sleep(10)
            if time.time() - shown > 600:
                shown = time.time()
                self.say("  " + ", ".join(f"{key} {self.done(key) / 1e6:.2f}M" for key in self.variants))
        if self.stopping:
            raise Stopped
        failed = [key for key, program in zip(self.variants, self.programs) if program.returncode]
        if failed:
            raise RuntimeError(f"the training of {', '.join(failed)} failed: see runs/{self.part(failed[0]).name}/train.out")

    def done(self, key):
        lines = [line for line in (self.part(key) / "train.out").read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.startswith("updates")] if (self.part(key) / "train.out").exists() else []
        found = re.search(r"decisions (\d+)", lines[-1]) if lines else None
        return int(found[1]) if found else 0

    def judge(self, pids):
        networks = [self.part(key) / "latest.pt" for key in self.variants] + [self.runs / f"{self.folder.name}-start" / "latest.pt"]
        opponents = [self.runs / name / "latest.pt" for name in OPPONENTS if (self.runs / name / "latest.pt").exists()]
        self.say(f"Judging: each plays {self.matches} matches against {', '.join(o.parent.name for o in opponents)}.")
        lines = []
        for against in opponents:
            lines += list(self.lines("tools/match_test.py", *networks, "--against", against, "--matches", self.matches,
                                     "--pids", ",".join(map(str, pids))))
            if self.stopping:
                raise Stopped
        found = read_results(lines)
        names = {self.part(key).name: key for key in self.variants} | {f"{self.folder.name}-start": "start"}
        results = {"variants": {key: VARIANTS[key][0] for key in self.variants} | {"start": "The bot they started from"},
                   "decisions": self.decisions, "pairs": self.wanted, "ended": time.time(),
                   "won": {names[name]: rows for name, rows in found.items() if name in names}}
        (self.folder / "results.json").write_text(json.dumps(results, indent=1))
        for key, rows in results["won"].items():
            self.say(f"  {key}: " + ", ".join(f"vs {o} {w:.0%} (+-{p:.0%})" for o, (w, p, _) in rows.items()))
        return results

    def run(self):
        from .trainer import others
        if others():
            self.say("Another training is running already. Stop it first, or wait until it is done.")
            return
        try:
            if not self.start_from:
                raise RuntimeError("a trial needs a bot to start from")
            have = self.open_copies()
            teams = groups(have, self.wanted, len(self.variants))
            if not teams[0]:
                raise RuntimeError("no matchup could be opened for every variant")
            self.folder.mkdir(parents=True)
            (self.folder / "trial.json").write_text(json.dumps({"variants": self.variants, "pairs": self.wanted,
                                                                "decisions": self.decisions, "teams": teams}, indent=1))
            self.keep_muted()
            self.prepare()
            self.train_all(teams)
            self.judge([pid for team in teams for pid in team])
            self.say("Trial done. Melty Bot's Train page shows the results.")
            return True
        except Stopped:
            self.say("Trial stopped. What each variant learned is in its folder.")
        except (Exception, SystemExit) as problem:
            self.say(f"The trial stopped because of a problem:\n{problem}")
        finally:
            for program in self.programs:
                if program.poll() is None:
                    program.wait()
            if self.folder.exists():
                (self.folder / "muted.log.stop").touch()
