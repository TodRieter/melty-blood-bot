"""Melty Bot: one window for everything. Play, watch two bots, train, and pick which bot plays which character.

    pyw -3.13 -m bot.hub                the window (desktop: "Melty Bot")
    py -3.13 -m bot.hub --no-window     only the program behind it, at http://127.0.0.1:8380

The page is bot/hub.html. It asks /state.json every two seconds; buttons send /act. The program ends by itself three minutes
after the last page closed. What runs (playing, training, the queue) goes on without it.
"""
import argparse
import http.server
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

from . import helpers, play, profiles, runner, scoring, trainer

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAGE = pathlib.Path(__file__).with_name("hub.html")
# The page as it was when this program started: a page newer than the program sends what the program does not know
# (2026-12-18: "Add to queue" failed all evening, the program from 05:45 and the page from 23:07).
PAGE_BYTES = PAGE.read_bytes()
CODE = [pathlib.Path(__file__).with_name(name) for name in ("hub.py", "hub.html", "trainer.py", "runner.py", "play.py")]
BEGAN = time.time()


def last_line(file):
    with open(file, "rb") as data:
        data.seek(0, 2)
        data.seek(max(0, data.tell() - 4096))
        lines = data.read().splitlines()
    return lines[-1].decode(errors="replace") if lines else ""


SCORED = {}


def scored_by(folder):
    """How a bot's training scored it, in words: its scoring-used.json, else what its log shows was on."""
    used, log = folder / "scoring-used.json", folder / "log.jsonl"
    stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in (used, log))
    if SCORED.get(folder.name, (None,))[0] == stamp:
        return SCORED[folder.name][1]
    weights = read_json(used, None) if used.exists() else None
    shown = last_line(log) if log.exists() else ""
    rules = (weights or {}).get("rules") or {"reads": '"reads_right"' in shown, "meter": '"meter_good"' in shown, "zoners": None}
    w = {row["name"]: row["default"] for row in scoring.table(pathlib.Path("no-such-file.json"))} | (weights or {})
    parts = [f"damage dealt {w['dealt']:g}, taken {w['taken']:g}; a win {w['ko_win']:g} by KO, {w['time_win']:g} on time"]
    if w.get("meter_value"):
        parts.append(f"a bar of meter worth {w['meter_value']:g}")
    if w.get("healing"):
        parts.append(f"healing {w['healing']:g}")
    if rules.get("reads"):
        parts.append(f"reads {w['reads']:g}" + (f" fading over {w['reads_fade']:g}M decisions" if w.get("reads_fade") else "")
                     + f", keeping them stuck {w['pressure']:g}")
    if rules.get("meter"):
        parts.append(f"meter and Forced Release {w['meter']:g}, hit while moon charging {w['moon']:g}")
    if rules.get("zoners"):
        parts.append(f"zoner practice {w['zoners']:g}")
    text = "; ".join(parts) + ("" if weights else " (trained before the Scoring card: the weights of then)")
    SCORED[folder.name] = (stamp, text)
    return text


def trial_results():
    """The newest scoring trials' family trees (bot/trials.py), newest first, with how far each member being trained is."""
    from . import trials
    out = []
    folders = sorted({f.parent for f in RUNS.glob("trial-*/family.json")} | {f.parent for f in RUNS.glob("trial-*/results.json")},
                     key=lambda f: max(x.stat().st_mtime for x in f.glob("*.json")), reverse=True)[:3]
    for folder in folders:
        try:
            family = trials.family_of(folder)
        except (OSError, ValueError):
            continue
        for member in family["members"]:
            part = RUNS / member.get("folder", "-")
            if member.get("folder") and part.exists():
                member["scoring"] = scored_by(part)
            if member.get("state") == "training" and (part / "train.out").exists():
                found = re.findall(rb"^updates .*?decisions (\d+)", open(part / "train.out", "rb").read()[-20000:], re.M)
                member["decisions"] = int(found[-1]) if found else 0
            member.pop("weights", None)
        top = trials.best(family)
        family.update(folder=folder.name, best=top["id"] if top else None)
        out.append(family)
    return out


def helping():
    """Other PCs: the switch, how to reach this PC, and who helps the trainings that run now."""
    on = helpers.SWITCH.exists()
    joined = []
    for file in RUNS.glob("*/helpers.json"):
        if time.time() - file.stat().st_mtime < 180:
            try:
                joined += json.loads(file.read_text())
            except (OSError, ValueError):
                pass
    return {"on": on, "key": helpers.key() if on else "", "addresses": helpers.addresses() if on else [], "joined": joined}


def updated(files=None, began=None):
    """Whether the app's code changed on disk after this program started: it has to be closed and opened again."""
    began = BEGAN if began is None else began
    return any(f.exists() and f.stat().st_mtime > began for f in (CODE if files is None else files))
PORT = 8380
IDLE = 180                      # seconds without a page before it ends
PLAY_OUT = RUNS / "play-out.txt"
CACHE = RUNS / "hub-cache.json"
CHARACTERS = {number: play.NAMES[number] for number in sorted(trainer.NUMBERS.values())}
NOT_BOTS = re.compile(r"(-start$|^view-window|^records$|^damage$)")
KINDS = {"cpu": "the game's CPU", "bot": "the current bot", "you": "the copy of you", "punisher": "the Punisher"}


def tail(file, lines=40, size=60000):
    """The last lines of a text file, read from its end only."""
    if not file.exists():
        return []
    with open(file, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - size))
        return f.read().decode("utf-8", "replace").splitlines()[-lines:]


def read_json(file, empty):
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty


class Bots:
    """What is known about every bot folder. Reading a network takes a moment, so that is kept in runs/hub-cache.json."""

    def __init__(self, runs=RUNS):
        self.runs, self.lock = runs, threading.Lock()
        self.cache = read_json(runs / CACHE.name, {})

    def network(self, file):
        """What the saved file says: does it fit, does it remember, how long was it trained."""
        key = f"{file.parent.name}/{file.name}"
        stamp = file.stat().st_mtime
        known = self.cache.get(key)
        if known and known["stamp"] == stamp and "decisions" in known:
            return known
        import torch
        from . import fight
        try:
            from .model import load
            saved = load(file, map_location="cpu", mmap=True)
        except Exception:
            saved = None
        if not isinstance(saved, dict):
            info = {"fits": False}
        else:
            state = saved.get("policy", saved)
            progress = saved.get("progress", {})
            info = {"fits": saved.get("obs") == fight.OBS, "memory": "recall.weight" in state,
                    "minutes": round(progress.get("seconds", saved.get("seconds", 0)) / 60, 1),
                    "decisions": int(progress.get("decisions", 0))}
        info["stamp"] = stamp
        with self.lock:
            self.cache[key] = info
            try:
                (self.runs / CACHE.name).write_text(json.dumps(self.cache))
            except OSError:
                pass
        return info

    def results(self, folder):
        """Win rates of its last training fights, against each kind of opponent that says something."""
        rows = []
        for line in tail(folder / "fights.jsonl", 1500, 400000):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        out = {}
        for kind, name in KINDS.items():
            won = [row["won"] for row in rows if row.get("against") == kind and row.get("won") is not None]
            if len(won) >= 20:
                out[kind] = {"name": name, "won": round(sum(won) / len(won), 3), "fights": len(won)}
        return out

    def all(self, training=()):
        names = read_json(self.runs / "bots.json", {})
        ratings = read_json(self.runs / "ratings.json", {})
        current = (self.runs / "current.txt").read_text().strip() if (self.runs / "current.txt").exists() else ""
        out = []
        for folder in sorted(self.runs.iterdir()):
            if not folder.is_dir() or NOT_BOTS.search(folder.name):
                continue
            file = next((folder / name for name in ("best.pt", "latest.pt") if (folder / name).exists()), None)
            if file is None:
                continue
            info = self.network(file)
            plays = [number for number in CHARACTERS if names.get(str(number), current) == folder.name]
            note = folder / "notes.txt"
            out.append({"folder": folder.name, "title": trainer.title(folder), "named": (folder / "title.txt").exists(),
                        "notes": note.read_text(encoding="utf-8") if note.exists() else "", "changed": file.stat().st_mtime,
                        "plays": plays, "training": folder.name in training, "results": self.results(folder),
                        "you": folder.name == "you", **{k: v for k, v in info.items() if k != "stamp"},
                        "rating": rating(ratings, folder.name, file.name == "best.pt"), "scoring": scored_by(folder)})
            if out[-1].get("decisions") is not None:
                out[-1]["decisions"] += before(folder.name)
        newest = sorted(out, key=lambda bot: -bot["changed"])[:4]
        for bot in out:
            bot["main"] = bool(bot["named"] or bot["plays"] or bot["training"] or bot["you"] or bot in newest)
        return out


def training_now(lines=None):
    """[{folder, title, done, minutes, by}] of every training that runs, whoever started it. Tests of bots count too."""
    lines = play.python_programs() if lines is None else lines
    out = []
    for pid, command in play.training(lines):
        if "-m bot.train" not in command:
            out.append({"pid": pid, "folder": None, "title": "Testing bots", "minutes": None, "done": None, "memory": False,
                        "rate": None, "by": "app" if runner.running(lines=lines) else "outside"})
            continue
        words = command.split("-m bot.train", 1)[1].split()
        folder = RUNS / pathlib.Path(words[0].strip('"')).name
        if any(seen["folder"] == folder.name for seen in out):
            continue                # a venv's python.exe launcher and the Python it starts: one training
        minutes = float(words[words.index("--minutes") + 1]) if "--minutes" in words else None
        last = next((json.loads(line) for line in reversed(tail(folder / "log.jsonl", 5)) if '"seconds"' in line), {})
        out.append({"pid": pid, "folder": folder.name, "title": trainer.title(folder), "minutes": minutes,
                    "done": round(last.get("seconds", 0) / 60, 1), "memory": "--memory" in words,
                    "rate": last.get("rate"), "decisions": before(folder.name) + last.get("decisions", 0) if last else None,
                    "by": "app" if runner.running(lines=lines) else "outside"})
    folder = checkpoint_testing(lines, RUNS)
    if folder and not out:
        out.append({"pid": None, "folder": folder, "title": f"Checkpoint testing: {trainer.title(RUNS / folder)}", "checkpoint": True,
                    "minutes": None, "done": None, "memory": False, "rate": None, "by": "outside"})
    return out


def before(folder):
    """Decisions a bot learned before its folder began (its log counts only this folder's): train.lineage."""
    from .train import lineage
    return lineage(RUNS / folder)


def rating(ratings, folder, best):
    """Its win rate against habits2 in percent, from runs/ratings.json (checkpoints of runs/twin_chain.py), or None.
    best.pt is its best measured checkpoint; otherwise the newest one measured counts."""
    found = []
    for key, (won, matches) in ratings.items():
        place = pathlib.PurePosixPath(key.replace("\\", "/"))
        if place.parent.name == folder and matches:
            at = re.search(r"at-([0-9.]+)m", place.name)
            found.append((float(at.group(1)) if at else 0.0, 100 * won / matches))
    if not found:
        return None
    return round(max(rate for _, rate in found) if best else max(found)[1], 1)


UNTIL_STOPPED = 7 * 24 * 60      # minutes: training "until I stop it"
CHECKPOINT_TOOLS = ("match_test.py", "probe.py", "-m bot.measure", "make_best")


def checkpoint_testing(lines, runs):
    """The folder runs/twin_chain.py trains, while it tests a checkpoint between stretches of learning (no bot.train then)."""
    commands = [line.strip().partition(" ")[2] for line in lines]
    if not any("twin_chain.py" in c for c in commands) or any("-m bot.train" in c for c in commands):
        return None
    if not any(tool in c for c in commands for tool in CHECKPOINT_TOOLS):
        return None
    try:
        return json.loads((runs / "twin-chain.json").read_text())["folder"]
    except (OSError, ValueError, KeyError):
        return None


def playing(lines=None):
    """The play program if it runs: {pid, watching, lines}."""
    for line in play.python_programs() if lines is None else lines:
        pid, _, command = line.strip().partition(" ")
        if "-m bot.play" in command and int(pid) != os.getpid():
            return {"pid": int(pid), "watching": "--watch" in command, "lines": tail(PLAY_OUT, 14)}
    return None


def start(*words, out=None):
    """A program of this folder, without a console window. It goes on when this one ends."""
    flags = trainer.HIDDEN | 0x00000200          # and in a group of its own: Ctrl+C here does not reach it
    if out and pathlib.Path(out).exists():
        pathlib.Path(out).replace(pathlib.Path(out).with_name(pathlib.Path(out).stem + "-before.txt"))   # what the last one said
    target = open(out, "w", encoding="utf-8") if out else subprocess.DEVNULL
    return subprocess.Popen([trainer.PYTHON, "-u", *map(str, words)], cwd=ROOT, stdout=target, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, creationflags=flags)


class Hub:
    def __init__(self, runs=RUNS):
        self.runs, self.bots, self.asked = runs, Bots(runs), time.time()
        self.profiles = runs / "profiles"
        self.listing, self.listed, self.training, self.lines, self.seen = [], 0.0, [], [], 0.0
        threading.Thread(target=self.refresh, daemon=True).start()

    def refresh(self):
        """The bot list is read in the background: the first time it takes a while."""
        while True:
            try:
                self.listing = self.bots.all({row["folder"] for row in self.training})
                self.listed = time.time()
            except Exception as problem:            # a file being written: next time
                print("bots:", problem, flush=True)
            time.sleep(10)

    def programs(self):
        """What runs, looked up at most every two seconds: asking Windows takes a moment."""
        if time.time() - self.seen > 2:
            self.lines, self.seen = play.python_programs(), time.time()
            self.training = training_now(self.lines)
        return self.lines

    def state(self):
        self.asked = time.time()
        lines = self.programs()
        names = read_json(self.runs / "bots.json", {})
        current = (self.runs / "current.txt").read_text().strip() if (self.runs / "current.txt").exists() else ""
        titles = {bot["folder"]: bot["title"] for bot in self.listing}
        return {"time": time.time(), "updated": updated(), "scoring": scoring.table(), "helpers": helping(), "trials": trial_results(), "training": self.training, "queue": runner.jobs(), "runner": bool(runner.running(lines=lines)),
                "log": tail(runner.LOG, 30), "copies": [{"pid": pid, "pair": [trainer.NAMES[trainer.same(a)], trainer.NAMES[trainer.same(b)]]}
                                                         for pid, a, b in trainer.listed()],
                "playing": playing(lines), "bots": self.listing, "listed": self.listed,
                "characters": [{"number": n, "name": name, "bot": names.get(str(n), current),
                                "title": titles.get(names.get(str(n), current), names.get(str(n), current))} for n, name in CHARACTERS.items()],
                "matchups": [[key, trainer.NAMES[key]] for key in trainer.NAMES], "settings": read_json(self.runs / "hub.json", {}),
                "profiles": profiles.listed(self.profiles), "default_profile": profiles.default_name()}

    # --- what the buttons do. Each returns a sentence for the page, or raises ValueError with what is wrong ---

    def do_step_aside(self):
        """A newer Melty Bot asks the program behind an old window to end, so it can take its place. Only when out of date."""
        if not updated():
            raise ValueError("This program is up to date.")
        threading.Timer(0.5, os._exit, (0,)).start()
        return "ending"

    def act(self, ask):
        do = ask.pop("do")
        handler = getattr(self, "do_" + do.replace("-", "_"), None)
        if handler is None:
            raise ValueError(f"unknown action {do}")
        return handler(**ask)

    def folder(self, name):
        if name is None:
            return None
        folder = self.runs / pathlib.Path(name).name
        if not folder.is_dir():
            raise ValueError(f"there is no bot {name}")
        return folder

    def remember(self, **values):
        file = self.runs / "hub.json"
        file.write_text(json.dumps({**read_json(file, {}), **values}, indent=1))

    def do_play(self, bot=None, level=None, adapt=True, view=False, training="play", fresh=True, profile=None):
        if playing():
            raise ValueError("A bot is playing already. Stop it first.")
        if not fresh:
            if not profile:
                raise ValueError("Pick a profile, or let the bot start each match with a fresh memory.")
            profiles.find(profile, self.profiles)
        words = ["-m", "bot.play", *([self.folder(bot)] if bot else []), *(["--level", int(level)] if level else []),
                 *([] if adapt else ["--no-adapt"]), *(["--view"] if view else []), "--while-training", training,
                 *([] if fresh else ["--profile", profile])]
        self.remember(play={"bot": bot, "level": level, "adapt": adapt, "view": view, "fresh": fresh, "profile": profile})
        start(*words, out=PLAY_OUT)
        return "Starting. The game opens if it is not open yet: then Versus, Vs CPU, you on player 1."

    def do_watch(self, one, two, level=None, view=True, training="play", fresh=True, profile=None):
        if playing():
            raise ValueError("A bot is playing already. Stop it first.")
        if not fresh:
            if not profile:
                raise ValueError("Pick a profile, or let the bots start each match with a fresh memory.")
            profiles.find(profile, self.profiles)
        words = ["-m", "bot.play", "--watch", "--player1", self.folder(one), "--player2", self.folder(two),
                 *(["--level", int(level)] if level else []), *(["--view"] if view else []), "--while-training", training,
                 *([] if fresh else ["--profile", profile])]
        self.remember(watch={"one": one, "two": two, "level": level, "view": view, "fresh": fresh, "profile": profile})
        start(*words, out=PLAY_OUT)
        return "Starting. In the game: Versus, Vs CPU, and pick both characters."

    def do_profile_create(self, name=""):
        ident = profiles.create(name, self.profiles)
        return {"id": ident, "text": f"Made the profile {profiles.info(ident, self.profiles)['name']}."}

    def do_profile_rename(self, id, name):
        name = " ".join(str(name).split())[:60]
        if not name:
            raise ValueError("The name is empty.")
        profiles.change(id, self.profiles, name=name)
        return f"Renamed to {name}."

    def do_profile_clear(self, id):
        if playing():
            raise ValueError("A bot is playing and may save into it. Stop it first.")
        profiles.clear(id, self.profiles)
        return "The bots forgot everything about this profile. It starts empty next match."

    def do_stop_play(self):
        found = playing()
        if not found:
            return "Nothing is playing."
        play.STOP.touch()

        def make_sure():
            if play.gone(found["pid"], 15) is False:
                play.end_program(found["pid"])
        threading.Thread(target=make_sure, daemon=True).start()
        return "Stopping. Player 2 goes back to the game's own CPU at the next match."

    def do_give(self, bot, character="all"):
        folder = self.folder(bot)
        play.choose(folder=folder)                  # says so if it does not fit
        file = self.runs / "bots.json"
        names = read_json(file, {})
        numbers = list(CHARACTERS) if character == "all" else [int(character)]
        names.update({str(n): folder.name for n in numbers})
        file.write_text(json.dumps(names))
        who = "every character" if character == "all" else CHARACTERS[int(character)]
        return f"From the next match on, {trainer.title(folder)} plays {who}."

    def do_rename(self, bot, title):
        title = " ".join(str(title).split())[:80]
        if not title:
            raise ValueError("The name is empty.")
        (self.folder(bot) / "title.txt").write_text(title, encoding="utf-8")
        self.listing = self.bots.all({row["folder"] for row in self.training})
        return f"Renamed to {title}."

    def do_note(self, bot, text):
        (self.folder(bot) / "notes.txt").write_text(str(text)[:4000], encoding="utf-8")
        self.listing = self.bots.all({row["folder"] for row in self.training})
        return "Note saved."

    def do_trial_add(self, pairs, start, variants, decisions=3, matches=100, gpu=True, reads=True, shots=True, generations=1,
                     population=None, folder=None):
        """A scoring trial (bot/trials.py) at the end of the queue."""
        from . import trials
        variants = [key for key in variants if key in trials.VARIANTS]
        pairs = [[one, two] for one, two in pairs if one in trainer.NAMES and two in trainer.NAMES]
        generations, population = int(generations), max(int(population or 0), len(variants))
        if not variants or population < 2:
            raise ValueError("Pick a way of scoring to start from, and a population of at least two.")
        if not 1 <= generations <= 50:
            raise ValueError("1 to 50 generations.")
        if not pairs or not start:
            raise ValueError("Pick the matchups and the bot to start from in the form above.")
        if len(pairs) * population > trainer.MOST:
            raise ValueError(f"Every member needs its own copy of each matchup: at most {trainer.MOST // population} "
                             f"matchups for a population of {population}.")
        play.choose(folder=self.folder(start))
        decisions, matches = float(decisions), int(matches)
        if not 0.5 <= decisions <= 20 or not 20 <= matches <= 400:
            raise ValueError("0.5 to 20 million decisions, 20 to 400 matches.")
        rows, folder = runner.jobs(), folder or time.strftime("trial-%m%d-%H%M%S")
        name = ("Scoring trial: " if generations == 1 else f"Scoring evolution, {generations} generations: ") + \
            " vs ".join(variants) + f", from {trainer.title(self.folder(start))}"
        rows.append({"id": folder, "folder": folder, "kind": "trial", "title": name, "pairs": pairs, "minutes": UNTIL_STOPPED,
                     "start": start, "memory": True, "rivals": True, "throws": False, "give": False, "gpu": bool(gpu),
                     "reads": bool(reads), "shots": bool(shots), "variants": variants, "decisions": int(decisions * 1e6),
                     "matches": matches, "generations": generations, "population": population, "state": "waiting",
                     "added": time.time(), "note": ""})
        runner.save(rows)
        if not runner.running():
            subprocess.Popen([trainer.PYTHON, "-m", "bot.runner"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, creationflags=trainer.HIDDEN | 0x00000200)
        return f"Added: {name}. It starts when no other training runs."

    def do_trial_evolve(self, folder, generations=6):
        """A finished trial goes on evolving from where it is (its family tree), with the same matchups and settings."""
        from . import trials
        family = trials.family_of(RUNS / folder)
        row = next((r for r in runner.jobs() if r.get("folder") == folder and r.get("kind") == "trial"), None)
        if family is None or row is None:
            raise ValueError("That trial has not finished a generation yet.")
        if runner.running() and any(r.get("folder") == folder and r.get("state") in ("running", "waiting") for r in runner.jobs()):
            raise ValueError("That trial is still running or waiting.")
        rows = [r for r in runner.jobs() if r.get("folder") != folder]
        runner.save(rows)
        size = len([m for m in family["members"] if m["gen"] == max(x["gen"] for x in family["members"])])
        return self.do_trial_add([list(p) for p in family["pairs"]], row["start"], row.get("variants", []),
                                 family["decisions"] / 1e6, row.get("matches", 100), row.get("gpu", True), row.get("reads", True),
                                 row.get("shots", True), max(int(generations), max(m["gen"] for m in family["members"]) + 1), size, folder)

    def do_queue_add(self, pairs, minutes, start="", memory=False, rivals=True, throws=False, title="", give=True, gpu=False,
                     reads=False, shots=False, until=False):
        memory = bool(memory or reads)          # read scoring needs a memory
        if until:                               # "until I stop it": Stop and save ends it; a week at most
            minutes = UNTIL_STOPPED
        pairs = [[one, two] for one, two in pairs if one in trainer.NAMES and two in trainer.NAMES]
        if not pairs:
            raise ValueError("Pick at least one matchup.")
        if len(pairs) > trainer.MOST:
            raise ValueError(f"At most {trainer.MOST} matchups at a time.")
        minutes = float(minutes)
        if not 5 <= minutes <= UNTIL_STOPPED and not until:
            raise ValueError("Minutes must be between 5 and 1440.")
        if start:
            play.choose(folder=self.folder(start))
        if rivals and not (self.runs / "you" / "latest.pt").exists():
            raise ValueError("The newer opponents need the copy of you (runs/you), and there is none.")
        rows = runner.jobs()
        stamp = time.strftime("%m%d-%H%M%S")
        folder = f"run-{stamp}"
        while (self.runs / folder).exists() or any(row["folder"] == folder for row in rows):
            folder += "x"
        name = title.strip() or (("New bot" if not start else f"{trainer.title(self.folder(start))}, trained more")
                                 + (" with memory" if memory else ""))
        rows.append({"id": folder, "folder": folder, "title": name, "pairs": pairs, "minutes": minutes, "start": start or "",
                     "memory": bool(memory), "rivals": bool(rivals), "throws": bool(throws and not memory and start), "give": bool(give),
                     "gpu": bool(gpu), "reads": bool(reads), "shots": bool(shots), "until": bool(until), "state": "waiting", "added": time.time(), "note": ""})
        runner.save(rows)
        self.remember(train={"pairs": pairs, "minutes": minutes, "start": start, "memory": memory, "rivals": rivals, "give": give,
                             "gpu": gpu, "reads": reads, "shots": shots})
        if not runner.running():
            subprocess.Popen([trainer.PYTHON, "-m", "bot.runner"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, creationflags=trainer.HIDDEN | 0x00000200)
        return f"Added: {name}. " + ("It starts after the training that runs now." if training_now() or len(
            [r for r in rows if r["state"] in ("waiting", "running")]) > 1 else "It starts now. Opening matchups takes the screen, about 2 minutes each.")

    def do_scoring(self, values):
        kept = scoring.save(values)
        return ("Saved. " if kept else "Back to the defaults. ") + "It counts from the next training that starts, and the next stretch of the checkpoint loop."

    def do_helpers(self, on):
        if on:
            helpers.key()
            helpers.SWITCH.write_text("on")
            return ("Other PCs can help the next training that starts here. Windows may ask once whether Python may use "
                    "the network: allow it on private networks.")
        helpers.SWITCH.unlink(missing_ok=True)
        return "Off from the next training that starts. Helpers of a training that runs now stay until it ends."

    def do_helper_setup(self):
        """The laptop's one-click setup: a file with this PC's address and key in it."""
        if not helpers.SWITCH.exists():
            raise ValueError("Let other PCs help first.")
        address = (helpers.addresses() or [""])[0]
        if not address:
            raise ValueError("This PC has no home network address right now.")
        url = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
        repo = url.rstrip("/").removesuffix(".git").split("github.com/")[-1]
        if repo.count("/") != 1:
            raise ValueError("This folder is not linked to its GitHub repository.")
        import base64, io, os, zipfile
        saves, packed = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot")) / "winsave", io.BytesIO()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for file in saves.rglob("*"):
                if file.is_file():
                    zip_file.write(file, file.relative_to(saves.parent))
        text = (ROOT / "tools" / "helper_setup.template.cmd").read_text().replace("{address}", address).replace(
            "{key}", helpers.key()).replace("{repo}", repo).replace("{winsave}", base64.b64encode(packed.getvalue()).decode())
        target = RUNS / "Melty Bot Helper Setup.cmd"
        target.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode())
        subprocess.Popen(["explorer", "/select,", str(target)])
        return ("Made Melty Bot Helper Setup.cmd (the folder is open). Copy it to the laptop, for example with a USB stick, "
                "and double-click it there. It holds the key: don't post it anywhere.")

    def do_scoring_reset(self):
        scoring.reset()
        return "Every weight is back to its default, from the next training that starts."

    def do_queue_remove(self, id):
        rows = runner.jobs()
        row = next((r for r in rows if r["id"] == id), None)
        if row is None:
            raise ValueError("That job is gone already.")
        if row["state"] == "running":
            runner.change(id, cancel=True)
            return "Stopping it. It saves what it learned first."
        runner.save([r for r in rows if r["id"] != id])
        return "Removed."

    def do_queue_move(self, id, by):
        rows = runner.jobs()
        waiting = [r for r in rows if r["state"] == "waiting"]
        at = next((i for i, r in enumerate(waiting) if r["id"] == id), None)
        if at is None:
            raise ValueError("Only waiting jobs can be moved.")
        to = max(0, min(len(waiting) - 1, at + int(by)))
        waiting.insert(to, waiting.pop(at))
        runner.save([r for r in rows if r["state"] != "waiting"] + waiting)
        return "Moved."

    def do_queue_clear(self):
        runner.save([r for r in runner.jobs() if r["state"] in ("waiting", "running")])
        return "Cleared the finished ones."

    def do_stop_training(self, folder):
        (self.folder(folder) / "stop").touch()
        return "Asked it to stop. It saves first, which can take a minute."

    def do_close_copies(self):
        if training_now() or runner.running():
            raise ValueError("Training is using them. Stop the training first.")
        said = []
        trainer.close_copies(said.append)
        return " ".join(said)

    def do_open(self, what, bot=None):
        flags = trainer.HIDDEN | 0x00000200
        pyw = str(pathlib.Path(trainer.PYTHON).with_name("pythonw.exe"))
        if what == "training":
            subprocess.Popen([pyw, "-m", "bot.progress_view"], cwd=ROOT, creationflags=flags)
            return "Opening the training window."
        if what == "networks":
            if not playing():
                raise ValueError("Nothing is playing. Start a match first.")
            subprocess.Popen([pyw, "-m", "bot.view", "--windows", "12", "--only-open"], cwd=ROOT, creationflags=flags)
            return "Opening a window for each bot."
        if what == "folder":
            subprocess.Popen(["explorer", str(self.folder(bot) if bot else self.runs)])
            return "Opened in Explorer."
        raise ValueError(f"cannot open {what}")


def serve(hub, port=PORT):
    class Page(http.server.BaseHTTPRequestHandler):
        def give(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/":
                self.give(PAGE_BYTES, "text/html; charset=utf-8")
            elif path == "/state.json":
                self.give(json.dumps(hub.state()).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            # Only from this page: a page elsewhere cannot send JSON here without asking first, and this checks it is JSON.
            if urllib.parse.urlparse(self.path).path != "/act" or self.headers.get("Content-Type") != "application/json":
                self.send_error(404)
                return
            try:
                ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                answer = {"ok": hub.act(ask)}
            except (ValueError, TypeError, KeyError) as problem:
                answer = {"problem": str(problem)}
            except SystemExit as problem:
                answer = {"problem": str(problem)}
            except Exception as problem:
                answer = {"problem": f"Something went wrong: {type(problem).__name__}: {problem}"}
            self.give(json.dumps(answer).encode())

        def log_message(self, *_):
            pass

    server = Server(("127.0.0.1", port), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def window(port=PORT):
    from .view import browser
    program = browser()
    url = f"http://127.0.0.1:{port}/"
    if program is None:
        import webbrowser
        webbrowser.open(url)
        return
    profile = RUNS / "view-window-hub"
    subprocess.Popen([str(program), f"--app={url}", f"--user-data-dir={profile}", "--window-size=1320,900", "--no-first-run",
                      "--no-default-browser-check", "--guest", "--disable-extensions", "--disable-sync"])


class Server(http.server.ThreadingHTTPServer):
    """Only one program may listen here. Windows otherwise lets a second one share the address, and the window
    would keep talking to an old program (2026-12-19: three were listening at once)."""
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def replace_old(port):
    """The program behind the window runs older code than these files: ask it to end, and wait until it has."""
    import urllib.request
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/state.json", timeout=10) as answer:
            if not json.loads(answer.read()).get("updated"):
                return False
        request = urllib.request.Request(base + "/act", json.dumps({"do": "step_aside"}).encode(),
                                         {"Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=10).read()
    except (OSError, ValueError):
        return False
    for _ in range(40):
        time.sleep(0.5)
        try:
            Server(("127.0.0.1", port), http.server.BaseHTTPRequestHandler).server_close()
            return True
        except OSError:
            pass
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    for attempt in (1, 2):
        try:
            server = Server(("127.0.0.1", args.port), http.server.BaseHTTPRequestHandler)
            server.server_close()               # free: this one is the program behind the window
            hub = Hub()
            serve(hub, args.port)
            break
        except OSError:                         # it runs already: only the window, unless it runs older code
            if attempt == 1 and replace_old(args.port):
                continue
            if not args.no_window:
                window(args.port)
            return
    if not args.no_window:
        window(args.port)
    while time.time() - hub.asked < IDLE:
        time.sleep(5)


if __name__ == "__main__":
    main()
