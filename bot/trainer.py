"""Start training yourself: pick matchups, click Start. Desktop: "Train Melty bots".

    py -3.13 -m bot.trainer                                                 the window
    py -3.13 -m bot.trainer --go saber-aoko mash-aoko --minutes 90 [--idle 60]     the same without a window

It opens the matchups that are not open yet (each takes the screen for about 2 minutes), trains, tests the result, and
gives it only to the characters that clearly got better. Settings and the network to go on from: runs/trainer.json.
"""
import argparse
import ctypes
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time

from . import play, progress

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
NUMBERS = {"aoko": 15, "akiha": 2, "arcueid": 0, "ciel": 11, "count": 22, "mash": 20, "neco": 19,
           "pciel": 16, "saber": 12}
NAMES = {"aoko": "Aoko", "akiha": "Akiha", "arcueid": "Arcueid", "ciel": "Ciel", "count": "The Count", "mash": "Mash",
         "neco": "Neco-Arc", "pciel": "Powered Ciel", "saber": "Saber"}
MOST = 8                        # matchups at a time
TEST_FIGHTS = 100               # a matchup, against each opponent
# Not pythonw.exe, which the desktop shortcut runs: bot.play looks for training under this name.
PYTHON = str(pathlib.Path(sys.executable).with_name("python.exe"))
GPU_PYTHON = str(pathlib.Path(__file__).resolve().parents[1] / ".venv-gpu" / "Scripts" / "python.exe")   # AMD's torch for ROCm
HIDDEN = 0x08000000             # no console window


def settings(runs=RUNS):
    file = runs / "trainer.json"
    return json.loads(file.read_text()) if file.exists() else {}


def remember(runs=RUNS, **values):
    (runs / "trainer.json").write_text(json.dumps({**settings(runs), **values}, indent=1))


def same(name):
    return "akiha" if name == "r0c2" else name


def listed(file=None, alive=play.alive):
    """[(process id, player 1, player 2)] of the training copies that are still open."""
    file = file or play.COPIES.with_name("matchups.txt")
    rows = [line.split() for line in file.read_text().splitlines() if line.strip()] if file.exists() else []
    return [(int(pid), one, two) for pid, one, two in rows if alive(int(pid))]


def match(pairs, copies):
    """(open copies to use for these pairs, pairs still to open)"""
    free, have, missing = list(copies), [], []
    for pair in pairs:
        found = next((row for row in free if (same(row[1]), same(row[2])) == tuple(map(same, pair))), None)
        if found:
            free.remove(found)
            have.append(found)
        else:
            missing.append(tuple(pair))
    return have, missing


def decide(rivals, against, cpu, cpu_before):
    """{character: does it get the new network?} rivals: {character: what it plays with now}.
    against: {rival: {"saber (#12) vs aoko (#15)": [mean swing, standard error, won, fights]}}."""
    noise = progress.SURE * (cpu[1] ** 2 + cpu_before[1] ** 2) ** 0.5
    if cpu[0] < cpu_before[0] - noise:
        return {character: False for character in rivals}
    out = {}
    for character, rival in rivals.items():
        rows = [row for pair, row in against[rival].items() if f"(#{character})" in pair]
        mean = sum(row[0] for row in rows) / len(rows)
        error = sum(row[1] ** 2 for row in rows) ** 0.5 / len(rows)
        out[character] = mean > progress.SURE * error
    return out


def others(lines=None):
    """Training that this program did not start, also while it opens matchups or prepares."""
    lines = play.python_programs() if lines is None else lines
    found = play.training(lines)
    for line in lines:
        pid, _, command = line.strip().partition(" ")
        if any(name in command for name in ("bot.trainer --go", "open_when_away.py", "drill.py")):
            found.append((int(pid), command))
    return [(pid, command) for pid, command in found if pid != os.getpid()]


class Stopped(Exception):
    pass


class Job:
    """One training, from opening the matchups to the test."""

    def __init__(self, pairs, minutes, throws=True, idle=0, say=print, runs=RUNS, start=None, memory=False, rivals=False,
                 title=None, give=True, folder=None, gpu=False, reads=False, shots=False):
        """start: the bot folder to go on from, "" for a new bot from nothing, None for the one in runs/trainer.json.
        memory: give it a memory of its own. rivals: the newer opponents (the Punisher, the current bot, the copy of you).
        give: hand it to the characters that clearly got better."""
        self.pairs, self.minutes, self.throws, self.idle = [tuple(p) for p in pairs], minutes, throws, idle
        self.say, self.runs, self.stopping = say, runs, False
        self.start_from, self.memory, self.with_rivals, self.title, self.give = start, memory, rivals, title, give
        self.folder = runs / (folder or time.strftime("run-%m%d-%H%M%S"))
        self.program, self.rivals = None, {}
        # 2026-12-18: learn on the graphics card; read scoring (needs a memory); see shots: long-range practice, and with a
        # memory the side task of foreseeing an attack (the shots inputs themselves come with every new run)
        self.gpu, self.reads, self.shots = gpu, reads, shots
        self.memory = memory or reads

    def stop(self):
        """Ends opening after the matchup in hand, and training after saving. A test that runs is dropped."""
        self.stopping = True
        (self.folder / "stop").touch() if self.folder.exists() else None
        if self.program and "bot.measure" in self.program.args:
            self.program.kill()

    def start(self, *words, python=None, **more):
        self.program = subprocess.Popen([python or PYTHON, "-u", *map(str, words)], cwd=ROOT, text=True, encoding="utf-8",
                                        errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        creationflags=HIDDEN, **more)
        return self.program

    def lines(self, *words, python=None):
        """Run a program and give its lines. An error in it is an error here."""
        program, last = self.start(*words, python=python), []
        for line in program.stdout:
            last = (last + [line.rstrip()])[-15:]
            yield line.rstrip()
        if program.wait() and not self.stopping:
            raise RuntimeError(f"{words[0] if words[0] != '-m' else words[1]} failed:\n" + "\n".join(last))

    def open_copies(self):
        copies = listed()
        have, missing = match(self.pairs, copies)
        if missing:
            self.say(f"Opening {len(missing)} matchups, about {len(missing) * 2} minutes. "
                     "Leave the mouse and keyboard alone until this says it is done.")
        for one, two in missing:
            if self.stopping:
                raise Stopped
            new = self.runs / "trainer-open.txt"
            new.unlink(missing_ok=True)
            for line in self.lines("tools/open_when_away.py", new, "23:59", "--idle", self.idle, f"{one}-{two}"):
                if "failed" in line:
                    self.say("  " + line)
            if not new.exists():
                self.say(f"  {NAMES[one]} vs {NAMES[two]} could not be opened, so this training goes on without it.")
                continue
            pid = int(new.read_text().split()[0])
            copies.append((pid, one, two))
            have.append((pid, one, two))
            play.COPIES.with_name("matchups.txt").write_text("".join(f"{a} {b} {c}\n" for a, b, c in copies))
            self.say(f"  {NAMES[one]} vs {NAMES[two]} is open and muted")
        play.COPIES.with_name("matchups.txt").write_text("".join(f"{a} {b} {c}\n" for a, b, c in copies))
        play.COPIES.write_text("".join(f"{pid}\n" for pid, _, _ in have))
        if not have:
            raise RuntimeError("no matchup could be opened")
        self.pairs = [(one, two) for _, one, two in have]
        if missing:
            self.say("All open. You can use the PC again.")
        return have

    def keep_muted(self):
        """Windows can open a game's sound again, so this checks every 5 seconds."""
        log = self.folder / "muted.log"
        subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools" / "keep_muted.ps1"),
                          str(log)], creationflags=HIDDEN, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def prepare(self):
        """The network to go on from, and copies of what each character plays with now, to compare with."""
        import torch
        if self.title:
            (self.folder / "title.txt").write_text(self.title, encoding="utf-8")
        live = play.Live(self.runs, busy=lambda: [])
        if self.start_from == "":
            self.say("A new bot, from nothing.")
            self.source = None
        else:
            source = self.runs / (self.start_from or settings(self.runs).get("from", "practice")) / "latest.pt"
            self.source = source
            self.say(f"Going on from {title(source.parent)}.")
        if self.source is None:
            pass
        elif self.throws and not self.memory:
            for _ in self.lines("tools/drill.py", "prepare", source, self.folder, "--games", len(self.pairs)):
                pass
            self.say("Taught it to try throws and Heat where they work.")
        else:
            saved = torch.load(self.source, weights_only=False)
            begin = self.folder.with_name(self.folder.name + "-start")
            begin.mkdir()
            torch.save({"policy": saved["policy"], "pool": saved.get("pool", []), "obs": saved["obs"]}, begin / "latest.pt")
            torch.save(saved["policy"], self.folder / "start.pt")
        if self.with_rivals:
            common = max(set(live.folder(c).name for c in NUMBERS.values()), key=lambda name: sum(
                live.folder(c).name == name for c in NUMBERS.values()))
            self.rival_files = [play.choose(folder=self.runs / common), self.runs / "you" / "latest.pt"]
        for character in sorted({NUMBERS[same(name)] for pair in self.pairs for name in pair}):
            weights, path = live.state(character)
            rival = f"now-{path.parent.name}"
            if not (self.folder / f"{rival}.pt").exists():
                torch.save(weights, self.folder / f"{rival}.pt")
            self.rivals[character] = rival

    def train(self):
        began, shown = time.time(), 0
        words = ["-m", "bot.train", f"runs/{self.folder.name}", "--games", len(self.pairs), "--minutes", self.minutes, "--unjudged",
                 "--notes", "--meter", *(["--start", f"runs/{self.folder.name}-start"] if self.source else []),
                 *(["--practice"] if self.throws and not self.memory else []), *(["--memory"] if self.memory else []),
                 *(["--rivals", *self.rival_files] if self.with_rivals else []),
                 *(["--reads"] if self.reads else []), *(["--zoning"] if self.shots else []),
                 *(["--danger"] if self.shots and self.memory else []), *(["--device", "cuda"] if self.gpu else [])]
        # --meter (2026-12-20): the meter, Forced Release and moon charge rules; their weights (or off) are the Scoring card's
        self.say("Training until you press Stop and save (a week at most). " if self.minutes >= 7 * 24 * 60 else
                 f"Training for {self.minutes:g} minutes, until about {time.strftime('%H:%M', time.localtime(began + self.minutes * 60))}. "
                 "You can play meanwhile.")
        with open(self.folder / "train.out", "w", encoding="utf-8") as out:
            for line in self.lines(*words, python=GPU_PYTHON if self.gpu else None):
                out.write(line + "\n")
                out.flush()
                if time.time() - shown > 300 and line.startswith("updates"):
                    shown = time.time()
                    speed = re.search(r"rate (\S+)", line)
                    self.say(f"  {(time.time() - began) / 60:.0f} of {self.minutes:g} minutes, "
                             f"{float(speed[1]):.0f} choices a second" if speed else "  training")
        self.say("Training is over and saved.")

    def test(self):
        fights = TEST_FIGHTS * len(self.pairs)
        self.say(f"Testing it: {fights} fights against each opponent. This can take 15 minutes.")
        latest, start = self.folder / "latest.pt", self.folder / "start.pt"
        if not start.exists():                  # a new bot: how good it was is how good it was untrained
            start = self.folder / "start.pt"
            import torch
            torch.save(torch.load(self.folder / "untrained.pt"), start)
        rivals = [self.folder / f"{name}.pt" for name in sorted(set(self.rivals.values()))]
        table, pairs = self.folder / "test.json", self.folder / "test-pairs.json"
        for networks, against in (([latest], rivals), ([start], [])):
            for _ in self.lines("-m", "bot.measure", *networks, "--against", *against, "--fights", fights, "--games",
                                len(self.pairs), "--save", table.with_suffix(f".{networks[0].stem}.json"),
                                "--by-pair", pairs.with_suffix(f".{networks[0].stem}.json")):
                pass
            if self.stopping:
                raise Stopped
        read = lambda file, name: json.loads(file.with_suffix(f".{name}.json").read_text())[name]
        new, old, by_pair = read(table, "latest"), read(table, "start"), read(pairs, "latest")
        self.say(f"Against the hardest CPU it wins {new['cpu'][2] / new['cpu'][3]:.0%} (before: {old['cpu'][2] / old['cpu'][3]:.0%}).")
        for rival in rivals:
            mean, _, won, count = new[rival.stem]
            self.say(f"Against {rival.stem.replace('now-', '')}, which you fight now, it wins {won / count:.0%}.")
        if self.throws and not self.memory and self.source:
            for line in self.lines("tools/drill.py", "measure", start, latest, "--games", len(self.pairs), "--fights", 40):
                if line.startswith("{"):
                    row = json.loads(line)
                    self.say(f"Throws landed on a blocker, {'after' if 'latest' in row['network'] else 'before'}: "
                             f"{row['landed']:.2f} per 4 seconds.")
        return decide(self.rivals, by_pair, new["cpu"][:2], old["cpu"][:2])

    def run(self):
        if others():
            self.say("Another training is running already. Stop it first, or wait until it is done.")
            return
        bots = self.runs / "bots.json"
        before, kept = (json.loads(bots.read_text()) if bots.exists() else {}), {}
        awake = lambda on: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (1 if on else 0))
        try:
            awake(True)
            self.open_copies()
            self.folder.mkdir(parents=True)
            self.keep_muted()
            self.prepare()
            if self.stopping:
                raise Stopped
            characters = sorted({NUMBERS[same(name)] for pair in self.pairs for name in pair})
            # Meanwhile they play with the state of the training.
            bots.write_text(json.dumps({**before, **{str(c): self.folder.name for c in characters}}))
            self.train()
            kept = {str(c): self.folder.name for c, better in self.test().items() if better and self.give}
            names = {NUMBERS[key]: name for key, name in NAMES.items()}
            if kept:
                self.say("Clearly better, so you now fight the new version of: " + ", ".join(names[int(c)] for c in kept) + ".")
            same_as_before = [names[c] for c in characters if str(c) not in kept]
            if same_as_before:
                self.say("Not clearly better, so these stay as they were: " + ", ".join(same_as_before) + ".")
            if kept:
                remember(self.runs, **{"from": self.folder.name})
            self.say("Done.")
            return True
        except Stopped:
            self.say("Stopped. The bots you fight are unchanged." + (f" What it learned is in {self.folder.name}." if
                     (self.folder / "latest.pt").exists() else ""))
        except (Exception, SystemExit) as problem:
            self.say(f"It stopped because of a problem, and the bots you fight are unchanged:\n{problem}")
        finally:
            bots.write_text(json.dumps({**before, **kept}))
            if self.folder.exists():
                (self.folder / "muted.log.stop").touch()
            awake(False)


def title(folder):
    """The name a bot folder goes by: its title.txt, or else the folder's name."""
    file = pathlib.Path(folder) / "title.txt"
    return file.read_text(encoding="utf-8").strip() if file.exists() else pathlib.Path(folder).name


def close_copies(say):
    """Only training copies: never the game you play in."""
    copies = listed()
    for pid, _, _ in copies:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=HIDDEN)
    for name in ("copies.txt", "matchups.txt"):
        play.COPIES.with_name(name).write_text("")
    say(f"Closed {len(copies)} training copies. The next training has to open its matchups again.")


def window():
    import tkinter as tk
    from tkinter import messagebox, scrolledtext, ttk
    root, lines, state = tk.Tk(), queue.Queue(), {"job": None, "thread": None, "other": []}
    root.title("Train Melty bots")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    keys = sorted(NAMES, key=NAMES.get)
    shown, choices = [NAMES[key] for key in keys], []
    ttk.Label(frame, text="Matchups to train", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, columnspan=4, sticky="w")
    ttk.Label(frame, text="Both sides learn. Leave a row empty to skip it. Two copies of the same matchup is fine.").grid(
        row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
    saved = settings().get("pairs", [])
    for at in range(MOST):
        pair = []
        for side in (0, 1):
            value = tk.StringVar(value=NAMES[saved[at][side]] if at < len(saved) else "")
            ttk.Combobox(frame, textvariable=value, values=["", *shown], state="readonly", width=14).grid(
                row=2 + at, column=2 * side, pady=2, sticky="w")
            pair.append(value)
        ttk.Label(frame, text="vs").grid(row=2 + at, column=1, padx=8)
        status = ttk.Label(frame, text="", width=22)
        status.grid(row=2 + at, column=3, padx=10, sticky="w")
        choices.append((pair, status))
    more = ttk.Frame(frame)
    more.grid(row=20, column=0, columnspan=4, sticky="w", pady=10)
    minutes, throws = tk.StringVar(value=str(settings().get("minutes", 90))), tk.BooleanVar(value=settings().get("throws", True))
    ttk.Label(more, text="Minutes").pack(side="left")
    ttk.Spinbox(more, from_=10, to=600, increment=10, textvariable=minutes, width=6).pack(side="left", padx=(6, 18))
    ttk.Checkbutton(more, text="Include throw and Heat practice", variable=throws).pack(side="left")
    buttons = ttk.Frame(frame)
    buttons.grid(row=21, column=0, columnspan=4, sticky="w")
    text = scrolledtext.ScrolledText(frame, width=76, height=14, state="disabled", font=("Segoe UI", 10), wrap="word")
    text.grid(row=22, column=0, columnspan=4, sticky="nsew", pady=(10, 0))
    frame.rowconfigure(22, weight=1)
    frame.columnconfigure(3, weight=1)

    def say(line):
        lines.put(f"{time.strftime('%H:%M')}  {line}")

    def picked():
        back = {NAMES[key]: key for key in keys}
        rows = [(a.get(), b.get()) for (a, b), _ in choices]
        if any(bool(a) != bool(b) for a, b in rows):
            raise ValueError("One matchup has only one character.")
        rows = [(back[a], back[b]) for a, b in rows if a]
        if not rows:
            raise ValueError("Pick at least one matchup.")
        return rows

    def begin():
        try:
            pairs, long = picked(), float(minutes.get())
            if long <= 0:
                raise ValueError
        except ValueError as problem:
            return messagebox.showinfo("Train Melty bots", str(problem) if "matchup" in str(problem) else "Minutes must be a number.")
        missing = match(pairs, listed())[1]
        if missing and not messagebox.askokcancel("Train Melty bots",
                f"{len(missing)} matchups have to be opened first. That takes over your screen, mouse and keyboard for about "
                f"{2 * len(missing)} minutes.\n\nSave your work and close games that are in front, then press OK."):
            return
        remember(pairs=pairs, minutes=long, throws=throws.get())
        state["job"] = Job(pairs, long, throws.get(), say=say)
        state["thread"] = threading.Thread(target=state["job"].run, daemon=True)
        state["thread"].start()

    working = lambda: bool(state["thread"] and state["thread"].is_alive())

    def stop():
        if working():
            say("Stopping. It saves first; opening a matchup is finished before it stops.")
            state["job"].stop()
        elif state["other"] and messagebox.askokcancel("Train Melty bots", "A training that was not started here is running. Stop it? It saves first."):
            say("Stopping the other training.")
            threading.Thread(target=play.stop_training, args=(state["other"],), daemon=True).start()

    def close_all():
        if working() or state["other"]:
            messagebox.showinfo("Train Melty bots", "Stop the training first.")
        elif messagebox.askokcancel("Train Melty bots", "Close all training copies of the game? The game you play in stays open."):
            close_copies(say)

    start_button = ttk.Button(buttons, text="Start training", command=begin)
    stop_button = ttk.Button(buttons, text="Stop and save", command=stop)
    close_button = ttk.Button(buttons, text="Close training copies", command=close_all)
    watch_button = ttk.Button(buttons, text="Watch the networks", command=lambda: subprocess.Popen(
        [PYTHON, "-m", "bot.progress_view"], cwd=ROOT, creationflags=HIDDEN, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for button in (start_button, stop_button, close_button, watch_button):
        button.pack(side="left", padx=(0, 8))

    def look_around():
        """Away from the window's own thread: asking Windows takes a second."""
        while True:
            state["other"] = others()
            state["open"] = listed()
            time.sleep(5)

    def tick():
        while not lines.empty():
            text.configure(state="normal")
            text.insert("end", lines.get() + "\n")
            text.configure(state="disabled")
            text.see("end")
        free = list(state.get("open", []))
        back = {NAMES[key]: key for key in keys}
        for (a, b), status in choices:
            if a.get() and b.get():
                have, _ = match([(back[a.get()], back[b.get()])], free)
                for row in have:
                    free.remove(row)
                status.configure(text="open" if have else "will be opened")
            else:
                status.configure(text="")
        busy = working() or bool(state["other"])
        start_button.state(["disabled" if busy else "!disabled"])
        stop_button.state(["!disabled" if busy else "disabled"])
        root.after(500, tick)

    def leave():
        if not working():
            root.destroy()
        elif messagebox.askokcancel("Train Melty bots", "The training is still running. Stop it, save, and close this window?\n\nCancel keeps it running."):
            state["job"].stop()
            threading.Thread(target=lambda: (state["thread"].join(), root.after(0, root.destroy)), daemon=True).start()

    root.protocol("WM_DELETE_WINDOW", leave)
    threading.Thread(target=look_around, daemon=True).start()
    if others():
        say("A training that was started somewhere else is running. You can start a new one when it is done.")
    tick()
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--go", nargs="+", metavar="PAIR", help="such as saber-aoko mash-aoko: no window")
    parser.add_argument("--minutes", type=float, default=90)
    parser.add_argument("--no-throws", action="store_true")
    parser.add_argument("--idle", type=int, default=0, help="open matchups only after this many seconds without mouse or keyboard")
    args = parser.parse_args()
    if not args.go:
        return window().mainloop()
    pairs = [tuple(pair.split("-")) for pair in args.go]
    if len(pairs) > MOST or any(same(name) not in NUMBERS for pair in pairs for name in pair):
        raise SystemExit(f"at most {MOST} pairs of: {', '.join(NUMBERS)}")
    Job(pairs, args.minutes, not args.no_throws, args.idle,
        say=lambda line: print(time.strftime("%H:%M"), line, flush=True)).run()


if __name__ == "__main__":
    main()
