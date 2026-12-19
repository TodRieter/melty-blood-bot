"""Play against the bot.

    py -3.13 -m bot.play [run folder] [--level 1-5] [--no-adapt] [--watch] [--view]        or "Play the Melty bot.bat"

Training copies that are open are left alone. If training is running, you can play
while it goes on in the background, or stop it first (it saves).
Starts the bot copy of the game (with sound) if it is not running. In the game, go to Versus, Vs CPU, pick your
character on player 1 and the bot's character on player 2. The bot takes over player 2 whenever a fight is on;
menus, rematches and character select stay yours. Ctrl+C here (or closing the game) stops it.

The bot adapts to you as you play (bot/adapt.py): what works against you it does more, what you punish it
does less, through every round and rematch for as long as this runs. Each round it says what it has picked up.

The level is the Game Difficulty you pick in the game. Ctrl+1 to Ctrl+5 change it at any time, also in a fight.
Ctrl+6 is SimPaL: human reactions, and it gets better or worse so that rounds stay close.
At 5 the bot plays as it was trained. Below that it reacts later, makes mistakes and adapts less (bot/levels.py).
"""
import argparse
import ctypes
import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import mbenv
import peek
from . import adapt, fight, match_list, profiles, reads, recorder
from . import levels as strength
from .model import Fast

ROOT = pathlib.Path(__file__).resolve().parents[1]
GAME = r"e:\meltyblood-bot\mbtl.exe"
LEVELS = range(1, 7)                            # what they change: bot/levels.py
STOP = ROOT / "runs" / "play.stop"    # the Melty Bot window asks to stop by making this file
MEMORY = ROOT / "runs"          # what works against you, a file for each matchup
BOT = 1                                         # player 2
NAMES = {0: "Arcueid", 2: "Akiha", 11: "Ciel", 12: "Saber", 15: "Aoko", 16: "Powered Ciel", 19: "Neco-Arc", 20: "Mash", 22: "the Count"}


CTRL, NUMPAD = 0x11, 0x60
DIFFICULTY = 0xA2FDA0       # Game Difficulty of the match on screen, counted from 0. The game fills it in as a match starts.


def level_key(down, here):
    """The level whose keys are held: Ctrl with 1 to 6, only while the game or this window is in front."""
    if here and down(CTRL):
        for level in LEVELS:
            if down(ord(str(level))) or down(NUMPAD + level):
                return level
    return None


def watch_key(down, here):
    """Ctrl+0: let a bot play your side too, or take it back."""
    return bool(here and down(CTRL) and (down(ord("0")) or down(NUMPAD)))


def view_key(down, here):
    """Ctrl+9: open the window that shows the networks."""
    return bool(here and down(CTRL) and (down(ord("9")) or down(NUMPAD + 9)))


def seats(watching):
    """Which players the bots have."""
    return (0, BOT) if watching else (BOT,)


class Levels:
    """Watches for Ctrl+1 to Ctrl+5 while you play. The fight loop takes over the new level at its next decision."""

    def __init__(self, level, pid, watching=False):
        self.watching, self.view = watching, False
        self.level, self.pid = level or 5, pid
        self.setting = 0 if level is None else None     # last difficulty seen; None: a level was asked for, keep it
        threading.Thread(target=self.watch, daemon=True).start()

    def follow(self, difficulty):
        """Take the level from the game's difficulty (from 0) at a match start, if that was changed. True if it was taken.

        A level picked with the keys stays through pauses and rematches, until the difficulty is changed."""
        level = difficulty + 1
        if level not in range(1, 6) or level == self.setting:
            return False
        first, self.setting = self.setting is None, level
        if first:
            return False
        self.level = level
        return True

    def here(self):
        user = ctypes.windll.user32
        window, owner = user.GetForegroundWindow(), ctypes.c_ulong()
        user.GetWindowThreadProcessId(window, ctypes.byref(owner))
        return owner.value == self.pid or window == ctypes.windll.kernel32.GetConsoleWindow()

    def watch(self):
        import winsound
        held = False
        while True:
            time.sleep(0.03)
            down, here = (lambda key: ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000), self.here()
            before, held = held, watch_key(down, here)
            if held and not before:
                self.watching = not self.watching
                say("a bot plays your side now. Ctrl+0 gives it back." if self.watching else "you play player 1 again.")
                winsound.Beep(660 if self.watching else 440, 150)
            if view_key(down, here):
                self.view = True
            level = level_key(down, here)
            if level and level != self.level:
                self.level = level
                say(f"level {'6, SimPaL' if level == strength.SIMPAL else level} from now on.")
                for _ in range(level):          # as many beeps as the level, to hear it without looking
                    winsound.Beep(880, 70)
                    time.sleep(0.05)


def ask_windows(script):
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                          creationflags=0x08000000).stdout.splitlines()        # no console window of its own


def own_copy(lines, training):
    """The bot copy that is not a training copy. Training copies are the same program: playing in one would spoil it."""
    for line in lines:
        pid, _, path = line.strip().partition(" ")
        if pid and path.lower() == GAME and pid not in training:
            return int(pid)
    return None


COPIES = pathlib.Path(GAME).with_name("copies.txt")


def copies():
    """Process ids of the open training copies: those in use, and idle ones kept from earlier (matchups.txt lists both)."""
    files = [path for path in (COPIES, COPIES.with_name("matchups.txt")) if path.exists()]
    return {line.split()[0] for path in files for line in path.read_text().splitlines() if line.strip()}


def running():
    return own_copy(ask_windows("Get-Process MBTL -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.Id) $($_.Path)\" }"),
                    copies())


def python_programs():
    return ask_windows("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                       "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")


def wish(answer):
    """What the answer to "the bot is training" means."""
    first = answer.strip().lower()[:1]
    return {"s": "stop", "c": "cancel", "n": "cancel"}.get(first, "play")


def background(lines, copies):
    """Process ids that should give way to the live game: training programs, their workers, and the training copies."""
    busy = {pid for pid, _ in training(lines)}
    workers = {int(line.strip().split(" ", 1)[0]) for line in lines if "multiprocessing.spawn" in line or "tools/mechanics.py" in line}
    return sorted(busy | workers | {int(pid) for pid in copies})


def give_way():
    """While this runs, training only gets the processor time that the live game leaves over."""
    while True:
        ids = ",".join(map(str, background(python_programs(), copies())))
        if ids:
            ask_windows(f"Get-Process -Id {ids} -ErrorAction SilentlyContinue | ForEach-Object {{ try {{ $_.PriorityClass = 'Idle' }} catch {{}} }}")
        time.sleep(30)


def training(lines=None):
    """[(process id, command line)] of the training programs that are running."""
    lines = python_programs() if lines is None else lines
    found = []
    for line in lines:
        pid, _, command = line.strip().partition(" ")
        if any(name in command for name in ("tools/night.py", "tools\\night.py", "-m bot.train", "-m bot.measure")):
            found.append((int(pid), command))
    return found


def end_program(pid):
    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)     # not what it started: that may be saving


def gone(pid, seconds=60):
    end = time.time() + seconds
    while alive(pid):
        if time.time() > end:
            return False
        time.sleep(0.5)
    return True


def stop_training(found, end=end_program, ask=lambda folder: (ROOT / folder / "stop").touch(), wait=gone):
    """What starts new training ends first; the trainer itself is asked, so it saves."""
    trainers = [(pid, command) for pid, command in found if "-m bot.train" in command]
    for pid, command in trainers:
        ask(pathlib.Path(command.split("-m bot.train", 1)[1].split()[0].strip('"')))
    for pid, command in found:
        if "night.py" in command:
            end(pid)
    for pid, command in found:
        if "-m bot.measure" in command:
            end(pid)
    for pid, _ in trainers:
        if not wait(pid):
            end(pid)


def sound_on(pid):
    """Training copies are muted and Windows may remember it, so turn it on once the game opens its sound."""
    import enter_match
    end = time.time() + 60
    while time.time() < end:
        if enter_match.sound("unmute", pid) == f"{pid} unmuted":
            return
        time.sleep(1)


def alive(pid):
    handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    still = ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0x102
    ctypes.windll.kernel32.CloseHandle(handle)
    return still


class Game(fight.Fight):
    """The fight on screen, as the bot's training saw fights."""

    def __init__(self, pid):
        super().__init__(pid, notes=True)
        self.env.set("manual", 1 << BOT)            # you keep player 1
        self.simpal = strength.SimPaL()
        self.env.actors = lambda: self._actors
        self.frame = 0
        self.full = [1, 1]
        self.lives = [1, 1]

    def set_level(self, level):
        """The same level for both players. What that means depends on the character."""
        if level == strength.SIMPAL:
            self.handicaps = [self.simpal.handicap(self.characters[1 - side], self.characters[side]) for side in (0, 1)]
            delays = (strength.SIMPAL_DELAY,) * 2
        else:
            found = strength.table()
            self.handicaps = [strength.handicap(character, level, found) for character in self.characters]
            delays = tuple(strength.delay(handicap) for handicap in self.handicaps)
        if self.delay != delays:
            self.delay, self.seen = delays, []

    def take(self, after=None, timeout=0.25):
        self.frame, regions, self._actors = self.env.snapshot(after, timeout)
        self._record = regions[0].view("<i4")

    def record(self):
        return self._record

    def pad(self):
        """(frame, direction, raw buttons) of player 1, as the game last read them."""
        return self.env.get("frames"), self.env.melty.dir1, self.env.melty.btn1

    def new_fight(self):
        """A match has started (or come back): who is fighting, and their full health."""
        self.env.give_controllers()
        before = list(getattr(self, "characters", []))
        self.read_characters()
        lives = [self.life(0), self.life(1)]
        # Back from a pause in the middle of a round: the same two, and somebody is hurt. Full health and the score stay as they were.
        self.resumed = (list(self.characters) == before and all(0 < life <= full for life, full in zip(lives, getattr(self, "full", (0, 0))))
                        and lives != list(self.full))
        if not self.resumed:
            self.full = [max(life, 1) for life in lives]
            self.score = [0, 0]
        self.new_round()

    def new_round(self):
        self.decisions = 0
        self.commit.clear()
        self.history[:] = 0
        self.seen = []
        self.moves.clear()
        for book in self.books:
            book.next_round()
        self.lives = [self.life(0), self.life(1)]

    met = None                      # your character, while the book on you is open

    def meet(self, character, folder=ROOT / "runs"):
        """Open what is known about you with this character, also from earlier sessions. None: a bot plays your side."""
        if character == self.met:
            return
        for book in self.books:
            book.clear()
        self.met, self.file = character, pathlib.Path(folder) / f"habits-{character}.json"
        if character is not None:
            self.books[BOT].load(self.file)

    def know(self):
        """Keep it, after a round you played."""
        if self.met is not None:
            self.books[BOT].save(self.file)

    def rest(self):
        """Let go of everything. The last input stays otherwise, also into the menus."""
        self.env.give(self.env.get("frames") + 1, np.full((fight.REPEAT, 2), mbenv.pad(), np.uint32))

    def have(self, sides):
        """Which players take the bots' inputs. The others are played as usual, by you or the game."""
        self.env.set("manual", sum(1 << side for side in sides))

    def act(self, actions):
        """actions: {player: (direction, button)}"""
        record = self.record()
        x = (int(record[fight.X]), int(record[fight.WORDS + fight.X]))
        right = (x[0] <= x[1], x[1] < x[0])
        inputs = np.full((fight.REPEAT, 2), mbenv.pad(), np.uint32)
        for side, choice in actions.items():
            direction, button = self.commit.take(side, *choice, getattr(self, "characters", (None, None))[side])
            inputs[:, side] = fight.ENCODED[int(right[side]), direction, button]
            self.remember(side, direction, button)
        start = self.frame + 1
        self.env.give(start, inputs)
        self.take(after=start + fight.REPEAT - 1)
        self.decisions = min(self.decisions + 1, self.max_decisions - 1)
        self.lives = [self.life(0), self.life(1)]


class Watcher:
    """Writes the whole match down (bot/match_list.py) and says which habits it sees. It does not change the play yet:
    the replies that beat each habit still have to be tested in the game."""

    def __init__(self, me=BOT):
        self.me, self.reader, self.list = me, reads.Reader(me=me), match_list.MatchList()

    def see(self, record, lives):
        """Once a decision. lives: the bot's and your health as shares."""
        rows = record.reshape(2, -1)
        moves, shields, x, y = ([int(v) for v in rows[:, word]] for word in (fight.PATTERN, fight.SHIELDS, fight.X, fight.Y))
        self.list.add(self.reader.see(moves, shields, x, y), moves[self.me], lives)

    def round_over(self):
        self.list.next_round()
        self.reader.clear()
        return self.list.summary()

    def page(self):
        """For the live window (bot/view.py): the newest entries and the habits seen, from this bot's point of view."""
        say = lambda option: option if isinstance(option, str) else f"move {option}"
        return {"entries": [[row.moment, say(row.option), round(row.swing, 3)] for row in self.list.entries[:-6:-1]],
                "habits": [f"Habit: {habit.moment}, {say(habit.option)} ({habit.times} of {habit.out_of})" for habit in self.list.habits()]}


class Window:
    """Feeds the live window (bot/view.py) with what each bot sees, and keeps the match memory of both players for it."""

    def __init__(self):
        from . import view
        self.feed, self.books, self.trying, self.program = view.Feed(), [Watcher(0), Watcher(1)], [], None
        self.sent = view.SENT

    def open(self, sides):
        """A window for each of these players. BELOW_NORMAL: the fight comes first."""
        if self.program is not None and self.program.poll() is None:
            self.feed.send({"open": list(sides)}, {})
        else:
            players = "".join(str(side + 1) for side in sides)
            self.program = subprocess.Popen([sys.executable, "-m", "bot.view", "--parent", str(os.getpid()), "--windows", players],
                                            cwd=ROOT, creationflags=0x4000 | 0x08000000, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def clear(self):
        for book in self.books:
            book.reader.clear()

    def show(self, game, obs, frames, actions, free, shown, names, watching, level, lean, trying, minds=None):
        record, shares = game.record(), [game.lives[s] / game.full[s] for s in (0, 1)]
        for side, book in enumerate(self.books):
            book.see(record, [shares[side], shares[1 - side]])
        bots = [{"side": side, "path": str(shown[side][0]), "stamp": shown[side][1], "chose": list(actions[side]), "free": bool(free),
                 "network": f"Network {shown[side][0].parent.name}, saved at {time.strftime('%H:%M', time.localtime(shown[side][1]))}",
                 "memory": self.books[side].page(), "leaning": lean is not None and side == BOT, "trying": trying} for side in actions]
        arrays = {"obs": obs[:, :self.sent], "frames": frames[:, :2]}
        arrays.update({f"memory{side}": mind for side, mind in (minds or {}).items()})
        if lean is not None:
            arrays.update(lean_d=lean[0], lean_b=lean[1])
        self.feed.send({"names": names, "watching": watching, "level": level, "lives": shares, "bots": bots}, arrays)


def choose(runs=ROOT / "runs", folder=None):
    """The network to play: the folder given or the one named in runs/current.txt, its best version if it has one."""
    if folder is None:
        folder = runs / (runs / "current.txt").read_text().strip()
    folder = pathlib.Path(folder)
    for name in ("best.pt", "latest.pt"):
        if (folder / name).exists():
            found = torch.load(folder / name, weights_only=False).get("obs")
            if found != fight.OBS:
                raise SystemExit(f"the bot in {folder} was trained before the new moves and no longer fits. "
                                 "Grow it with bot.grow_moves, or name another folder in runs/current.txt.")
            return folder / name
    raise SystemExit(f"there is no trained bot in {folder}")


SAFE = 90       # seconds after a save in which the next one cannot come yet (they are over two minutes apart)


def being_trained():
    """Folders that a running trainer saves in."""
    return [ROOT / command.split("-m bot.train", 1)[1].split()[0].strip('"') for _, command in training() if "-m bot.train" in command]


class Live:
    """The network for each character. runs/bots.json says which folder a character plays from, runs/current.txt the rest.

    A folder that is being trained gives its newest save. Opening that file while the trainer replaces it would end the
    training, so it is only read shortly after a save, and kept as live.pt."""

    def __init__(self, runs=ROOT / "runs", busy=being_trained, only=None):
        self.runs, self.only, self.busy = pathlib.Path(runs), only, {path.resolve() for path in busy()}
        self.loaded = {}

    def folder(self, character):
        if self.only:
            return pathlib.Path(self.only)
        listed = self.runs / "bots.json"
        names = json.loads(listed.read_text()) if listed.exists() else {}
        return self.runs / (names.get(str(character)) or (self.runs / "current.txt").read_text().strip())

    def refresh(self):
        """Copy the newest save of every folder in training, if this is a safe moment."""
        for folder in self.busy:
            latest, live = folder / "latest.pt", folder / "live.pt"
            if not latest.exists():
                continue
            saved = latest.stat().st_mtime
            if not 1 <= time.time() - saved <= SAFE or (live.exists() and live.stat().st_mtime >= saved):
                continue
            found = torch.load(io.BytesIO(latest.read_bytes()), weights_only=False)
            part = folder / "live.part"
            torch.save({"policy": found["policy"], "obs": found["obs"]}, part)
            os.utime(part, (saved, saved))
            part.replace(live)

    def keep_fresh(self):
        while True:
            try:
                self.refresh()
            except OSError:
                pass                    # next time
            time.sleep(5)

    def state(self, character):
        """(weights, file), or (None, None) while a run in training has no copy yet."""
        folder = self.folder(character)
        if folder.resolve() in self.busy:
            path = folder / "live.pt"
            if not path.exists():
                return None, None
        else:
            path = choose(folder=folder)
        key = (path, path.stat().st_mtime)
        if key not in self.loaded:
            if len(self.loaded) > 3:
                self.loaded.clear()
            self.loaded[key] = torch.load(path, weights_only=False)["policy"]
        return self.loaded[key], path


def say(text):
    """On screen, and in runs/play.log to look at later."""
    print(text, flush=True)
    with open(ROOT / "runs" / "play.log", "a", encoding="utf-8") as log:
        log.write(time.strftime("%m-%d %H:%M:%S ") + text + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=pathlib.Path)
    parser.add_argument("--level", type=int, default=None, choices=LEVELS,
                        help="leave out to use the Game Difficulty you pick in the game")
    parser.add_argument("--no-adapt", action="store_true")
    parser.add_argument("--watch", action="store_true", help="a bot plays player 1 too")
    parser.add_argument("--view", action="store_true", help="open the window that shows the networks")
    parser.add_argument("--player1", type=pathlib.Path, help="with --watch: the bot folder for player 1")
    parser.add_argument("--player2", type=pathlib.Path, help="the bot folder for player 2, whatever the character")
    parser.add_argument("--profile", help="keep what a bot with a memory remembers about you from one match to the next, in this "
                        "profile (runs/profiles). Without it every match starts with an empty memory")
    parser.add_argument("--while-training", choices=("play", "stop", "cancel"), help="the answer when training runs, without asking")
    args = parser.parse_args()
    STOP.unlink(missing_ok=True)
    ctypes.WinDLL("winmm").timeBeginPeriod(1)
    busy = training()
    if busy:
        print("The bot is training right now.")
        print("  Enter  play anyway: training goes on in the background, slower")
        print("  s      stop the training (it saves first), then play")
        print("  c      cancel")
        does = args.while_training or wish(input("Your choice: "))
        if does == "cancel":
            raise SystemExit("The training goes on. Nothing was changed.")
        if does == "stop":
            say("stopping the training, it saves first...")
            stop_training(busy)
        else:
            say("playing while the training goes on.")
            threading.Thread(target=give_way, daemon=True).start()
    # A bot folder for each player; None: the one runs/bots.json names for the character.
    players = {0: Live(only=args.player1 or args.folder), BOT: Live(only=args.player2 or args.folder)}
    for one in {id(live): live for live in players.values()}.values():
        one.state(0)                # says now if there is no bot
        threading.Thread(target=one.keep_fresh, daemon=True).start()
    pid = running()
    if pid is None:
        import melty
        say("starting the game...")
        pid = melty.start(melty.LIVE_SCREEN)
    threading.Thread(target=sound_on, args=(pid,), daemon=True).start()
    for _ in range(120):
        try:
            game = Game(pid)
            break
        except (mbenv.EnvError, OSError, FileNotFoundError):
            time.sleep(0.5)
    else:
        raise SystemExit("could not reach the bot hook in the game")
    game.env.live(True)
    levels = Levels(args.level, pid, args.watch)
    memory = peek.Game(pid)
    adapter = None if args.no_adapt else adapt.Adapter()
    kept = profiles.Kept(args.profile) if args.profile else None
    if kept:
        say(f"profile: {profiles.info(args.profile)['name']}. A bot with a memory of its own keeps what it remembers about "
            + ("the bot on player 1" if args.watch else "you") + " between matches.")
    else:
        say("every match starts with a fresh memory.")
    # Started to watch two bots: the profile keeps what player 2 remembers about the bot on player 1. Started to play: about you.
    # A match in which that changed (Ctrl+0) is about neither, and is not kept.
    mixed = False

    def whose():
        """The name of the memory in the profile: the bot, and with two bots, the one it remembers."""
        return shown[BOT][0].parent.name + (f"-vs-{shown[0][0].parent.name}" if args.watch else "")

    about = "the bot on player 1" if args.watch else "you"
    levels.view = args.view
    watcher, window, trying = Watcher(), None, []
    saver = recorder.Recorder(game, lambda: memory.read(recorder.HISTORY, recorder.HISTORY_BYTES), say)
    rng = np.random.default_rng()
    say(f"level {args.level or 'as the Game Difficulty you pick'}, {'adapting to you' if adapter else 'not adapting'}.")
    if args.watch:
        say("Two bots fight each other. In the game: Versus > Vs CPU, and pick both characters. Ctrl+C here stops.")
    else:
        say("In the game: Versus > Vs CPU, you on player 1, pick the bot's character for player 2. Ctrl+C here stops.")
    say("Ctrl+0 at any time: a bot plays your side too, or you take it back. Ctrl+9: look inside the networks.")
    say("Change the level at any time, also in a fight: hold Ctrl and press 1 to 5. Ctrl+6 is SimPaL, which keeps rounds close. It beeps as many times as the level.")

    fighting, last_frame, rounds, ended, opened = False, None, [0, 0], False, False
    watched = [0, 0]            # rounds between two bots
    nets, shown, have, at = {}, {}, None, None
    slips = [strength.Slips(side, rng) for side in (0, BOT)]
    try:
        while alive(pid) and not STOP.exists():
            if levels.view:
                levels.view = False
                window = window or Window()
                window.open(seats(levels.watching))
            try:
                # The frame after the last choice is already there. Waiting for another made it 5 frames a choice, not 4.
                game.take(after=game.frame if fighting and not ended else None, timeout=0.5)
            except mbenv.EnvError:
                fighting = False                    # menus, pause, loading: you steer those
                if have != (BOT,):
                    have = (BOT,)
                    game.have(have)
                continue
            if not fighting or last_frame is None or game.frame - last_frame > 30:
                game.new_fight()
                saver.start()
                for side in slips:
                    side.clear()
                watcher.reader.clear()
                if window:
                    window.clear()
                fighting, ended, opened = True, False, False
                if levels.follow(memory.dwords(DIFFICULTY, 1)[0]):
                    say(f"level {levels.level}, as your Game Difficulty.")
                for side in (0, BOT):
                    state, path = players[side].state(game.characters[side])
                    while state is None:
                        print("waiting for the training's next save (two or three minutes at most)...", flush=True)
                        time.sleep(5)
                        state, path = players[side].state(game.characters[side])
                    saved = (path, path.stat().st_mtime)
                    if shown.get(side) != saved:
                        old, nets[side], shown[side] = nets.get(side), Fast(state), saved
                        if old is not None and game.resumed and old.remembers == nets[side].remembers:
                            nets[side].mind = old.mind      # a newer save in the middle of a match: it keeps remembering
                        if side == BOT or levels.watching:
                            say(f"bot for player {side + 1}: {path.parent.name}, as saved at "
                                + time.strftime('%H:%M', time.localtime(saved[1])) + (", still training" if path.name == "live.pt" else ""))
                if not game.resumed:
                    for net in nets.values():
                        net.forget()                # a new match. After a pause in the middle of one it remembers
                    mixed = levels.watching != args.watch
                    if kept and not mixed and not nets[BOT].remembers:
                        say(f"  {shown[BOT][0].parent.name} has no memory of its own, so nothing is kept in the profile. "
                            "Pick a memory bot, such as 'Fresh bot with its own memory', to use it.")
                    if kept and not mixed and nets[BOT].remembers:
                        found = kept.load(nets[BOT], whose(), (game.characters[BOT], game.characters[0]))
                        say(f"  player 2 remembers {about} from the last match like this one." if found
                            else f"  player 2 starts to remember {about} in this profile from now on.")
                names = [NAMES.get(c, f"character #{c}") for c in game.characters]
                say(f"fight: {names[0]} vs {names[1]}, both played by bots ({shown[0][0].parent.name} and {shown[BOT][0].parent.name})" if levels.watching
                    else f"fight: you as {names[0]} vs the bot as {names[1]}")
            lives = [game.life(0), game.life(1)]
            if ended and min(lives) > 0 and lives[0] >= game.full[0] and lives[1] >= game.full[1]:
                game.new_round()                    # the next round has been set up
                for side in slips:
                    side.clear()
                saver.start()
                ended = False
            if not ended:
                if (levels.level, game.characters) != at:
                    at = levels.level, list(game.characters)
                    game.set_level(levels.level)
                    if adapter:
                        adapter.strength = adapt.STRENGTH * strength.ADAPT[levels.level]
                watching = levels.watching
                mixed = mixed or watching != args.watch
                game.meet(None if watching else game.characters[0])
                matchup = game.characters[BOT], game.characters[0]
                if adapter and not watching and not opened:
                    opened = True
                    new = adapter.file is None or adapter.file.name != "memory-{}-vs-{}.json".format(*matchup)
                    adapter.meet(MEMORY / "memory-{}-vs-{}.json".format(*matchup))
                    learned = adapter.summary()
                    if new and learned:
                        say("  remembered from before: " + "; ".join(learned))
                if have != seats(watching):
                    have = seats(watching)
                    game.commit.left[0] = 0
                    game.have(have)
                    watcher.reader.clear()
                obs, frames = game.observe()
                adapting = adapter if not watching else None    # what is learned is about you
                if watching:
                    saver.drop()
                else:
                    watcher.see(game.record(), [game.lives[BOT] / game.full[BOT], game.lives[0] / game.full[0]])
                lean = adapting.lean(obs[BOT]) if adapting else None
                actions, minds = {}, {}
                for side in have:
                    d, b, _, _ = nets[side].act(obs[side:side + 1], frames[side:side + 1], rng, lean if side == BOT else None)
                    if nets[side].remembers:
                        minds[side] = nets[side].before[0]
                    actions[side] = slips[side].take(game.record(), game.characters[side], game.handicaps[side], (int(d[0]), int(b[0])))
                chose = game.commit.free(BOT)          # not in the middle of a block
                saver.see(obs, frames, actions[BOT])
                if window:
                    window.show(game, obs, frames, actions, chose, shown, names, watching, levels.level, lean, trying, minds)
                try:
                    game.act(actions)
                except mbenv.EnvError:
                    fighting, have = False, (BOT,)      # paused or left in the middle of a round: you steer
                    game.have(have)
                    continue
                if adapting and chose:
                    adapting.chose(obs[BOT], *actions[BOT],
                                   game.lives[BOT] / game.full[BOT], game.lives[0] / game.full[0])
                if fight.knocked_out(game.record()):
                    ended = True
                    game.rest()
                    have = (BOT,)
                    game.have(have)                     # so you can press the buttons after the match
                    one, two = game.lives[0] / game.full[0], game.lives[BOT] / game.full[BOT]
                    game.score[two > one] += 1
                    if watching:
                        watched[two > one] += 1
                        say(f"round to {names[two > one]} (player {1 + (two > one)}). rounds: {watched[0]} - {watched[1]}")
                    else:
                        rounds[two > one] += 1
                        say(f"round to {'the bot' if two > one else 'you'}. rounds: you {rounds[0]}, bot {rounds[1]}")
                        for line in watcher.round_over():
                            say("  noticed: " + line)
                    real = saver.finish(lives=[one, two], level=levels.level, bot=str(shown[BOT][0]))
                    if real:
                        say("  round saved for training")
                        game.know()
                        if levels.level == strength.SIMPAL:     # only after rounds you really played
                            was = game.handicaps[BOT]
                            now = game.simpal.round_over(*game.characters, one, two)
                            at = None
                            say(f"  SimPaL {'plays better' if now < was else 'makes more mistakes' if now > was else 'stays the same'}"
                                f" next round ({1 - now / strength.MOST:.0%} of its best)")
                    if window:
                        for book in window.books:
                            book.round_over()
                    if kept and not mixed:
                        kept.save(nets[BOT], whose(), (game.characters[BOT], game.characters[0]))
                    if adapting:
                        adapting.round_over(two, one)
                        adapting.keep(real)
                        learned = trying = adapting.summary()
                        if learned:
                            say("  the bot is now trying: " + "; ".join(learned))
            last_frame = game.frame
    except KeyboardInterrupt:
        pass
    finally:
        saver.close()
        if kept and not mixed and nets.get(BOT) is not None and getattr(game, "characters", None):
            try:
                kept.save(nets[BOT], whose(), (game.characters[BOT], game.characters[0]))
            except Exception as problem:
                say(f"could not save what player 2 remembers: {problem}")
        try:
            game.env.live(False)
        except Exception:
            pass
        say("bot stopped. Player 2 goes back to the game's own CPU at the next match.")


def logged():
    """main(), and if it fails, the whole error in runs/play.log too: the window that started it may not show it."""
    try:
        main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except BaseException:
        import traceback
        with open(ROOT / "runs" / "play.log", "a", encoding="utf-8") as log:
            log.write(time.strftime("%m-%d %H:%M:%S ") + "CRASH\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    logged()
