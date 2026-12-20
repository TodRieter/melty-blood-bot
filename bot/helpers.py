"""Other computers help a training run (2026-12-19).

The PC that trains opens a door on PORT (with runs/helpers-on there, or train --helpers). A helper PC
(tools/helper.py) asks it which matchups to open, opens them, and connects one worker per copy. Those workers play
exactly like the trainer's own and send their decisions in; they come and go between collects. Every connection must
know the key in runs/helper-key.txt (made on first use): nobody else on the network can join.

The schedule: decisions trained per pairing (both orders count as one), in <run>/schedule.json. A helper gets the
pairings with the fewest decisions that nobody is playing yet.
"""
import hashlib
import itertools
import json
import multiprocessing.connection
import os
import pathlib
import secrets
import socket
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PORT = 8381
SWITCH = ROOT / "runs" / "helpers-on"
KEY_FILE = ROOT / "runs" / "helper-key.txt"
ROSTER = ("aoko", "akiha", "arcueid", "ciel", "count", "mash", "neco", "pciel", "saber")   # what the app can open
PROMISED = 40 * 60              # seconds a pairing handed out stays taken while its copy opens
ENV = ("MB_ZONING", "MB_METER", "MB_ZONERS")


def key():
    if not KEY_FILE.exists():
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        KEY_FILE.write_text(secrets.token_hex(8))
    return KEY_FILE.read_text().strip()


def version():
    """The same code on both PCs: the bot's Python files, line endings aside."""
    digest = hashlib.sha256()
    for file in sorted((ROOT / "bot").glob("*.py")):
        digest.update(file.name.encode() + file.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def pair(one, two):
    return "-".join(sorted((one, two)))


def local_pairs(pids):
    """The pairing of each of this PC's copies, from matchups.txt (pid player1 player2)."""
    file = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot")) / "matchups.txt"
    rows = [line.split() for line in file.read_text().splitlines() if len(line.split()) == 3] if file.exists() else []
    known = {int(pid): pair(one, two) for pid, one, two in rows}
    return [known.get(int(pid), "?") for pid in pids]


def addresses():
    """This PC's addresses on the home network, for the helper to connect to."""
    try:
        return sorted({ip for *_, (ip, *_) in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
                       if not ip.startswith("127.")})
    except OSError:
        return []


class Schedule:
    """Decisions trained per pairing, weakest first."""

    def __init__(self, folder):
        self.file = pathlib.Path(folder) / "schedule.json"
        self.counts = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.promised, self.lock = {}, threading.Lock()

    def add(self, key, decisions):
        with self.lock:
            self.counts[key] = self.counts.get(key, 0) + int(decisions)

    def save(self):
        with self.lock:
            text = json.dumps(dict(sorted(self.counts.items())), indent=1)
        self.file.write_text(text)

    def next(self, count, busy=()):
        """count pairings: the fewest decisions first, not one being played or just handed out."""
        now = time.time()
        with self.lock:
            self.promised = {key: at for key, at in self.promised.items() if now - at < PROMISED}
            taken = set(busy) | set(self.promised)
            every = [pair(a, b) for a, b in itertools.combinations_with_replacement(ROSTER, 2)]
            free = sorted((key for key in every if key not in taken), key=lambda key: (self.counts.get(key, 0), key))
            out = free[:count]
            for key in out:
                self.promised[key] = now
        return out


class Door:
    """Lets helper workers in. They wait in crew.ready, already given the pool, rivals and stage, until the next collect."""

    def __init__(self, crew, schedule, setup, port=PORT):
        self.crew, self.schedule, self.setup = crew, schedule, setup
        self.listener = multiprocessing.connection.Listener(("0.0.0.0", port), authkey=key().encode())
        self.joined = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                connection = self.listener.accept()
            except (multiprocessing.AuthenticationError, EOFError, ConnectionError):
                continue            # a wrong key, or not a helper at all
            except OSError:
                return              # closed
            threading.Thread(target=self.greet, args=(connection,), daemon=True).start()

    def greet(self, connection):
        try:
            asked, *details = connection.recv()
            if asked == "next":
                count, = details
                connection.send(self.schedule.next(count, self.crew.playing()))
                connection.close()
                return
            mine, pid, one, two, machine = details
            if mine != version():
                connection.send(("refused", f"the code differs from the trainer's ({mine} here, {version()} there): "
                                            "git pull on both PCs, then start again"))
                connection.close()
                return
            self.joined += 1
            seed = self.setup["seed"] + 7919 * self.joined
            connection.send(("setup", self.setup["options"], seed, 100 + self.joined, self.setup["weights"],
                             self.setup["env"]))
            status, names = connection.recv()           # the copy is open
            if status != "ok":
                raise RuntimeError(names)
            self.crew.welcome(connection, f"{names} [{machine}]", pair(one, two))
        except Exception:          # anything at all: that helper is let go, the training goes on
            try:
                connection.close()
            except OSError:
                pass

    def close(self):
        self.listener.close()
