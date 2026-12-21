"""A live window on the networks while they fight: what they look at, which units are active, what they want to press.

Started by bot.play (--view, or Ctrl+9 in a fight): one square window for each bot, made to be recorded. Both bots on one
page: http://127.0.0.1:8377 in any browser. To look at a recorded fight instead:

    py -3.13 -m bot.view --demo runs/view-demo.npz runs/champion

The fight program only sends what each bot saw; the networks are worked out again here, in a program of its own with low
priority, so looking cannot slow the bot down. The page is only served to this PC.
"""
import argparse
import ctypes
import ctypes.wintypes
import http.server
import json
import os
import pathlib
import socket
import struct
import subprocess
import threading
import time
import webbrowser

if __name__ == "__main__":          # before numpy: spread over all cores, these small sums cost 26 times as much
    for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np

from . import fight, reads
from .model import CLIP, EMBED, Fast, times

PORT = 8377
PAGE = pathlib.Path(__file__).with_name("view.html")
SHARED = {"/*PANEL_CSS*/": "panel.css", "/*PANEL_JS*/": "panel.js"}      # the picture of one network, also on the training page
SENT = fight.OBS + fight.NOTES + fight.MORE + fight.TIMING + fight.SHOTS       # inputs of the newest networks; the old move list comes after them

N = fight.PLAYER_FEATURES
FAMILIES = {                    # the button choices, in kinds a person would name
    "Only move or wait": ["no button"],
    "Normal attacks": ["A", "B", "C", "hold A", "hold B", "hold C"],
    "Specials": [m + b for m in ("236", "214", "623", "22") for b in "ABC"],
    "Dash or back-dash": ["dash", "back-dash"],
    "Block": ["block high", "block low"],
    "Shield": ["shield", "hold D"],
    "Throw": ["A+shield"],
    "Heat or arc drive": ["heat", "236B+C"],
    "Other button pairs": ["A+B", "B+C", "C+shield"],
}
FAMILY = {name: [fight.NAMES_OF_BUTTONS.index(b) for b in buttons] for name, buttons in FAMILIES.items()}


def groups(known=fight.OBS):
    """{what a person would call it: rows of the network's input}. Every input is in one group. known: how many numbers about
    the fight the network reads; what it knows of both moves comes after those."""
    place = [i for i, at in enumerate(_order()) if at in (0x64, 0x68)]
    own, other = list(range(N)), list(range(N, 2 * N))
    position = [i for i in place] + [N + i for i in place]
    extra = 2 * N
    shots = extra + fight.EXTRA
    gauges = fight.HISTORY_AT - fight.GAUGES
    groups = {"Its own state": [i for i in own if i not in position],
              "The opponent's state": [i for i in other if i not in position],
              "Its own current move": list(range(known, known + EMBED)),
              "The opponent's current move": list(range(known + EMBED, known + 2 * EMBED)),
              "Distance and position": position + list(range(extra, shots)) + [fight.OBS - 2, fight.OBS - 1],
              "Shots and effects": list(range(shots, gauges)),
              "Meter, moon gauge and Heat": list(range(gauges, fight.HISTORY_AT)) + list(range(min(known, fight.OBS + fight.NOTES), known)),
              "Health and rounds won": [fight.OBS - 4, fight.OBS - 3],
              "Its own last 4 choices": list(range(fight.HISTORY_AT, fight.OBS - 4))}
    if known > fight.OBS:
        groups["The opponent's habits"] = list(range(fight.OBS, fight.OBS + fight.NOTES - 2))
        groups["Health and rounds won"] += [fight.OBS + fight.NOTES - 2, fight.OBS + fight.NOTES - 1]
    return {name: np.array(rows) for name, rows in groups.items()}


def _order():
    """Where each state feature comes from in the player record, in the order look() writes them."""
    return [f["at"] for kind in ("int", "float", "byte") for f in fight.FIELDS if f["kind"] == kind]



def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


class Lens:
    """Looks into one network."""

    def __init__(self, net):
        self.net = net
        self.groups = groups(len(net.mean))
        first, last = net.body[0][0], net.button[0]         # [inputs, units], [units, buttons]
        # Units in the order they are drawn: by the kind of input they have the strongest connections to, and, for the
        # last layer, by the kind of button they push for most.
        hears = np.stack([np.sqrt((first[rows] ** 2).mean(0)) for rows in self.groups.values()])
        pushes = np.stack([last[:, rows].mean(1) - last.mean(1) for rows in FAMILY.values()])
        self.kind = [hears.argmax(0)] + [None] * (len(net.body) - 2) + [pushes.argmax(0)]
        self.kind = [np.zeros(len(b), int) if kind is None else kind for kind, (_, b) in zip(self.kind, net.body)]
        self.order = [np.argsort(kind, kind="stable").tolist() for kind in self.kind]
        self.top = [np.full(len(b), 1e-6) for _, b in net.body]         # the most each unit has been active so far

    def about(self):
        """What does not change during a fight."""
        names = [list(self.groups)] + [["-"]] * (len(self.net.body) - 2) + [list(FAMILY)]
        return {"kinds": [{"names": name, "of": kind[order].tolist()} for name, kind, order in zip(names, self.kind, self.order)]}

    def look(self, obs, frames, lean=None, why=True, memory=None):
        """One decision of one bot. obs and frames as the bot got them, lean as Adapter.lean gave it. why: also work out what
        the choice depends on, which is most of the work. memory: what the network remembered before this decision."""
        asked_for = self.groups if why else {}
        net = self.net
        known = len(net.mean)
        if len(obs) < known:
            raise ValueError(f"this bot reads {known} numbers about the fight, but only {len(obs)} came")
        x = np.clip((obs[:known] - net.mean) / net.std, -CLIP, CLIP)
        x = np.concatenate([x, net.frames[frames[:2]].ravel()])
        # The same moment again, each time with one kind of input made ordinary: its average, or a player standing still.
        rows = np.repeat(x[None], 1 + len(asked_for), 0)
        for at, (name, group) in enumerate(asked_for.items(), 1):
            rows[at, group] = 0
            for who, move in enumerate(("Its own current move", "The opponent's current move")):
                if name == move:
                    rows[at, group] = net.frames[frames[who] // fight.PATTERNS * fight.PATTERNS]
        if net.reads_list:                      # what the move list adds stays the same in every row
            from .model import ENTRY, QUESTIONS
            asked = (times(x[None], net.ask[0]) + net.ask[1]).reshape(QUESTIONS, ENTRY)
            found = net.read(obs[known:], frames[2:], asked) if len(obs) - known == fight.SEEN - fight.OBS else np.zeros(len(net.body[0][0]) - len(x), np.float32)
            rows = np.concatenate([rows, np.repeat(found[None], len(rows), 0)], 1)
        layers = []
        for weight, bias in net.body:
            rows = np.maximum(rows @ weight + bias, 0)
            layers.append(rows[0])
        names, more = list(asked_for), {}
        if getattr(net, "remembers", 0):
            before = np.zeros(net.remembers, np.float32) if memory is None or len(memory) != net.remembers else memory
            now = net.step(rows, np.repeat(before[None], len(rows), 0))
            alone, rows = rows[:1], rows + now @ net.recall
            guess = softmax(rows[0] @ net.guess[0] + net.guess[1])
            more = {"recall": np.round(np.abs(now[0]) * 99).astype(int).tolist(),
                    "expects": {name: round(float(p), 4) for name, p in zip(reads.NEXT, guess)}}
            if why:                             # and once more as if it remembered nothing of this match
                empty = net.step(alone, np.zeros((1, net.remembers), np.float32))
                rows = np.concatenate([rows, alone + empty @ net.recall])
                names.append("Its own memory")
        direction, button = rows @ net.direction[0] + net.direction[1], rows @ net.button[0] + net.button[1]
        missing = len(fight.BUTTONS) - button.shape[1]          # choices this network is too old to know
        if missing:
            button = np.concatenate([button, np.full((len(button), missing), -1e9, button.dtype)], 1)
        if lean is not None:
            direction, button = direction + lean[0], button + lean[1]
        direction, button = softmax(direction), softmax(button)
        changed = (np.abs(direction[1:] - direction[0]).sum(1) + np.abs(button[1:] - button[0]).sum(1)) / 4
        out = []
        for layer, top, order in zip(layers, self.top, self.order):
            np.maximum(top * 0.9995, layer, out=top)
            out.append(np.round(layer / np.maximum(top, 0.05) * 99).astype(int)[order].tolist())
        return {"direction": [round(float(p), 4) for p in direction[0]], "button": [round(float(p), 4) for p in button[0]],
                "families": {name: round(float(button[0, rows].sum()), 4) for name, rows in FAMILY.items()},
                "value": round(float((rows[:1] @ net.value[0] + net.value[1])[0, 0]), 4),
                "matters": {name: round(float(v), 5) for name, v in zip(names, changed)}, "layers": out, **more}


# --- from the fight program to this one ----------------------------------------------------------------------------------

def pack(info, arrays):
    head = json.dumps([info, [[name, a.dtype.str, a.shape] for name, a in arrays.items()]]).encode()
    return struct.pack("<I", len(head)) + head + b"".join(a.tobytes() for a in arrays.values())


def unpack(data):
    size = struct.unpack_from("<I", data)[0]
    info, shapes = json.loads(data[4:4 + size])
    at, arrays = 4 + size, {}
    for name, kind, shape in shapes:
        count = int(np.prod(shape))
        arrays[name] = np.frombuffer(data, kind, count, at).reshape(shape)
        at += arrays[name].nbytes
    return info, arrays


class Feed:
    """The fight program's side. Sends and forgets: if nobody looks, or something is wrong, the fight goes on."""

    def __init__(self, port=PORT):
        self.to, self.socket = ("127.0.0.1", port), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)

    def send(self, info, arrays):
        try:
            self.socket.sendto(pack(info, arrays), self.to)
        except (OSError, TypeError, ValueError):
            pass


# --- the window ----------------------------------------------------------------------------------------------------------

class Board:
    """The newest picture, for every page that is open."""

    def __init__(self):
        self.ready, self.number, self.text = threading.Condition(), 0, ""
        self.wanted = 0.0               # when a page last asked for it

    def put(self, picture):
        with self.ready:
            self.number, self.text = self.number + 1, json.dumps(picture)
            self.ready.notify_all()

    def after(self, number):
        with self.ready:
            self.ready.wait_for(lambda: self.number != number, 5)
            return self.number, self.text


class Viewer:
    def __init__(self, board):
        self.board, self.lenses, self.used = board, {}, {}

    def lens(self, side, path, stamp):
        if self.used.get(side) != (path, stamp):
            import torch
            from .model import load
            self.lenses[side] = Lens(Fast(load(path)["policy"]))
            self.used[side] = (path, stamp)
        return self.lenses[side]

    def show(self, info, arrays):
        picture = {key: info.get(key) for key in ("names", "watching", "level", "lives")}
        picture["bots"] = []
        for bot in info["bots"]:
            side = bot["side"]
            lens = self.lens(side, bot["path"], bot["stamp"])
            lean = (arrays["lean_d"], arrays["lean_b"]) if bot.get("leaning") else None
            seen = lens.look(arrays["obs"][side], arrays["frames"][side], lean, memory=arrays.get(f"memory{side}"))
            picture["bots"].append({**{k: v for k, v in bot.items() if k != "path"}, **seen, **lens.about()})
        self.board.put(picture)


def screens():
    """[(left, top, right, bottom, the main one?)] without the taskbar."""
    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("all", ctypes.wintypes.RECT), ("free", ctypes.wintypes.RECT), ("flags", ctypes.c_uint)]

    found, user = [], ctypes.windll.user32
    kind = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ssize_t)

    def visit(screen, *_):
        info = Info(ctypes.sizeof(Info))
        user.GetMonitorInfoW(ctypes.c_void_p(screen), ctypes.byref(info))
        free = info.free
        found.append((free.left, free.top, free.right, free.bottom, bool(info.flags & 1)))
        return 1

    user.EnumDisplayMonitors(None, None, kind(visit), 0)
    return found


def places(sides, screens):
    """[(x, y, width, height)]: squares next to each other, on a screen the game does not fill if there is one."""
    left, top, right, bottom, _ = min(screens, key=lambda screen: screen[4])
    size = min((right - left) // len(sides), bottom - top - 40, 960)
    return [(left + at * size, top, size, size) for at in range(len(sides))]


def browser():
    """Edge or Chrome: both can show a page as a plain window, without tabs and address bar."""
    for path in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if pathlib.Path(path).exists():
            return pathlib.Path(path)
    return None


def open_windows(sides, port):
    program = browser()
    if program is None:
        for side in sides:
            webbrowser.open(f"http://127.0.0.1:{port}/#player={side + 1}")
        return
    for side, (x, y, width, height) in zip(sides, places(sides, screens())):
        # A profile of its own for each: only then are size and place kept to, and the flags used. Covered windows
        # normally stop drawing, which would freeze them in a recording.
        profile = pathlib.Path(__file__).resolve().parents[1] / "runs" / f"view-window-{side + 1}"
        subprocess.Popen([str(program), f"--app=http://127.0.0.1:{port}/#player={side + 1}", f"--user-data-dir={profile}",
                          f"--window-position={x},{y}", f"--window-size={width},{height}", "--no-first-run", "--no-default-browser-check",
                          "--guest", "--disable-extensions", "--disable-sync",         # else Edge signs in and opens the extensions' pages
                          "--disable-features=CalculateNativeWinOcclusion", "--disable-backgrounding-occluded-windows",
                          "--disable-renderer-backgrounding"])


def page(file=PAGE):
    text = file.read_text(encoding="utf-8")
    for mark, name in SHARED.items():
        text = text.replace(mark, PAGE.with_name(name).read_text(encoding="utf-8"))
    return text.replace("/*BUTTONS*/[]", json.dumps(fight.NAMES_OF_BUTTONS)).replace("/*FAMILY*/{}", json.dumps(FAMILIES)).encode()


def serve(board, port):
    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] == "/":
                body = page()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                number = 0
                try:
                    while True:
                        new, text = board.after(number)
                        self.wfile.write(f"data: {text}\n\n".encode() if new != number else b": still here\n\n")
                        self.wfile.flush()
                        number = new
                except OSError:
                    pass                        # the page was closed
            else:
                self.send_error(404)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()


def demo(viewer, recorded, folder):
    """A recorded fight at normal speed, with the network saying what it would do in each player's place."""
    from . import match_list, play, reads
    data, path = np.load(recorded), play.choose(folder=folder)
    rng, net = np.random.default_rng(0), None
    names = [play.NAMES.get(int(c), f"character #{c}") for c in data["characters"]]
    seen = np.pad(data["obs"], ((0, 0), (0, 0), (0, SENT - data["obs"].shape[2])))      # recorded before the habits
    while True:
        books = [play.Watcher(me=side) for side in (0, 1)]
        for obs, frames, lives, row in zip(seen, data["frames"], data["lives"], data["record"]):
            started, bots, minds = time.time(), [], {}
            shares = [life / 12000 for life in lives]
            for side, book in enumerate(books):
                moves, shields, x, y = ([int(row[w]), int(row[4 + w])] for w in range(4))
                book.list.add(book.reader.see(moves, shields, x, y), moves[side], [shares[side], shares[1 - side]])
                if net is None:
                    net = viewer.lens(0, str(path), 0).net
                d, b, _, _ = net.act(obs[side:side + 1], frames[side:side + 1], rng)
                bots.append({"side": side, "path": str(path), "stamp": 0, "network": "RECORDED FIGHT", "chose": [int(d[0]), int(b[0])],
                             "free": True, "memory": book.page(), "trying": [], "leaning": False})
                if net.remembers:
                    minds[f"memory{side}"] = net.before[0]
            viewer.show({"names": names, "watching": True, "level": 5, "lives": shares, "bots": bots}, {"obs": obs, "frames": frames, **minds})
            time.sleep(max(0, 1 / 15 - (time.time() - started)))


def wanted(data):
    """A request to open windows, not just another picture."""
    return "open" in unpack(data)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--parent", type=int, help="close when this program ends")
    parser.add_argument("--demo", nargs=2, type=pathlib.Path, help="recorded fight, and the folder of the network to look at")
    parser.add_argument("--windows", default="", help="open a window for these players, such as 12 for both")
    parser.add_argument("--only-open", action="store_true", help="open the windows of a fight that is being shown, or say there is none")
    args = parser.parse_args()
    board = Board()
    listen = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        listen.bind(("127.0.0.1", args.port))
        serve(board, args.port)
        running = False
        if args.only_open:
            raise SystemExit("No fight is being shown. Start one first: Watch two Melty bots, or Ctrl+9 in a fight.")
    except OSError:
        running = True                          # a fight is being shown already: only open its windows
    if args.windows:
        open_windows([int(player) - 1 for player in args.windows], args.port)
    if running:
        raise SystemExit(0 if args.windows else "a fight is being shown already")
    viewer = Viewer(board)
    if args.demo:
        demo(viewer, *args.demo)
    from . import play
    listen.settimeout(2)
    while args.parent is None or play.alive(args.parent):
        try:
            data = listen.recv(65535)
            listen.setblocking(False)
            try:
                while not wanted(data):
                    data = listen.recv(65535)           # only the newest matters
            except OSError:
                pass
            listen.settimeout(2)
        except OSError:
            continue
        try:
            info, arrays = unpack(data)
            if "open" in info:
                open_windows(info["open"], args.port)
            else:
                viewer.show(info, arrays)
        except Exception as problem:            # a network file just being replaced: the next one will do
            print("skipped one:", problem, flush=True)
            board.put({"problem": f"{type(problem).__name__}: {problem}"})      # said in the window: else it just stays empty


if __name__ == "__main__":
    main()
