"""The window on a training: every character's network at work, win rates, and what got better. Desktop: "Watch the training".

    py -3.13 -m bot.progress_view            or, when it is open already, http://127.0.0.1:8378 in any browser

bot/pulse.py is the other end. All games of a run train one network; what differs is the character it plays and against whom,
so a "seat" here is one character in one game, named "game-player", such as 3-0. The page is only served to this PC.
"""
import argparse
import http.server
import io
import json
import os
import pathlib
import re
import socket
import subprocess
import threading
import time
import urllib.parse

if __name__ == "__main__":          # before numpy: spread over all cores, these small sums cost 26 times as much
    for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np

from . import fight, habits, play, pulse, reads, view

PORT = 8378
PAGE = pathlib.Path(__file__).with_name("training.html")
RUNS = pathlib.Path(__file__).resolve().parents[1] / "runs"
DRILLS = {"idle", "mash", "rush", "guard", "jump"}          # bot/styles.py ALL: one kind of opponent here
FIXED = {"cpu", "bot", "you", "strings", "scripts", "turtle", "anchor"}     # these do not get better along with the network
RECENT = 100            # fights a win rate is taken over
STRETCH = 600           # seconds at the start and at the end that "improved" compares
ENOUGH = 20             # fights in each of those stretches, or it says nothing
POINTS = 30             # in the line of a win rate
ORDER = 300             # seconds the units keep their place in the picture
QUIET = 180             # seconds without any page before this program ends


def read_pair(pair):
    """"saber (#12) vs aoko (#15)" -> ["Saber", "Aoko"]"""
    return [play.NAMES.get(int(number), name) for name, number in re.findall(r"(?:^| vs )(.+?) \(#(\d+)\)", pair)]


class Fights:
    """runs/<run>/fights.jsonl, read further each time."""

    def __init__(self, file):
        self.file, self.at, self.rows = file, 0, []

    def read(self):
        if self.file.exists():
            with open(self.file, "rb") as lines:
                lines.seek(self.at)
                new = lines.read()
            whole = new.rfind(b"\n") + 1            # the last line may be half written
            self.at += whole
            self.rows += [json.loads(line) for line in new[:whole].splitlines() if line.strip()]
        return self.rows


def seats(rows):
    """{"game-player": {"name", "other", "t", "won", "lead", "kind", "hit", "swinging"}} with one entry a fight the network
    learned from in that seat."""
    out = {}
    for row in rows:
        names = read_pair(row["pair"])
        both = row["against"] == "self"
        for side in (0, 1):
            seat = out.setdefault(f"{row['game']}-{side}", {"name": names[side], "other": names[1 - side], "game": row["game"],
                                                           "side": side, "rows": []})
            if both or side == row["side"]:
                won = 0.5 if row["won"] is None else row["won"] if side == row["side"] else 1 - row["won"]
                kind = "scripts" if row["against"] in DRILLS else row["against"]
                seat["rows"].append((row["t"], won, row["lives"][side] - row["lives"][1 - side], kind, row["hit"][side],
                                     row["swinging"][side]))
    return out


def improved(rows, end):
    """(change in win rate, how far off that may be) from the first minutes to the last, or None. Only against opponents that
    stay the same, and kind by kind: meeting more hard ones later is not getting worse."""
    stretch = min(STRETCH, end / 2)
    change = weight = noise = 0.0
    count = [0, 0]
    for kind in sorted({row[3] for row in rows} & FIXED):
        first = [row[1] for row in rows if row[3] == kind and row[0] <= stretch]
        last = [row[1] for row in rows if row[3] == kind and row[0] > end - stretch]
        if first and last:
            w = len(first) * len(last) / (len(first) + len(last))
            p = (sum(first) + sum(last) + 1) / (len(first) + len(last) + 2)
            change += w * (np.mean(last) - np.mean(first))
            noise += w * w * p * (1 - p) * (1 / len(first) + 1 / len(last))
            weight += w
            count[0] += len(first)
            count[1] += len(last)
    if min(count) < ENOUGH:
        return None
    return round(change / weight, 4), round(1.96 * noise ** 0.5 / weight, 4)


def summary(rows, end):
    """What the page says about one seat, or about all of them together."""
    others = [row for row in rows if row[3] != "self"]      # against itself it always wins half
    recent, lately = others[-RECENT:], rows[-RECENT:]
    mean = lambda values: round(float(np.mean(values)), 4) if values else None
    line = []
    if others and end > 0:
        step = end / POINTS
        for at in range(POINTS):
            part = [row[1] for row in others if at * step < row[0] <= (at + 1) * step]
            if part:
                line.append([round((at + 1) * step / 60, 1), mean(part), len(part)])
    kinds = {}
    for kind in sorted({row[3] for row in rows}):
        part = [row for row in rows if row[3] == kind]
        kinds[kind] = {"fights": len(part), "won": mean([row[1] for row in part[-RECENT:]]), "of": len(part[-RECENT:])}
    hit = sum(row[4] for row in lately)
    return {"fights": len(rows), "won": mean([row[1] for row in recent]), "of": len(recent), "lead": mean([row[2] for row in recent]),
            "improved": improved(others, end), "line": line, "kinds": kinds,
            "swinging": round(sum(row[5] for row in lately) / hit, 4) if hit else None}


def stats(rows):
    end = rows[-1]["t"] if rows else 0
    found = seats(rows)
    every = sorted((row for seat in found.values() for row in seat["rows"]), key=lambda row: row[0])
    total = summary(every, end)
    total["fights"] = len(rows)
    if every:                       # one character's hundred fights are many; for all together take as many of each
        recent = [row for row in every if row[3] != "self"][-RECENT * 4:]
        total.update(won=round(float(np.mean([row[1] for row in recent])), 4) if recent else None, of=len(recent))
    return {"minutes": round(end / 60, 1), "seconds": end, "all": total,
            "seats": {key: {**{k: seat[k] for k in ("name", "other", "game", "side")}, **summary(seat["rows"], end)}
                      for key, seat in found.items()}}


def noticed(obs, known):
    """The strongest habits of the opponent that the network is being shown, in words."""
    if known < fight.OBS + fight.NOTES:
        return []
    shares = obs[fight.OBS:fight.OBS + habits.HABITS]
    best = [int(at) for at in np.argsort(-shares)[:5] if shares[at] >= 0.3]
    return [[*habits.NAMES[at].split(": "), round(float(shares[at]), 2)] for at in best]


def posture(move, height):
    """What a player is doing, in a word."""
    if reads.hurt(move):
        return "Knocked down" if move in reads.LYING else "Hit"
    for word, kind in (("Getting up", reads.UP | reads.RISEN), ("Blocking", set(reads.BLOCKING)), ("Shield", reads.SHIELDS),
                       ("Heat", set(range(75, 79))), ("Throw", reads.THROWS), ("Dash", reads.DASHES | reads.BACK_DASHES),
                       ("Shield counter", set(reads.SHIELD_COUNTERS))):
        if move in kind:
            return word
    return "Attack" if reads.attacking(move) else "In the air" if height else ""


def replay(file, seat, lens):
    """A whole fight for the page: every decision with what the network made of it. lens: a fresh one, not the live one."""
    data = np.load(file)
    about, side, steps = json.loads(str(data["about"])), int(seat[-1]), []
    memories = data["memory"] if "memory" in data else [None] * len(data["obs"])
    for memory, obs, frames, actions, lives, bodies in zip(memories, *(data[key] for key in ("obs", "frames", "actions", "lives", "bodies"))):
        seen = lens.look(obs, frames, memory=memory)
        steps.append({**seen, "chose": actions[side].tolist(), "noticed": noticed(obs, len(lens.net.mean)),
                      "lives": [round(float(lives[who]), 3) for who in (side, 1 - side)],
                      "bodies": [[int(bodies[who][0]), -int(bodies[who][1]), posture(int(bodies[who][2]), int(bodies[who][1]))]
                                 for who in (side, 1 - side)]})
    names = [play.NAMES.get(number, name) for number, name in zip(about["characters"], about["names"])]
    winner = about["winner"]
    return {"against": "scripts" if about["against"] in DRILLS else about["against"], "names": [names[side], names[1 - side]],
            "won": None if winner is None else winner == side, "pace": fight.REPEAT / 60, "steps": steps, **lens.about()}


FOLLOW_AFTER = 30       # seconds without pictures before the window follows another run (two training at once: 44.6 GB leak)


class Room:
    """Everything the pages ask for."""

    def __init__(self, runs=RUNS):
        self.runs, self.lock, self.told = runs, threading.Lock(), None
        self.pictures, self.doing, self.run = {}, {}, None      # newest picture of every game; what the run does right now
        self.boards = {"all": view.Board()}
        self.files, self.made = {}, {}
        self.lens, self.stamp, self.ordered = None, None, 0.0
        self.asked, self.drawn, self.seats = time.time(), {}, {}

    # --- from the training ---

    def hear(self, data):
        info, arrays = view.unpack(data)
        with self.lock:
            if info["run"] != self.run:
                if self.run and time.time() - self.doing.get("at", 0) < FOLLOW_AFTER:
                    return                              # another run that trains at the same time: keep this one
                self.run, self.pictures, self.lens, self.stamp = info["run"], {}, None, None
                self.drawn, self.seats = {}, {}
            if "doing" in info:
                self.doing = {"doing": info["doing"], "games": info.get("games"), "at": time.time(), "since": time.time()}
            else:
                self.pictures[info["game"]] = (info, arrays, time.time())
                if self.doing.get("doing") != "playing":        # opened in the middle of it
                    self.doing = {**self.doing, "doing": "playing", "since": time.time()}
                self.doing["at"] = time.time()

    # --- the networks ---

    def network(self):
        """The network as it is now. Its units keep their place and their brightness for a while when a newer one comes."""
        folder = self.runs / self.run
        file = next((folder / name for name in ("pulse.pt", "latest.pt") if (folder / name).exists()), None)
        if file is None:
            return None
        stamp = file, file.stat().st_mtime
        if stamp != self.stamp:
            import torch
            from .model import Fast
            new = view.Lens(Fast(torch.load(file, weights_only=False, map_location="cpu")["policy"]))
            if self.lens is not None:
                new.top = self.lens.top
                if time.time() - self.ordered < ORDER:
                    new.kind, new.order = self.lens.kind, self.lens.order
            if self.lens is None or new.order is not self.lens.order:
                self.ordered = time.time()
            self.lens, self.stamp = new, stamp
        return self.lens

    def draw(self):
        """The pictures that came since the last time, for the pages that are open. Only those: a page blends from one to the next."""
        with self.lock:
            pictures = {game: one for game, one in self.pictures.items() if self.drawn.get(game) != one[2]}
            doing, run, seats = dict(self.doing), self.run, self.seats
            self.drawn.update({game: one[2] for game, one in pictures.items()})
        out = {"run": run, "doing": doing.get("doing") if time.time() - doing.get("at", 0) < 60 else None, "seats": seats,
               "since": doing.get("since")}
        if not pictures and (out["run"], out["doing"], out["since"]) == self.told:
            return
        self.told = out["run"], out["doing"], out["since"]
        lens = self.network() if pictures else None
        for game, (info, arrays, at) in pictures.items():
            names = [play.NAMES.get(number, name) for number, name in zip(info["characters"], info["names"])]
            for side in (0, 1):
                key = f"{game}-{side}"
                learns = info["side"] is None or info["side"] == side
                seat = {"n": at, "replays": info.get("replays", False), "name": names[side], "other": names[1 - side], "game": game, "side": side, "learns": learns,
                        "against": "scripts" if info["against"] in DRILLS else info["against"],
                        "lives": [info["lives"][side], info["lives"][1 - side]], "score": [info["score"][side], info["score"][1 - side]]}
                if learns and lens:
                    detail = key in self.boards and time.time() - self.boards[key].wanted < 10
                    seen = lens.look(arrays["obs"][side], arrays["frames"][side], why=detail,
                                     memory=arrays["memory"][side] if "memory" in arrays else None)
                    if detail:
                        self.boards[key].put({**seat, **seen, **lens.about(), "chose": info["chose"][side],
                                              "noticed": noticed(arrays["obs"][side], len(lens.net.mean))})
                    seat.update(units=[seen["layers"][0], seen["layers"][-1]], value=seen["value"])
                elif key in self.boards:
                    self.boards[key].put(seat)
                out["seats"][key] = seat
        self.boards["all"].put(out)

    # --- for the pages ---

    def board(self, key):
        self.asked = time.time()
        board = self.boards.setdefault(key, view.Board())
        board.wanted = time.time()
        return board

    def replay(self, seat, wait=45):
        """The next whole fight of this seat, or why there is none. The training writes it when it sees the .want file."""
        with self.lock:
            run, live = self.run, self.seats.get(seat)
            playing = self.doing.get("doing") != "finished" and time.time() - self.doing.get("at", 0) < 60
        if not (run and live and playing and live.get("replays")):
            return {"problem": "This run cannot give replays. Runs started from now on can, while they are training."}
        want = self.runs / run / f"replay-{seat}.want"
        done = want.with_suffix(".npz")
        done.unlink(missing_ok=True)
        want.touch()
        end = time.time() + wait
        while time.time() < end and not done.exists():
            self.asked = time.time()
            time.sleep(0.1)
        if not done.exists():
            want.unlink(missing_ok=True)
            return {"problem": "No fight of this character came in time. Try again."}
        import torch
        from .model import Fast
        for _ in range(20):
            try:
                net = Fast(torch.load(self.runs / run / "pulse.pt", weights_only=False, map_location="cpu")["policy"])
                return replay(io.BytesIO(done.read_bytes()), seat, view.Lens(net))
            except OSError:                     # just being replaced
                time.sleep(0.1)
        return {"problem": "The fight could not be read. Try again."}

    def names(self):
        """Every run that kept a diary, newest first."""
        found = sorted(self.runs.glob("*/fights.jsonl"), key=lambda file: -file.stat().st_mtime)
        title = lambda folder: (folder / "title.txt").read_text(encoding="utf-8").strip() if (folder / "title.txt").exists() else folder.name
        from bot import hub, play
        try:
            testing = hub.checkpoint_testing(play.python_programs(), self.runs)
        except Exception:
            testing = None
        return [{"run": file.parent.name, "title": title(file.parent), "live": file.parent.name == self.run
                 and time.time() - self.doing.get("at", 0) < 60 and self.doing.get("doing") != "finished",
                 "checkpoint": file.parent.name == testing} for file in found]

    def stats(self, run):
        self.asked = time.time()
        known = {row["run"] for row in self.names()}
        if run not in known:
            return {"minutes": 0, "all": None, "seats": {}}
        with self.lock:
            made, result = self.made.get(run, (0, None))
            if time.time() - made > 2.5:
                file = self.runs / run / "fights.jsonl"
                result = stats(self.files.setdefault(run, Fights(file)).read())
                result["written"] = file.stat().st_mtime         # so long ago it had trained this long: the page's clock
                self.made[run] = time.time(), result
            return result


def serve(room, port):
    class Page(http.server.BaseHTTPRequestHandler):
        def give(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            asked = dict(urllib.parse.parse_qsl(url.query))
            if url.path == "/":
                self.give(view.page(PAGE), "text/html; charset=utf-8")
            elif url.path == "/runs.json":
                self.give(json.dumps(room.names()).encode())
            elif url.path == "/stats.json":
                self.give(json.dumps(room.stats(asked.get("run"))).encode())
            elif url.path == "/replay.json" and re.fullmatch(r"\d+-[01]", asked.get("seat", "")):
                self.give(json.dumps(room.replay(asked["seat"])).encode())
            elif url.path == "/events" and re.fullmatch(r"all|\d+-[01]", asked.get("seat", "all")):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                number = 0
                try:
                    while True:
                        new, text = room.board(asked.get("seat", "all")).after(number)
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
    return server


def open_window(port):
    program, url = view.browser(), f"http://127.0.0.1:{port}/"
    if program is None:
        import webbrowser
        return webbrowser.open(url)
    subprocess.Popen([str(program), f"--app={url}", f"--user-data-dir={RUNS / 'view-window-training'}", "--window-size=1500,950",
                      "--no-first-run", "--no-default-browser-check", "--guest", "--disable-extensions", "--disable-sync"])


def listen(room, ear):
    while True:
        try:
            room.hear(ear.recv(65535))
        except (OSError, ValueError, KeyError):
            continue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true", help="only serve the page")
    args = parser.parse_args()
    ear = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ear.bind(("127.0.0.1", pulse.PORT))
    except OSError:
        return args.no_window or open_window(PORT)          # it runs already
    room = Room()
    serve(room, PORT)
    if not args.no_window:
        open_window(PORT)
    threading.Thread(target=listen, args=(room, ear), daemon=True).start()
    while time.time() - room.asked < QUIET:
        began = time.time()
        try:
            room.draw()
        except Exception as problem:                # the network file just being replaced: the next one will do
            room.boards["all"].put({"run": room.run, "doing": None, "seats": {}, "problem": f"{type(problem).__name__}: {problem}"})
        time.sleep(max(0.01, 0.06 - (time.time() - began)))


if __name__ == "__main__":
    main()
