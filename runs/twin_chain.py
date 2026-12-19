"""The training loop from 17.1 M on (2026-12-18 09:00), after runs/fast_chain_gpu.py. Three fixes the user asked for:

1. Run-to-run spread. The next 3 million are trained three times from the same 17.1 M start: runs/reads-fast (seed 1) and
   runs/reads-twin (seed 2) with the same settings, and runs/reads-long (seed 3) with longer memory slices. How far the two
   twins land apart is how far two runs differ by luck alone; later comparisons are read against it.
4. Keep the best, not the latest. Every snapshot's matches against habits2 are kept in runs/ratings.json and pooled when it
   is measured again. At every checkpoint the new snapshot and the best so far play the same matches, and the best snapshot
   becomes <folder>/best.pt, which the app (bot/play.py, bot/hub.py) already plays before latest.pt.
5. Longer memory slices: 512 decisions (34 s) instead of 128 (8.5 s), kept unless reads-long is worse than both twins by more
   than the twins differ.

Then the best of the three goes on 3 million at a time (from 09:20, the user: "switch to the 100M cap ... and use the better
stopping rule"): a checkpoint is improving when its snapshot becomes the best so far (pooled), or the win rate against habits2
rises at least 0.5 points per 3 million over the last 4 checkpoints (12 million, so luck mostly averages out). It stops after
3 checkpoints in a row without either (9 million), or at 100 million in all. The 3-million snapshots keep best.pt fine-grained.
Then the best version is measured against habits2 and the copy of the user (no memory-fast catch-up: the user, 2026-12-18).
From 10:10 (the user, "Yes, build it"): the best of the three goes on in runs/reads-shots instead, started from it with the
new shots inputs (fight.shots: the other player's attacks first, frames out, a code per shot; zero weights to begin with),
and the long-range starts (train.KEEP_ZONING). Every checkpoint also plays 20 matches of Akiha against the user's Aoko copy
(runs/projectiles/probe.py: damage taken from range and how much of it is blocked; before: 67% from range, 20% blocked).
From the 3 M checkpoint of runs/reads-shots on (the user, "do it!"): train --danger, a side task that foresees an attack
reaching it within half a second (reads.danger), so the shots inputs get a direct lesson.
Its state is in runs/twin-chain.json, so it carries on where it was if started again.
"""
import os
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
GAME = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))
STEP, LIMIT, PATIENCE, RISING = 3_000_000, 100_000_000, 3, 0.5
RIVALS = ["--rivals", "runs/habits2/latest.pt", "runs/you/latest.pt"]
GPU_PYTHON = str(ROOT / ".venv-gpu" / "Scripts" / "python.exe")
STATE, RATINGS = RUNS / "twin-chain.json", RUNS / "ratings.json"
SHORT, LONG = 128, 512
TWINS = [("reads-fast", 1, SHORT, None), ("reads-twin", 2, SHORT, "Reads bot, twin run (same settings, other luck)"),
         ("reads-long", 3, LONG, "Reads bot, longer memory slices (34 s)")]
# Measured before this loop, 360 matches each against habits2 on the 12 matchups (runs/fast-chain*.out)
EARLIER = {"runs/reads/at-11m.pt": 44.2, "runs/reads-fast/at-14.1m.pt": 40.6, "runs/reads-fast/at-17.1m.pt": 45.6}


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(*words):
    say("$ " + " ".join(words))
    python = [GPU_PYTHON] if words[:2] == ("-m", "bot.train") else ["py", "-3.13"]
    out = subprocess.run([*python, "-u", *words], cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if not l.startswith("updates ")]
    print("\n".join(lines[-16:]), flush=True)
    if out.returncode:
        print(out.stderr[-3000:], flush=True)
        raise SystemExit(f"stopped: {' '.join(words[:2])} failed")
    return out.stdout


def load(path, empty):
    return json.loads(path.read_text()) if path.exists() else empty


def keep(path, value):
    path.write_text(json.dumps(value, indent=1))


def decisions(folder):
    return torch.load(RUNS / folder / "latest.pt", weights_only=False)["progress"]["decisions"]


def label(file):
    """As tools/match_test.py names it."""
    path = pathlib.Path(file)
    return path.parent.name if path.stem == "latest" else f"{path.parent.name}/{path.stem}"


def results(text):
    """{name: (won %, matches)} from tools/match_test.py against habits2."""
    return {m.group(1): (float(m.group(2)), int(m.group(3)))
            for m in re.finditer(r"^(\S+) vs habits2: matches won ([\d.]+)% \+-[\d.]+% of (\d+)", text, re.M)}


def pool(ratings, file, rate, matches):
    """Adds matches to what is known of a snapshot. ratings: {file: [won, matches]}."""
    won, had = ratings.get(file, [0.0, 0])
    ratings[file] = [won + rate / 100 * matches, had + matches]


def rate(ratings, file):
    won, matches = ratings[file]
    return 100 * won / matches


def best(ratings):
    return max(ratings, key=lambda file: rate(ratings, file))


def measure(ratings, files):
    """All of them play the same matches against habits2; their results go into ratings. Returns {file: won % this time}."""
    found = results(run("tools/match_test.py", *files, "--against", "runs/habits2/latest.pt", "--matches", "30"))
    now = {}
    for file in files:
        won, matches = found[label(file)]
        pool(ratings, file, won, matches)
        now[file] = won
    keep(RATINGS, ratings)
    return now


def longer_kept(twin_a, twin_b, long):
    """The longer slices stay unless they did worse than both twins by more than the twins differ by luck."""
    return long >= min(twin_a, twin_b) - abs(twin_a - twin_b)


def slope(checks):
    """Points against habits2 gained per 3 million, fitted over the last 4 checkpoints. checks: [(million decisions, won %)]."""
    last = checks[-4:]
    if len(last) < 3:
        return 0.0
    x, y = np.array(last, float).T
    return float(np.polyfit(x, y, 1)[0] * STEP / 1e6)


def flat(new_is_best, rising):
    return not new_is_best and rising < RISING


def snapshot(folder, base):
    at = decisions(folder)
    file = f"runs/{folder}/at-{(base + at) / 1e6:.1f}m.pt"
    if not (ROOT / file).exists():
        shutil.copy(RUNS / folder / "latest.pt", ROOT / file)
    return at, file


def make_best(folder, ratings):
    top = best(ratings)
    shutil.copy(ROOT / top, RUNS / folder / "best.part")
    (RUNS / folder / "best.part").replace(RUNS / folder / "best.pt")
    say(f"best so far: {top} at {rate(ratings, top):.1f}% of {ratings[top][1]} matches -> runs/{folder}/best.pt")


def copy_start(source, folder, title, upto):
    """A new folder that carries on from source's latest.pt, with its log up to there."""
    target = RUNS / folder
    if (target / "latest.pt").exists():
        return
    target.mkdir(exist_ok=True)
    for name in ("pulse.pt", "untrained.pt"):
        if (RUNS / source / name).exists():
            shutil.copy(RUNS / source / name, target / name)
    rows = [l for l in open(RUNS / source / "log.jsonl") if json.loads(l)["decisions"] <= upto]
    (target / "log.jsonl").write_text("".join(rows))
    (target / "title.txt").write_text(title)
    shutil.copy(RUNS / source / "latest.pt", target / "latest.pt")


def train(folder, target, games, seed, stretch, *more):
    if decisions(folder) < target:
        run("-m", "bot.train", f"runs/{folder}", "--unjudged", "--device", "cuda", "--minutes", "1200", "--decisions", str(target),
            "--games", games, "--seed", str(seed), "--stretch", str(stretch), *more, *RIVALS)


def twins(state, ratings, games, base):
    start = decisions("reads-fast")
    if "start" not in state:
        # the run started at 08:53 stopped before its first save: its log rows past 17.1 M go
        log = RUNS / "reads-fast" / "log.jsonl"
        log.write_text("".join(l for l in open(log) if json.loads(l)["decisions"] <= start))
        state["start"] = start
        keep(STATE, state)
    start = state["start"]
    for folder, seed, stretch, title in TWINS:
        if title:
            copy_start("reads-fast", folder, title, start)
    files = []
    for folder, seed, stretch, title in TWINS:
        train(folder, start + STEP, games, seed, stretch)
        files.append(snapshot(folder, base)[1])
    now = measure(ratings, files)
    a, b, long = (now[f] for f in files)
    spread = abs(a - b)
    stretch = LONG if longer_kept(a, b, long) else SHORT
    winner = TWINS[max(range(3), key=lambda i: now[files[i]])][0]
    state.update(spread=spread, stretch=stretch, folder=winner, flat=0, twins=dict(zip(files, (a, b, long))))
    keep(STATE, state)
    say(f"twins {a:.1f}% and {b:.1f}%: two runs of the same settings land {spread:.1f} points apart. Longer slices {long:.1f}% "
        f"-> {'kept' if stretch == LONG else 'dropped'}. Going on with runs/{winner} (best of the three).")


def main():
    games = str(min(12, len((GAME / "copies.txt").read_text().split())))     # 16 copies saturate the 6 cores: 12 train, all measure
    state, ratings = load(STATE, {}), load(RATINGS, {})
    for file, won in EARLIER.items():
        if file not in ratings and (ROOT / file).exists():
            pool(ratings, file, won, 360)
    keep(RATINGS, ratings)
    base = decisions("reads")
    say(f"{games} copies; state {state}")
    if "folder" not in state:
        twins(state, ratings, games, base)
    if "checks" not in state:      # the line this run comes from: 11.1, 14.1, 17.1 M and the best of the three twins
        state["checks"] = [[11.1, "runs/reads/at-11m.pt"], [14.1, "runs/reads-fast/at-14.1m.pt"],
                           [17.1, "runs/reads-fast/at-17.1m.pt"],
                           [(base + decisions(state["folder"])) / 1e6, snapshot(state["folder"], base)[1]]]
        state["flat"] = 0
        keep(STATE, state)
    if not state.get("shots"):
        winner = state["folder"]
        state.update(shots=True, shots_from=winner, base=base + decisions(winner), folder="reads-shots")
        (RUNS / "reads-shots").mkdir(exist_ok=True)
        (RUNS / "reads-shots" / "title.txt").write_text("Reads bot, sees shots (beams, timers, attacks)")
        keep(STATE, state)
        say(f"runs/reads-shots starts from runs/{winner} with the shots inputs")
    if not state.get("held"):
        # 13:15 (the user: Floating Starmine, moon charge, Blowback Edge): the held moves and 421 are new choices, so a new
        # folder again, from the shots run at its checkpoint (tools/discover_moves.py, tools/held_table.py, fight.HELD)
        was = state["folder"]
        state.update(held=True, shots_from=was, base=state.get("base", base) + decisions(was), folder="reads-moves")
        (RUNS / "reads-moves").mkdir(exist_ok=True)
        (RUNS / "reads-moves" / "title.txt").write_text("Reads bot, shots and held moves (Starmine, Blowback Edge)")
        keep(STATE, state)
        say(f"runs/reads-moves starts from runs/{was} with the held moves")
    if not state.get("zoner"):
        # 18:10 (the user: checkpoint now, then the zoner): go on from meter-on, the meter test's winner (84.2% vs 80.8% of 120
        # on Aoko vs Akiha), with meter scoring, 34 s memory slices and zoner practice. It began from reads-moves' 29.2 M best.
        state.update(zoner=True, shots_from="meter-on", base=29_200_000 + decisions("meter-on"), folder="zoner", stretch=512,
                     extra=["--meter", "--zoners"])
        (RUNS / "zoner").mkdir(exist_ok=True)
        (RUNS / "zoner" / "title.txt").write_text("Reads bot, meter scoring, zoner practice")
        keep(STATE, state)
        say("runs/zoner starts from runs/meter-on with meter scoring and zoner practice")
    base = state.get("base", base)
    folder, stretch = state["folder"], state["stretch"]
    make_best(folder, ratings)
    while not state.get("done"):
        new = not (RUNS / folder / "latest.pt").exists()
        was = 0 if new else decisions(folder)
        if base + was >= LIMIT:
            break
        if new:
            run("-m", "bot.train", f"runs/{folder}", "--unjudged", "--device", "cuda", "--minutes", "1200", "--decisions", str(STEP),
                "--games", games, "--seed", "1", "--stretch", str(stretch), "--notes", "--reads", "--zoning", "--danger", "--start", f"runs/{state['shots_from']}",
                *state.get("extra", []), *RIVALS)
        else:
            train(folder, min(was + STEP, LIMIT - base), games, 1, stretch, *(["--zoning", "--danger"] if state.get("shots") else []), *state.get("extra", []))
        at, file = snapshot(folder, base)
        top = best(ratings)
        now = measure(ratings, [file, top])
        if file not in [f for _, f in state["checks"]]:
            state["checks"].append([(base + at) / 1e6, file])
        rising = slope([(m, rate(ratings, f)) for m, f in state["checks"]])
        new_is_best = best(ratings) == file
        state["flat"] = state["flat"] + 1 if flat(new_is_best, rising) else 0
        keep(STATE, state)
        say(f"at {(base + at) / 1e6:.1f} M in all: {now[file]:.1f}% against habits2 (best so far {best(ratings)}, "
            f"{rate(ratings, best(ratings)):.1f}% pooled; runs differ by {state['spread']:.1f} by luck), last 12 M "
            f"{rising:+.1f} points per 3 M -> {'improving' if not state['flat'] else 'flat %d time(s)' % state['flat']}")
        make_best(folder, ratings)
        say(run("runs/projectiles/probe.py", file, "runs/you/latest.pt", "--matches", "20").strip().splitlines()[-1])
        # 2026-12-18: the user's Starmine loop as an opponent (styles.Zoner); train --zoners practises against it
        say(run("runs/projectiles/probe.py", file, "runs/you/latest.pt", "--matches", "10", "--zoner").strip().splitlines()[-1])
        if state["flat"] >= PATIENCE or base + at >= LIMIT:
            say("stopping: " + ("not improving for 9 million" if state["flat"] >= PATIENCE else "100 million reached"))
            break
    state["done"] = True
    keep(STATE, state)
    # No runs/memory-fast catch-up (the user, 2026-12-18: "don't do that comparison"): only the best version, measured.
    for against, matches in (("habits2", "30"), ("you", "10")):
        run("tools/match_test.py", f"runs/{folder}/best.pt", "--against", f"runs/{against}/latest.pt", "--matches", matches)
    run("runs/projectiles/probe.py", f"runs/{folder}/best.pt", "runs/you/latest.pt", "--matches", "40")
    say(f"DONE (two runs of the same settings differ by {state['spread']:.1f} points by luck)")


if __name__ == "__main__":
    main()
