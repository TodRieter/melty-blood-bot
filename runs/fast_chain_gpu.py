"""GPU version (2026-12-18 07:50; no --overlap since 08:00: it made every update start a step behind): the same loop, carried on with training on the graphics card (train --device cuda,
AMD's torch for ROCm in .venv-gpu). Same math, so the checkpoints stay comparable. Baseline from runs/fast-chain.out.

The new setup, after both bots reached 11.1 M on the old one (runs/memory-catch-up.sh) (the user, 2026-12-18).

New setup: 12 copies (the 8, Aoko vs Akiha, and three more with the user's characters), the timers in what the bots see
(fight.timing), and --overlap (the copies play the next batch while the trainer learns).

runs/reads-fast starts from runs/reads at 11.1 M and goes on 3 million at a time while it improves, up to 30 million in all.
After every 3 million: a copy, and 30 matches per matchup against habits2. Improving: beats every earlier checkpoint against
habits2 (the first being runs/reads at 11.1 M measured on the same 12 copies), or the training win rate against others rose
1.5 points over the 3 million before. Stops after two checkpoints in a row without either, or at 30 million. Then
runs/memory-fast (from runs/memory at 11.1 M) gets as many, and both are compared against habits2 and the copy of the user.
"""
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
GAME = pathlib.Path(r"E:\MeltyBlood-Bot")
STEP, LIMIT, FLAT_TWICE = 3_000_000, 30_000_000, 2
RIVALS = ["--rivals", "runs/habits2/latest.pt", "runs/you/latest.pt"]
EXTRA = [RUNS / "research-copy.txt", RUNS / "new-copies.txt"]


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


GPU_PYTHON = str(ROOT / ".venv-gpu" / "Scripts" / "python.exe")


def run(*words):
    say("$ " + " ".join(words))
    python = [GPU_PYTHON] if words[:2] == ("-m", "bot.train") else ["py", "-3.13"]
    out = subprocess.run([*python, "-u", *words], cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if not l.startswith("updates ")]
    print("\n".join(lines[-14:]), flush=True)
    if out.returncode:
        print(out.stderr[-3000:], flush=True)
        raise SystemExit(f"stopped: {' '.join(words[:2])} failed")
    return out.stdout


def decisions(folder):
    return torch.load(RUNS / folder / "latest.pt", weights_only=False)["progress"]["decisions"]


def won(text, name):
    found = re.search(rf"^{name} vs habits2: matches won ([\d.]+)%", text, re.M)
    return float(found.group(1)) if found else None


def trend(folder, lo, mid, hi):
    rows = [json.loads(l) for l in open(RUNS / folder / "log.jsonl")]
    part = lambda a, b: [r["won_vs_others"] for r in rows if a <= r["decisions"] < b and r.get("won_vs_others") is not None]
    before, after = part(lo, mid), part(mid, hi)
    return float(np.mean(after) - np.mean(before)) if before and after else 0.0


def wait():
    """Until runs/memory-catch-up.sh is DONE. Gives up if it stopped without (nothing of it running for 5 minutes)."""
    idle = 0
    while "\nDONE" not in (RUNS / "memory-catch-up.out").read_text():
        busy = subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | ? { $_.CommandLine -match "
                               "'memory-catch-up|bot.train|match_test' -and $_.CommandLine -notmatch 'Get-CimInstance' }"],
                              capture_output=True, text=True).stdout.strip()
        idle = 0 if busy else idle + 1
        if idle >= 10:
            raise SystemExit("runs/memory-catch-up.sh stopped without finishing: see runs/memory-catch-up.out")
        time.sleep(30)


def all_copies():
    """The 8 copies, then the new ones: copies.txt and matchups.txt for all 12. Every one checked muted."""
    rows = [line.split() for line in (GAME / "matchups.txt").read_text().splitlines() if line.strip()]
    for extra in EXTRA:
        rows += [line.split() for line in extra.read_text().splitlines() if line.strip()]
    alive = set(subprocess.run(["powershell", "-NoProfile", "-c", "(Get-Process MBTL).Id"], capture_output=True, text=True).stdout.split())
    rows = [row for row in rows if row[0] in alive]
    (GAME / "matchups.txt").write_text("".join(" ".join(row) + "\n" for row in rows))
    (GAME / "copies.txt").write_text("".join(row[0] + "\n" for row in rows))
    time.sleep(15)                  # tools/keep_muted.ps1 reads copies.txt every 5 s
    sound = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools" / "sound.ps1")],
                           capture_output=True, text=True).stdout
    say("sound: " + " ".join(sound.split()))
    if "unmuted" in sound or sound.count("muted") < len(rows):
        raise SystemExit("not every copy is muted")
    return str(len(rows))


def main():
    games = str(min(12, len((GAME / "copies.txt").read_text().split())))     # 16 copies saturate the 6 cores: 12 train, all measure
    say(f"{games} copies")
    base = decisions("reads")
    # runs/reads at 11.1 M on the 12 copies (runs/fast-chain.out), then checkpoints so far as "decisions:won:flat" arguments
    checks, flat = [(0, 44.2)], 0
    for word in sys.argv[1:]:
        at, won_then, flat = word.split(":")
        checks.append((int(at), float(won_then)))
        flat = int(flat)
    begin = []                          # runs/reads-fast goes on from its latest.pt
    while True:
        target = min(checks[-1][0] + STEP, LIMIT - base)
        run("-m", "bot.train", "runs/reads-fast", "--unjudged", "--device", "cuda", "--minutes", "600", "--decisions", str(target),
            "--games", games, *begin, *RIVALS)
        begin = []
        at = decisions("reads-fast")
        shutil.copy(RUNS / "reads-fast" / "latest.pt", RUNS / "reads-fast" / f"at-{(base + at) / 1e6:.1f}m.pt")
        now = won(run("tools/match_test.py", "runs/reads-fast/latest.pt", "--against", "runs/habits2/latest.pt", "--matches", "30"),
                  "reads-fast")
        was = checks[-1][0]
        rise = trend("reads-fast", was - (at - was), was, at) if was else 0.0
        best = max(w for _, w in checks if w is not None)
        checks.append((at, now))
        better = now is not None and now > best
        flat = 0 if better or rise >= 0.015 else flat + 1
        say(f"at {(base + at) / 1e6:.1f} M in all: {now}% against habits2 (best before {best}%), training win rate "
            f"{rise * 100:+.1f} points -> {'improving' if not flat else f'flat {flat} time(s)'}")
        if flat >= FLAT_TWICE or base + at >= LIMIT:
            say("stopping: " + ("not improving twice in a row" if flat >= FLAT_TWICE else "30 million reached"))
            break
    total = decisions("reads-fast")
    (RUNS / "memory-fast").mkdir(exist_ok=True)
    (RUNS / "memory-fast" / "title.txt").write_text("Memory bot, faster setup with timers")
    say(f"runs/memory-fast to the same {total:,} decisions from runs/memory at 11.1 M, for a fair comparison")
    run("-m", "bot.train", "runs/memory-fast", "--unjudged", "--device", "cuda", "--minutes", "1200", "--decisions", str(total),
        "--games", games, "--notes", "--start", "runs/memory", *RIVALS)
    for against, matches in (("habits2", "30"), ("you", "10")):
        run("tools/match_test.py", "runs/reads-fast/latest.pt", "runs/memory-fast/latest.pt", "--against",
            f"runs/{against}/latest.pt", "--matches", matches)
    say("DONE")


if __name__ == "__main__":
    main()
