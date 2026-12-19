"""Goes on training runs/reads 3 million decisions at a time while it improves, up to 30 million (the user's word, 2026-12-18).

After every 3 million: a copy at-<millions>m.pt, and 30 matches per matchup against habits2. Still improving when the win rate
against habits2 beats every earlier checkpoint, or the training log's win rate against others rose 1.5 points over the 3 million
before. Stops after two checkpoints in a row without either (one can be noise), or at 30 million. Then runs/memory is trained
to the same number of decisions, and both are compared against habits2 and the copy of the user.

    py -3.13 -u runs/reads_chain.py WAIT_PID          waits for the run before it (runs/reads-more.sh) to end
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
STEP, LIMIT, FLAT_TWICE = 3_000_000, 30_000_000, 2
RIVALS = ["--rivals", "runs/habits2/latest.pt", "runs/you/latest.pt"]


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(*words):
    say("$ " + " ".join(words))
    out = subprocess.run(["py", "-3.13", "-u", *words], cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if not l.startswith("updates ")]
    print("\n".join(lines[-12:]), flush=True)
    if out.returncode:
        print(out.stderr[-3000:], flush=True)
        raise SystemExit(f"stopped: {words[0]} {words[1] if len(words) > 1 else ''} failed")
    return out.stdout


def decisions(folder):
    return torch.load(RUNS / folder / "latest.pt", weights_only=False)["progress"]["decisions"]


def won(text, name="reads"):
    found = re.search(rf"^{name} vs habits2: matches won ([\d.]+)%", text, re.M)
    return float(found.group(1)) if found else None


def copies():
    return str(len((pathlib.Path(r"E:\MeltyBlood-Bot") / "copies.txt").read_text().split()))


def trend(lo, mid, hi):
    """Mean training win rate against others in [mid, hi) minus that in [lo, mid)."""
    rows = [json.loads(l) for l in open(RUNS / "reads" / "log.jsonl")]
    part = lambda a, b: [r["won_vs_others"] for r in rows if a <= r["decisions"] < b and r.get("won_vs_others") is not None]
    before, after = part(lo, mid), part(mid, hi)
    return float(np.mean(after) - np.mean(before)) if before and after else 0.0


def main():
    if len(sys.argv) > 1:
        pid = sys.argv[1]
        while subprocess.run(["powershell", "-NoProfile", "-c", f"Get-Process -Id {pid} -ErrorAction Stop"],
                             capture_output=True).returncode == 0:
            time.sleep(30)
    first = (RUNS / "reads-more.out").read_text()
    if "\nDONE" not in first:
        raise SystemExit("runs/reads-more.sh did not finish: see runs/reads-more.out")
    checks = [(7_442_130, 41.2)]                    # at-2-hours.pt, from runs/reads-train.out
    at = decisions("reads")
    shutil.copy(RUNS / "reads" / "latest.pt", RUNS / "reads" / f"at-{at / 1e6:.1f}m.pt")
    checks.append((at, won(first)))
    say(f"checkpoints so far: {checks}")
    flat = 0
    while True:
        (was_at, was_won), (at, now_won) = checks[-2], checks[-1]
        rise = trend(was_at - (at - was_at), was_at, at)
        best = max(w for _, w in checks[:-1])
        better = now_won is not None and now_won > best
        flat = 0 if better or rise >= 0.015 else flat + 1
        say(f"at {at / 1e6:.1f} M: {now_won}% against habits2 (best before {best}%), training win rate {rise * 100:+.1f} points "
            f"-> {'improving' if not flat else f'flat {flat} time(s)'}")
        if flat >= FLAT_TWICE or at >= LIMIT:
            say("stopping: " + ("not improving twice in a row" if flat >= FLAT_TWICE else "30 million reached"))
            break
        target = min(at + STEP, LIMIT)
        run("-m", "bot.train", "runs/reads", "--unjudged", "--minutes", "600", "--decisions", str(target), "--games", copies(), *RIVALS)
        at = decisions("reads")
        shutil.copy(RUNS / "reads" / "latest.pt", RUNS / "reads" / f"at-{at / 1e6:.1f}m.pt")
        checks.append((at, won(run("tools/match_test.py", "runs/reads/latest.pt", "--against", "runs/habits2/latest.pt", "--matches", "30"))))
    total = checks[-1][0]
    memory = RUNS / "memory" / "at-2-hours.pt"
    if not memory.exists():
        shutil.copy(RUNS / "memory" / "latest.pt", memory)
    say(f"training runs/memory to the same {total:,} decisions, for a fair comparison")
    run("-m", "bot.train", "runs/memory", "--unjudged", "--minutes", "1200", "--decisions", str(total), "--games", copies(), *RIVALS)
    for against, matches in (("habits2", "30"), ("you", "10")):
        run("tools/match_test.py", "runs/reads/latest.pt", "runs/memory/latest.pt", "--against", f"runs/{against}/latest.pt", "--matches", matches)
    say("DONE")


if __name__ == "__main__":
    main()
