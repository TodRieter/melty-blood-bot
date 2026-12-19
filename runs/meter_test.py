"""2026-12-18, the user's test: does scoring meter use and Forced Release (train --meter) change how the bot uses them?

Two bots from the same start (reads-moves' best), Aoko vs Akiha only, 6 copies each, at the same time:
    meter-on    the new scoring and 34 s memory slices (--meter --stretch 512)
    meter-off   neither (--stretch 128), as the main loop trains
Every STEP decisions each: both measured against habits2 on the 12 copies (wins, meter use a round, how often it hit), the
zoning probe, and the meter counts from training. After STEPS steps the main loop (runs/twin_chain.py) goes on.

    py -3.13 -u runs/meter_test.py              output runs/meter-test.out (detached: see runs/start-meter-test.ps1)
"""
import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
GPU = str(ROOT / ".venv-gpu" / "Scripts" / "python.exe")
STEP, STEPS = 1_500_000, 4
OLD = {"on": [15032, 23440], "off": [30852, 9184]}       # Aoko vs Akiha copies that were open already (8 others closed 14:55 to make room)
NEW_LIST = RUNS / "meter-open.txt"                     # tools/open_when_away.py writes the 8 new ones here
MATCHUPS = pathlib.Path(r"E:\MeltyBlood-Bot\matchups.txt")
STATE = RUNS / "meter-test.json"
RIVALS = ["--rivals", "runs/habits2/latest.pt", "runs/you/latest.pt"]
BOTS = {"on": ("meter-on", "Meter test: scores meter and Forced Release, 34 s memory", ["--meter", "--stretch", "512"]),
        "off": ("meter-off", "Meter test: usual scoring (control)", ["--stretch", "128"])}


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def stop_main_loop():
    """runs/twin_chain.py first (so it starts nothing new), then its training, asked to save."""
    out = subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | ? { $_.CommandLine -match "
                          "'twin_chain.py|-m bot.train runs/reads-moves' -and $_.CommandLine -notmatch 'CimInstance' } | "
                          "% { \"$($_.ProcessId) $($_.CommandLine)\" }"], capture_output=True, text=True).stdout.splitlines()
    for line in out:
        if "twin_chain.py" in line:
            subprocess.run(["taskkill", "/F", "/PID", line.split()[0]], capture_output=True)
    # a checkpoint test it had begun
    subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | ? { $_.CommandLine -match "
                    "'match_test.py|probe.py' -and $_.CommandLine -notmatch 'CimInstance|meter_test' } | % { taskkill /T /F /PID $_.ProcessId }"],
                   capture_output=True)
    if any("bot.train" in line for line in out):
        (RUNS / "reads-moves" / "stop").touch()
        while any("bot.train runs/reads-moves" in l for l in subprocess.run(
                ["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | % { $_.CommandLine }"],
                capture_output=True, text=True).stdout.splitlines()):
            time.sleep(5)
    say("main loop stopped; reads-moves saved")


def new_copies():
    while True:
        rows = [line.split() for line in NEW_LIST.read_text().splitlines() if line.strip()] if NEW_LIST.exists() else []
        if len(rows) >= 8:
            return [int(r[0]) for r in rows[:8]], rows[:8]
        time.sleep(20)


def prepare(state):
    pids, rows = new_copies()
    known = MATCHUPS.read_text()
    with open(MATCHUPS, "a") as out:
        for pid, one, two in rows:
            if f"{pid} " not in known:
                out.write(f"{pid} {one} {two}\n")
    listed = MATCHUPS.with_name("copies.txt")
    have = listed.read_text().split()
    listed.write_text("".join(f"{p}\n" for p in have + [str(p) for p in pids if str(p) not in have]))   # for the main loop after
    state["pids"] = {"on": OLD["on"] + pids[:4], "off": OLD["off"] + pids[4:]}
    start = RUNS / "meter-start"
    start.mkdir(exist_ok=True)
    for name in ("pulse.pt", "untrained.pt"):
        if (RUNS / "reads-moves" / name).exists():
            shutil.copy(RUNS / "reads-moves" / name, start / name)
    shutil.copy(RUNS / "reads-moves" / "best.pt", start / "latest.pt")
    (start / "title.txt").write_text("Meter test start (reads-moves best)")
    for key, (folder, title, _) in BOTS.items():
        (RUNS / folder).mkdir(exist_ok=True)
        (RUNS / folder / "title.txt").write_text(title)
    state["step"] = 0
    json.dump(state, open(STATE, "w"))


def train(state):
    step, programs = state["step"] + 1, []
    for key, (folder, _, extra) in BOTS.items():
        first = not (RUNS / folder / "latest.pt").exists()
        words = [GPU, "-u", "-m", "bot.train", f"runs/{folder}", "--unjudged", "--device", "cuda", "--minutes", "1200",
                 "--decisions", str(step * STEP), "--games", "6", "--pids", ",".join(map(str, state["pids"][key])),
                 "--seed", "7", "--zoning", "--danger", *extra, *RIVALS]
        if first:
            words += ["--notes", "--reads", "--start", "runs/meter-start"]
        say("$ " + " ".join(words[2:]))
        programs.append(subprocess.Popen(words, cwd=ROOT, stdout=open(RUNS / f"{folder}.train.out", "a"), stderr=subprocess.STDOUT))
    for p in programs:
        if p.wait():
            raise SystemExit(f"training failed: see runs/*.train.out")
    state["step"] = step
    json.dump(state, open(STATE, "w"))


def counts(folder, last=40):
    rows = [json.loads(l) for l in open(RUNS / folder / "log.jsonl")][-last:]
    mean = lambda key: sum(r.get(key, 0) or 0 for r in rows) / max(len(rows), 1)
    return (f"meter {mean('meter_per_round'):.2f} a round ({mean('meter_good'):.0%} paid off, {mean('meter_bad'):.0%} punished), "
            f"Forced Release {mean('release_per_round'):.2f} a round ({mean('release_good'):.0%} good, {mean('release_bad'):.0%} punished)"
            if "meter_per_round" in rows[-1] else "no meter counts (control)")


def measure(state):
    pids = ",".join(map(str, state["pids"]["on"] + state["pids"]["off"]))
    nets = [f"runs/{folder}/latest.pt" for folder, _, _ in BOTS.values()]
    nets += ["runs/meter-start/latest.pt"] if state["step"] == 1 else []
    out = subprocess.run([sys.executable, "-u", "tools/match_test.py", *nets, "--against", "runs/habits2/latest.pt",
                          "--matches", "60", "--pids", pids], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in out.stdout.splitlines():
        say(line)
    for folder, _, _ in BOTS.values():
        say(f"{folder} in training: {counts(folder)}")
        probe = subprocess.run([sys.executable, "-u", "runs/projectiles/probe.py", f"runs/{folder}/latest.pt", "runs/you/latest.pt",
                                "--matches", "10"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        say(f"{folder} " + (probe.stdout.strip().splitlines() or ["probe failed: " + probe.stderr[-300:]])[-1])


def main():
    state = json.load(open(STATE)) if STATE.exists() else {}
    if "pids" not in state:
        say("waiting for the 8 new Aoko vs Akiha copies")
        new_copies()
        stop_main_loop()
        prepare(state)
        say(f"copies: {state['pids']}")
    failures = 0
    while state["step"] < STEPS:
        try:
            train(state)
        except SystemExit as problem:            # 16:02: a worker lost when memory ran out. Go on from the saves.
            failures += 1
            say(f"{problem}; again from the saves ({failures})")
            if failures > 6:
                raise
            time.sleep(30)
            continue
        say(f"step {state['step']} of {STEPS} done ({state['step'] * STEP / 1e6:.1f} M decisions each)")
        measure(state)
    say("test over; the main loop goes on")
    subprocess.Popen([sys.executable, "-u", "runs/twin_chain.py"], cwd=ROOT, stdout=open(RUNS / "twin-chain5.out", "a"),
                     stderr=open(RUNS / "twin-chain5.err", "a"), creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008)


if __name__ == "__main__":
    main()
