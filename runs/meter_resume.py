"""16:10: after all training copies closed (memory), wait for 12 new Aoko vs Akiha copies and go on with runs/meter_test.py."""
import json, pathlib, subprocess, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS, LIST = ROOT / "runs", ROOT / "runs" / "meter-open2.txt"
while True:
    rows = [l.split() for l in LIST.read_text().splitlines() if l.strip()] if LIST.exists() else []
    if len(rows) >= 12:
        break
    time.sleep(20)
pids = [int(r[0]) for r in rows[:12]]
state = json.load(open(RUNS / "meter-test.json"))
state["pids"] = {"on": pids[:6], "off": pids[6:]}
json.dump(state, open(RUNS / "meter-test.json", "w"))
folder = pathlib.Path(r"E:\MeltyBlood-Bot")
(folder / "copies.txt").write_text("".join(f"{p}\n" for p in pids))
(folder / "matchups.txt").write_text("".join(f"{p} aoko akiha\n" for p in pids))
subprocess.Popen(["py", "-3.13", "-u", "runs/meter_test.py"], cwd=ROOT, stdout=open(RUNS / "meter-test2.out", "a"),
                 stderr=open(RUNS / "meter-test2.err", "a"), creationflags=0x00000008 | 0x00000200)
print(time.strftime("%H:%M:%S"), "resumed with", state["pids"], flush=True)
