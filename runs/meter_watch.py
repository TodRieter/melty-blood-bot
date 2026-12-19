"""Restarts runs/meter_test.py from the bots' last saves when training hangs (2026-12-18 15:10 both hung, a worker each gone).
Hung: a log older than QUIET seconds while no checkpoint test runs. Writes runs/meter-watch.log. Ends when the test is over."""
import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS, QUIET = ROOT / "runs", 360
def say(text):
    with open(RUNS / "meter-watch.log", "a") as out:
        out.write(time.strftime("%H:%M:%S ") + text + "\n")
def programs():
    return subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                           "% { \"$($_.ProcessId) $($_.CommandLine)\" }"], capture_output=True, text=True).stdout.splitlines()
say("watching")
def step():
    try:
        return json.load(open(RUNS / "meter-test.json")).get("step", 0)
    except (OSError, ValueError):
        return 0
def too_big():
    """15:09 and 16:02: the training window (bot.progress_view) grew to 44.6 GB and memory ran out. Close it past LIMIT GB."""
    out = subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'bot.progress_view' } | "
                          "% { $p = Get-Process -Id $_.ProcessId; \"$($_.ProcessId) $($p.PrivateMemorySize64)\" }"],
                         capture_output=True, text=True).stdout.split("\n")
    for line in filter(str.strip, out):
        pid, size = line.split()
        if int(size) > 6 * 2 ** 30:
            subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
            say(f"closed the training window ({int(size) / 2 ** 30:.1f} GB): memory")
while step() < 4:
    time.sleep(60)
    try:
        too_big()
    except Exception as problem:
        say(f"memory check: {problem}")
    lines = programs()
    if any("match_test.py" in l or "probe.py" in l for l in lines) or not any("bot.train runs/meter-" in l for l in lines):
        continue
    old = [f for f in ("meter-on", "meter-off") if time.time() - (RUNS / f / "log.jsonl").stat().st_mtime > QUIET]
    if old:
        for l in lines:
            if "runs/meter_test.py" in l:
                subprocess.run(["taskkill", "/T", "/F", "/PID", l.split()[0]], capture_output=True)
        time.sleep(5)
        subprocess.Popen(["py", "-3.13", "-u", "runs/meter_test.py"], cwd=ROOT, stdout=open(RUNS / "meter-test2.out", "a"),
                         stderr=open(RUNS / "meter-test2.err", "a"), creationflags=0x00000008 | 0x00000200)
        say(f"hung ({', '.join(old)} quiet over {QUIET} s): restarted from the last saves")
        time.sleep(300)
say("test over")
