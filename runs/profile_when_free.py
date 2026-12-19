"""18:10 (the meter test ended early): take one copy off copies.txt so the main loop starts on 11, profile on it
(runs/profile_step.py), then list it again for the main loop's next step. Writes runs/profile-when-free.out."""
import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS, LIST = ROOT / "runs", pathlib.Path(r"E:\MeltyBlood-Bot\copies.txt")
say = lambda t: print(time.strftime("%H:%M:%S"), t, flush=True)
pids = LIST.read_text().split()
free = pids[-1]
LIST.write_text("".join(f"{p}\n" for p in pids[:-1]))
say(f"copy {free} off the list; waiting for the main loop to train")
running = lambda: subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                                  "% { $_.CommandLine }"], capture_output=True, text=True).stdout
while "bot.train runs/zoner" not in running():
    time.sleep(20)
time.sleep(60)
say("profiling")
done = subprocess.run([sys.executable, "-u", "runs/profile_step.py", free], cwd=ROOT, capture_output=True, text=True)
print(done.stdout[-3000:], done.stderr[-2000:], flush=True)
LIST.write_text("".join(f"{p}\n" for p in pids))
say(f"copy {free} listed again; the main loop uses it from its next step")
