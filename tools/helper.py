"""Help a training run with this PC's copies of the game: another PC on the home network, or this one (2026-12-19).

    py -3.13 tools/helper.py --trainer 192.168.1.20 --key <runs\\helper-key.txt on the trainer> --copies 4 --hours 2

The trainer must let helpers in (Melty Bot, Train page: "Let other PCs help", or train --helpers). Every rotation:
ask the trainer for the pairings with the fewest decisions trained that nobody plays yet, open them (muted, checked;
this takes the screen ~2 minutes each, after --idle seconds without mouse or keyboard), play them for the trainer,
then close them and start the next rotation. The trainer and key are remembered in runs/helper.json.
Stop: Ctrl+C, or create runs/helper-stop (closes this helper's copies; the training goes on).
"""
import argparse
import json
import multiprocessing
import os
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAVED, STOP = ROOT / "runs" / "helper.json", ROOT / "runs" / "helper-stop"
GAME = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))
HIDDEN = 0x08000000
REFUSED = 3


def steam_offline():
    """True if this PC's Steam is set to Offline Mode (its last signed-in account), None if Steam is not found.
    Online, the copies would show the account in-game on a second PC, and Steam can disconnect the trainer's."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            steam = pathlib.Path(winreg.QueryValueEx(key, "SteamPath")[0])
    except OSError:
        return None
    listing = steam / "config" / "loginusers.vdf"
    if not listing.exists():
        return None
    import re
    users = [dict(re.findall(r'"(\w+)"\s+"([^"]*)"', block)) for block in re.findall(r"\{([^{}]*)\}", listing.read_text(errors="ignore"))]
    if not users:
        return None
    last = max(users, key=lambda user: int(user.get("timestamp", 0)))
    return last.get("WantsOfflineMode") == "1"


def connect(host, key):
    from multiprocessing.connection import Client
    from bot.helpers import PORT
    return Client((host, PORT), authkey=key.encode())


def worker(host, key, pid, one, two, machine):
    """One copy: join the trainer, then play exactly like one of its own workers."""
    connection = connect(host, key)
    from bot import helpers
    connection.send(("join", helpers.version(), pid, one, two, machine))
    reply = connection.recv()
    if reply[0] == "refused":
        print(reply[1], flush=True)
        sys.exit(REFUSED)
    _, options, seed, number, weights, env = reply
    os.environ.update(env)              # before the training code loads: it reads these flags then
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from bot import train
    train.work(connection, pid, seed, options, number, None, weights)


def rows(file):
    return [line.split() for line in file.read_text().splitlines() if len(line.split()) == 3] if file.exists() else []


def listing(add=(), drop=()):
    """Our copies in the game folder's lists, next to any others (fight.py and keep_muted read them)."""
    drop = {str(pid) for pid in drop}
    kept = [row for row in rows(GAME / "matchups.txt") if row[0] not in drop] + [[str(a), b, c] for a, b, c in add]
    (GAME / "matchups.txt").write_text("".join(" ".join(row) + "\n" for row in kept))
    pids = [line for line in (GAME / "copies.txt").read_text().split() if line not in drop] if (GAME / "copies.txt").exists() else []
    pids += [str(a) for a, _, _ in add if str(a) not in pids]
    (GAME / "copies.txt").write_text("".join(pid + "\n" for pid in pids))


def open_copies(pairs, idle):
    out = ROOT / "runs" / "helper-open.txt"
    out.unlink(missing_ok=True)
    words = [f"{one}-{two}" for one, two in pairs]
    subprocess.run([sys.executable, str(ROOT / "tools" / "open_when_away.py"), str(out), "23:59", "--idle", str(idle), *words],
                   cwd=ROOT)
    return [(int(pid), one, two) for pid, one, two in rows(out)]


def close_copies(copies):
    for pid, _, _ in copies:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=HIDDEN)
    listing(drop=[pid for pid, _, _ in copies])


def rotation(args, machine):
    try:
        with connect(args.trainer, args.key) as connection:
            connection.send(("next", args.copies))
            pairs = connection.recv()
    except (OSError, EOFError, multiprocessing.AuthenticationError) as error:
        print(f"The trainer at {args.trainer} does not answer ({error}). Trying again in a minute.", flush=True)
        time.sleep(60)
        return True
    print(f"Opening {', '.join(pairs)}", flush=True)
    copies = open_copies([pair.split("-") for pair in pairs], args.idle)
    if not copies:
        print("No copy could be opened. Trying again in a minute.", flush=True)
        time.sleep(60)
        return True
    listing(add=copies)
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=worker, args=(args.trainer, args.key, pid, one, two, machine), daemon=True)
               for pid, one, two in copies]
    for process in workers:
        process.start()
    print(f"Helping with {len(workers)} copies for {args.hours} hours", flush=True)
    ends = time.time() + args.hours * 3600
    try:
        while time.time() < ends and not STOP.exists() and any(process.is_alive() for process in workers):
            time.sleep(5)
        early = time.time() < ends and not STOP.exists()        # every worker ended on its own: the trainer let go
        refused = any(process.exitcode == REFUSED for process in workers)
    finally:
        for process in workers:
            process.terminate()
        close_copies(copies)
    if refused:
        return False
    if early:
        print("The trainer stopped or restarted. Trying again in a minute.", flush=True)
        time.sleep(60)
    return not STOP.exists()


def main():
    saved = json.loads(SAVED.read_text()) if SAVED.exists() else {}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trainer", default=saved.get("trainer"), help="the training PC's address (Melty Bot shows it)")
    parser.add_argument("--key", default=saved.get("key"), help="runs\\helper-key.txt on the training PC")
    parser.add_argument("--copies", type=int, default=saved.get("copies", 4), help="copies of the game here (~850 MB and a core each)")
    parser.add_argument("--hours", type=float, default=saved.get("hours", 2.0), help="before the next rotation")
    parser.add_argument("--idle", type=int, default=saved.get("idle", 0), help="open copies only after this many seconds without mouse or keyboard")
    parser.add_argument("--slow", type=float, default=saved.get("slow", 2.0),
                        help="waits between menu keys, times the training PC's (more if menus go wrong while opening)")
    parser.add_argument("--online-ok", action="store_true", help="this PC uses another Steam account than the trainer's")
    args = parser.parse_args()
    if not args.online_ok and steam_offline() is not True:
        raise SystemExit("Put Steam on this PC in Offline Mode first (Steam menu > Go Offline...). Online, the game copies here "
                         "would show your account in-game on a second PC, and Steam can disconnect the training PC's copies.")
    if not args.trainer or not args.key:
        parser.error("give --trainer and --key once (they are remembered)")
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    SAVED.write_text(json.dumps({name: getattr(args, name) for name in ("trainer", "key", "copies", "hours", "idle", "slow")}, indent=1))
    os.environ["MB_SLOW"] = str(args.slow)         # for opening the copies (tools/enter_match.py)
    STOP.unlink(missing_ok=True)
    muted = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools" / "keep_muted.ps1"),
                              str(ROOT / "runs" / "helper-muted.log")], creationflags=HIDDEN,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while rotation(args, platform.node()):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        muted.kill()
    print("Helper stopped.", flush=True)


if __name__ == "__main__":
    main()
