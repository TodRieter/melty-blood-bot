"""Train by itself through the night: keep the most successful version, and raise the temperature when nothing improves.

    py -3.13 tools/night.py runs/night --until 08:00 --from big=<net.pt> same=<net.pt> begin=<net.pt> --pool runs/list/latest.pt

1. The given networks fight each other and the CPU. The most successful one becomes the best version.
2. Rounds. At normal temperature: 60 minutes of training. Hotter: 30 minutes hot, then normal temperature until play is
   about as calm as usual again (at most 90 minutes), because a network that still plays at random looks weak.
3. After each round 800 fresh fights against the best version and the CPU. A clear gain has to hold in 800 more fights,
   then it is the new best and the temperature goes back to normal. Otherwise the next round is twice as hot: going on
   from this round's network, or from the best version if this one is clearly worse.
4. Once play got nearly random, more heat can do nothing: normal temperature from then on.
Never uses the screen: a copy that closes is left out and the rest go on. <folder>/stop ends it after the current step.
The best version is always <folder>/best.pt, what happened is in <folder>/night.log.
"""
import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
COPIES = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot")) / "copies.txt"
BASE, TOP = 0.01, 0.32
SURE = 1.96
CALM = 3.8                      # randomness (entropy) to cool down to; usual is 3.5 to 3.7
WILD = 0.97 * math.log(9 * 27)  # nearly every direction and button equally likely
COOL_STEP, COOL_LIMIT = 10, 90  # minutes


def judge(against_best, cpu, best_cpu):
    """"better", "same" or "worse" from (mean swing, standard error) pairs."""
    cpu_gain, cpu_noise = cpu[0] - best_cpu[0], SURE * math.hypot(cpu[1], best_cpu[1])
    noise = SURE * against_best[1]
    if against_best[0] < -noise:
        return "worse"
    if against_best[0] > noise and cpu_gain > -cpu_noise:
        return "better"
    if cpu_gain > cpu_noise and against_best[0] >= 0:
        return "better"
    return "same"


def next_heat(heat, result, climbing, wild):
    """(temperature of the next round, whether it may still go up). wild: the last round got nearly random."""
    if wild or heat >= TOP:
        climbing = False
    if result == "better" or not climbing:
        return BASE, climbing
    return heat * 2, climbing


def pick(table):
    """The network with the highest mean swing over all its opponents."""
    return max(table, key=lambda name: sum(row[0] for row in table[name].values()) / len(table[name]))


class Night:
    def __init__(self, folder, end, minutes, fights):
        self.folder, self.end, self.minutes, self.fights = folder, end, minutes, fights
        folder.mkdir(parents=True, exist_ok=True)
        self.out = open(folder / "steps.out", "a", encoding="utf-8")
        self.failed = 0
        self.heat = BASE        # of the first round

    def say(self, text):
        line = time.strftime("%H:%M ") + text
        print(line, flush=True)
        with open(self.folder / "night.log", "a", encoding="utf-8") as log:
            log.write(line + "\n")

    def over(self, spare=0):
        return (self.folder / "stop").exists() or time.time() + 60 * spare > self.end

    def run(self, *command, limit):
        """True if it worked. After a failure, copies that no longer answer are left out."""
        self.out.flush()
        process = subprocess.Popen([sys.executable, "-u", "-m", *map(str, command)], cwd=ROOT, stdout=self.out,
                                   stderr=subprocess.STDOUT)
        try:
            code = process.wait(60 * limit)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)     # only our Python
            code = "too long"
        if code == 0:
            self.failed = 0
            return True
        self.failed += 1
        self.say(f"{command[0]} stopped with code {code}; checking the copies")
        time.sleep(15)
        alive = [pid for pid in COPIES.read_text().split() if self.answers(pid)]
        lost = [pid for pid in COPIES.read_text().split() if pid not in alive]
        if lost:
            self.say(f"left out: {', '.join(lost)}; {len(alive)} copies go on")
            COPIES.write_text("".join(f"{pid}\n" for pid in alive))
        if len(alive) < 2 or self.failed >= 4:
            self.say("cannot go on")
            raise SystemExit(1)
        return False

    def answers(self, pid):
        test = "import sys; from bot import fight; g = fight.Fight(int(sys.argv[1])); g.open(); g.reset(); g.close()"
        try:
            return subprocess.run([sys.executable, "-c", test, pid], cwd=ROOT, capture_output=True, timeout=90).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def games(self):
        return len(COPIES.read_text().split())

    def measure(self, networks, against, fights):
        save = self.folder / "scores.json"
        for _ in range(3):
            save.unlink(missing_ok=True)
            if self.run("bot.measure", *networks, "--against", *against, "--fights", fights, "--games", self.games(),
                        "--save", save, limit=60):
                return json.loads(save.read_text())
        self.say("measuring keeps failing")
        raise SystemExit(1)

    def begin(self, name, net, pool):
        """A folder to train in, starting from net and always fighting the best version too."""
        import torch
        folder, start = self.folder / name, self.folder / f"{name}-start"
        folder.mkdir(exist_ok=True)
        start.mkdir(exist_ok=True)
        torch.save({"policy": net, "pool": pool, "obs": len(net["mean"])}, start / "latest.pt")
        torch.save(self.network("best.pt")["policy"], folder / "start.pt")
        return folder, start

    def network(self, name):
        import torch
        saved = torch.load(self.folder / name, weights_only=False)
        return saved if "policy" in saved else {"policy": saved}

    def train(self, folder, start, minutes, heat):
        end = time.time() + 60 * minutes
        while time.time() + 30 < end and not self.over():
            left = (end - time.time()) / 60
            self.run("bot.train", folder, "--start", start, "--games", self.games(), "--minutes", f"{left:.2f}",
                     "--entropy", heat, "--unjudged", limit=left + 10)

    def randomness(self, folder):
        rows = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
        last = [row["entropy"] for row in rows if "entropy" in row][-50:]
        return sum(last) / len(last)

    def cool(self, folder, start):
        """Normal temperature until play is calm again."""
        spent, level = 0, self.randomness(folder)
        while spent < COOL_LIMIT and not self.over():
            self.train(folder, start, COOL_STEP, BASE)
            spent += COOL_STEP
            level = self.randomness(folder)
            if level <= CALM:
                break
        self.say(f"  after {spent} minutes of cooling: randomness {level:.2f}"
                 + ("" if level <= CALM else f", still above {CALM}"))

    def night(self, given, pool_file):
        import torch
        for name, path in given.items():
            shutil.copy(path, self.folder / f"{name}.pt")
        files = [self.folder / f"{name}.pt" for name in given]
        self.say(f"which version is the most successful: {', '.join(given)}")
        table = self.measure(files, files, self.fights // 2) if len(files) > 1 else {next(iter(given)): {}}
        for name in table:
            table[name].pop(name, None)         # fights against itself say nothing
            self.say(f"  {name}: " + ", ".join(f"{other} {row[2]}/{row[3]} swing {row[0]:+.3f} +-{SURE * row[1]:.3f}"
                                               for other, row in table[name].items()))
        chosen = pick(table) if len(table) > 1 else next(iter(table))
        shutil.copy(self.folder / f"{chosen}.pt", self.folder / "best.pt")
        self.say(f"going on with {chosen}")
        net = self.network("best.pt")["policy"]
        pool = torch.load(pool_file, weights_only=False)["pool"]
        heat, climbing, number = self.heat, True, 0
        while not self.over(spare=self.minutes / 2 + 10 + (COOL_LIMIT if heat > BASE else 0)):
            number += 1
            folder, start = self.begin(f"round{number:02d}", net, pool)
            self.say(f"round {number}: temperature {heat / BASE:g} times normal")
            self.train(folder, start, self.minutes / 2 if heat > BASE else self.minutes, heat)
            if not (folder / "latest.pt").exists():
                self.say("no training happened")
                raise SystemExit(1)
            level, wild = self.randomness(folder), False
            self.say(f"  randomness {level:.2f} (usual 3.6, completely random {math.log(9 * 27):.2f})")
            if heat > BASE:
                wild = level >= WILD
                if wild:
                    self.say("  play is nearly random: more heat can do nothing")
                self.cool(folder, start)
            saved = torch.load(folder / "latest.pt", weights_only=False)
            shutil.copy(folder / "latest.pt", self.folder / "candidate.pt")
            result = self.compare()
            if result == "better":
                torch.save(saved, self.folder / "best.part")
                (self.folder / "best.part").replace(self.folder / "best.pt")
                shutil.copy(self.folder / "best.pt", self.folder / f"best-round{number:02d}.pt")
            net = self.network("best.pt")["policy"] if result == "worse" else saved["policy"]
            pool = saved["pool"] if result != "worse" else pool
            heat, climbing = next_heat(heat, result, climbing, wild)
        self.say("the night is over; the best version is best.pt")

    def compare(self):
        for turn in (1, 2):
            table = self.measure([self.folder / "candidate.pt", self.folder / "best.pt"], [self.folder / "best.pt"], self.fights)
            new, best = table["candidate"], table["best"]
            result = judge(new["best"][:2], new["cpu"][:2], best["cpu"][:2])
            self.say(f"  after it: against the best {new['best'][2]}/{new['best'][3]} swing {new['best'][0]:+.3f} "
                     f"+-{SURE * new['best'][1]:.3f}, CPU {new['cpu'][2]}/{new['cpu'][3]} (best version {best['cpu'][2]}): {result}")
            if result != "better":
                return "same" if turn == 2 else result
        return "better"


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--until", default="08:00")
    parser.add_argument("--from", dest="given", nargs="+", required=True)
    parser.add_argument("--pool", type=pathlib.Path, required=True)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--fights", type=int, default=800)
    parser.add_argument("--heat", type=float, default=1, help="times normal temperature, in the first round")
    parser.add_argument("--cool-step", type=float, default=COOL_STEP)
    parser.add_argument("--cool-limit", type=float, default=COOL_LIMIT)
    args = parser.parse_args()
    COOL_STEP, COOL_LIMIT = args.cool_step, args.cool_limit
    now, (hour, minute) = time.localtime(), map(int, args.until.split(":"))
    ahead = (hour * 60 + minute - now.tm_hour * 60 - now.tm_min) % (24 * 60)
    run = Night(args.folder, time.time() + 60 * ahead, args.minutes, args.fights)
    run.heat = BASE * args.heat
    run.night(
        dict(pair.split("=", 1) for pair in args.given), args.pool)
