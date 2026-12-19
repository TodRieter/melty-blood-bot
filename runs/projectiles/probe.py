"""How the Akiha bot handles Aoko's zoning (2026-12-18, the user: "she couldn't figure out how to handle some of my projectiles").

    py -3.13 runs/projectiles/probe.py BOT.pt OPPONENT.pt [--pid 30852] [--matches 20]

On a copy with Akiha and Aoko, either side (the user's copy as Aoko; --zoner: Aoko zones like the user's Starmine loop of
2026-12-18, styles.Zoner). Most of Aoko's shots that land are beams and
other long attacks whose position is where they start (runs/projectiles/contacts.py), so they are counted by where Aoko is:
damage Akiha takes while Aoko is further than FAR, and how many hits begun on Akiha from there were blocked.
Prints one line, starting "zoning:", and keeps it in runs/projectiles/probe.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot import fight, reads, styles
from bot.measure import load
from bot.model import Fast

FAR = 25000             # players touching are about 14000 apart, the median gap is about 78000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bot", type=pathlib.Path)
    parser.add_argument("opponent", type=pathlib.Path)
    parser.add_argument("--pid", type=int, default=0, help="default: the first Akiha/Aoko copy")
    parser.add_argument("--zoner", action="store_true")
    parser.add_argument("--matches", type=int, default=20)
    args = parser.parse_args()
    pid = args.pid or next(p for p, pair in fight.matchups().items() if set(pair) == {"akiha", "aoko"})
    game = fight.Fight(pid, seed=1, notes=True, listed=False)
    game.open()
    rng = np.random.default_rng(1)
    a = 0 if game.names[0].lower().startswith("akiha") else 1              # Akiha's side
    assert game.names[a].lower().startswith("akiha") and "aoko" in game.names[1 - a].lower(), game.names
    nets = [None, None]
    nets[a], nets[1 - a] = Fast(load(args.bot)), Fast(load(args.opponent))
    zoner = styles.Zoner(nets[1 - a], rng, 1 - a) if args.zoner else None
    damage = {"far": 0, "close": 0}
    contacts = {"far": [0, 0], "close": [0, 0]}         # [begun, blocked]
    won = 0
    try:
        for number in range(args.matches):
            same = False
            for net in nets:
                net.forget()
            if zoner:
                zoner.next_round()
            while True:
                obs, frames = game.reset(middle=False, same=same)
                done, health, was = False, None, 0
                while not done:
                    actions = []
                    for s in (0, 1):
                        if zoner and s != a:
                            actions.append(zoner(obs[s], frames[s], game.record(), rng))
                            continue
                        d, b, _, _ = nets[s].act(obs[s:s + 1], frames[s:s + 1], rng)
                        actions.append((int(d[0]), int(b[0])))
                    (obs, frames), _, done, info = game.step(actions)
                    if done:
                        break
                    rows = game.record().reshape(2, -1)
                    mine, life = int(rows[a, fight.PATTERN]), int(rows[a, fight.HEALTH])
                    where = "far" if abs(float(rows[1, fight.X]) - float(rows[0, fight.X])) > FAR else "close"
                    stuck = lambda m: reads.hurt(m) or m in reads.BLOCKING
                    if stuck(mine) and not stuck(was):
                        contacts[where][0] += 1
                        contacts[where][1] += mine in reads.BLOCKING
                    was = mine
                    if health is not None and life < health:
                        damage[where] += health - life
                    health = life
                if not info["more"]:
                    won += game.score[a] == fight.WINS
                    break
                same = True
    finally:
        game.close()
    report = {"bot": str(args.bot), "matches": args.matches, "zoner": args.zoner, "akiha_won": won,
              "far_damage_share": damage["far"] / max(sum(damage.values()), 1),
              "far_blocked": contacts["far"][1] / max(contacts["far"][0], 1), "close_blocked": contacts["close"][1] / max(contacts["close"][0], 1),
              "damage": damage, "contacts": contacts}
    out = ROOT / "runs" / "projectiles" / "probe.json"
    history = json.loads(out.read_text()) if out.exists() and out.read_text().startswith("[") else []
    out.write_text(json.dumps(history + [report], indent=1))
    print(f"zoning: Akiha won {won}/{args.matches} against {'a zoning Aoko' if args.zoner else "the user's Aoko"}; {report['far_damage_share']:.0%} of her damage taken "
          f"from range; blocked {report['far_blocked']:.0%} of hits from range, {report['close_blocked']:.0%} up close", flush=True)


if __name__ == "__main__":
    main()
