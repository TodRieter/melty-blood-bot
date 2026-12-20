"""The weights of the scoring (and of the practice), changed in the Melty Bot window (2026-12-19, asked for by the user).

runs/scoring.json holds {name: {"value": number, "on": bool}} for those that differ from the defaults. apply() puts them into
the modules that use them: train.py calls it when a training starts, in the trainer and in every game's process, so a
change counts from the next training or the next stretch of runs/twin_chain.py on. Off is a weight of 0.
"""
import importlib
import json
import pathlib

FILE = pathlib.Path(__file__).resolve().parents[1] / "runs" / "scoring.json"

# name, group, label, module, attribute, default, most, what it does
WEIGHTS = [
    ("ko_win", "Scoring", "Winning by knockout", "bot.fight", "KO_WIN", 1.0, 5.0,
     "Added when it wins a round by knockout; the loser loses the same."),
    ("time_win", "Scoring", "Winning on time", "bot.fight", "TIME_WIN", 0.3, 5.0,
     "Added when it is ahead when time runs out."),
    ("dealt", "Scoring", "Damage dealt", "bot.fight", "DEALT", 1.0, 5.0,
     "Reward for each full health bar of damage it deals."),
    ("taken", "Scoring", "Damage taken", "bot.fight", "TAKEN", 1.0, 5.0,
     "Penalty for each full health bar of damage it takes."),
    ("meter_value", "Scoring", "Worth of a bar of meter", "bot.fight", "METER_VALUE", 0.0, 1.0,
     "Health bars one bar of meter is worth, both ways: spending costs it until the move pays off, charging gains it. "
     "0 = off. With it on, Meter and Forced Release and Hit while moon charging are usually off."),
    ("healing", "Scoring", "Health won back", "bot.fight", "HEALING", 0.0, 2.0,
     "How much health won back (Forced Release) counts, like damage. 0 = off."),
    ("reads_fade", "Scoring", "Reads bonus fades out over", "bot.train", "READS_FADE", 0.0, 200.0,
     "Millions of decisions of this training until the Reads bonus is gone. 0 = it never fades."),
    ("reads", "Scoring", "Reads", "bot.read_score", "KAPPA", 0.5, 2.0,
     "Bonus for a right read that pays off, penalty for a wrong one that gets punished, as a share of what the exchange was worth."),
    ("pressure", "Scoring", "Keeping them stuck", "bot.read_score", "ADVANTAGE", 0.05, 1.0,
     "Health bars a second that keeping the opponent blocking or stuck is worth when a read is scored."),
    ("meter", "Scoring", "Meter and Forced Release", "bot.meter_score", "KAPPA", 0.25, 2.0,
     "Spending meter or Forced Release: bonus when it pays off, penalty when punished, nothing otherwise."),
    ("moon", "Scoring", "Hit while moon charging", "bot.meter_score", "MOON_KAPPA", 0.5, 3.0,
     "Extra penalty, as a share of the damage, when it is hit while moon charging."),
    ("guess", "Scoring", "Guessing their next move", "bot.train", "GUESS", 0.1, 1.0,
     "How much learning to foresee the opponent's next move counts (bots with memory)."),
    ("danger", "Scoring", "Seeing attacks coming", "bot.train", "DANGER_COST", 0.1, 1.0,
     "How much learning to foresee an attack that will reach it counts (training with danger)."),
    ("zoners", "Practice", "Zoner matches", "bot.train", "ZONER_SHARE", 0.15, 1.0,
     "Share of practice matches against the zoner that stays far away and throws shots."),
    ("loops", "Practice", "Starmine loops", "bot.styles.Zoner", "LOOP", 0.5, 1.0,
     "Share of zoner matches that throw one shot all match, like your Starmine loop."),
    ("long", "Practice", "Long-range starts", "bot.train", "KEEP_ZONING", 0.01, 0.2,
     "Chance that a moment with a shot coming from far away is kept to start later fights from."),
]
NAMES = [row[0] for row in WEIGHTS]


def saved(file=None):
    try:
        data = json.loads(pathlib.Path(file or FILE).read_text())     # a path, or its text (MB_SCORING)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def table(file=None):
    """Every weight: what the window shows."""
    have = saved(file)
    out = []
    for name, group, label, _, _, default, most, explain in WEIGHTS:
        mine = have.get(name, {})
        out.append({"name": name, "group": group, "label": label, "default": default, "most": most, "explain": explain,
                    "value": float(mine.get("value", default)), "on": bool(mine.get("on", True))})
    return out


def check(values):
    """values: {name: {"value", "on"}} from the window. Returns them cleaned, or raises ValueError with what is wrong."""
    out = {}
    limits = {row[0]: (row[2], row[6]) for row in WEIGHTS}
    for name, setting in values.items():
        if name not in limits:
            raise ValueError(f"There is no weight called {name}.")
        label, most = limits[name]
        try:
            value = float(setting.get("value"))
        except (TypeError, ValueError):
            raise ValueError(f"{label}: not a number.") from None
        if not 0 <= value <= most:
            raise ValueError(f"{label}: must be between 0 and {most:g}.")
        out[name] = {"value": value, "on": bool(setting.get("on", True))}
    return out


def save(values, file=None):
    """Keeps only what differs from the defaults."""
    defaults = {row[0]: row[5] for row in WEIGHTS}
    keep = {name: s for name, s in check(values).items() if s["value"] != defaults[name] or not s["on"]}
    (file or FILE).write_text(json.dumps(keep, indent=1))
    return keep


def reset(file=None):
    (file or FILE).unlink(missing_ok=True)


def apply(file=None):
    """Puts the saved weights into their modules. Returns {name: weight used} for every weight."""
    used = {}
    for row in table(file):
        name = row["name"]
        _, _, _, module, attribute, *_ = WEIGHTS[NAMES.index(name)]
        target, _, owner = module.rpartition(".") if module.endswith(".Zoner") else (module, None, None)
        place = importlib.import_module(target)
        if owner:
            place = getattr(place, owner)
        weight = row["value"] if row["on"] else 0.0
        setattr(place, attribute, weight)
        used[name] = weight
    return used


def put(used):
    """The weights another PC's trainer used ({name: weight}, as apply() returned them there), into the modules here."""
    for name, weight in used.items():
        if name not in NAMES:
            continue
        _, _, _, module, attribute, *_ = WEIGHTS[NAMES.index(name)]
        target, _, owner = module.rpartition(".") if module.endswith(".Zoner") else (module, None, None)
        place = importlib.import_module(target)
        setattr(getattr(place, owner) if owner else place, attribute, weight)
