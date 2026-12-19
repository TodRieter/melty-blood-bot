"""Is the training getting anywhere? Judges a run from large checks against opponents that never change.

Every check fights each yardstick and gives a Reading: the mean health swing a fight (dealt minus taken, in full
health bars) and its standard error. verdict() ends a run that gained nothing beyond the noise in an hour, or that
clearly fell, each seen in two checks in a row, so that one unlucky check ends nothing. The readings are kept in <run>/progress.jsonl, so a restarted run carries on.
"""
import dataclasses
import json
import math

import numpy as np

WINDOW = 60             # minutes a run may go without a gain
SURE = 1.96             # standard errors, for 95%


@dataclasses.dataclass
class Reading:
    minutes: float
    scores: dict        # yardstick: (mean swing, standard error)


def score(swings):
    swings = np.asarray(swings, float)
    return float(swings.mean()), float(swings.std(ddof=1) / math.sqrt(len(swings)))


def changes(new, old):
    """{yardstick: 1 for a gain beyond the noise, -1 for a fall, 0 for neither}"""
    out = {}
    for name in new.scores.keys() & old.scores.keys():
        (a, b), (c, d) = new.scores[name], old.scores[name]
        out[name] = 0 if abs(a - c) <= SURE * math.hypot(b, d) else 1 if a > c else -1
    return out


def hour_ago(readings, window):
    """The newest reading at least the window older than the last, or None."""
    return next((r for r in reversed(readings[:-1]) if readings[-1].minutes - r.minutes >= window), None)


def falls(readings, window):
    if len(readings) < 2:
        return set()
    old = hour_ago(readings, window) or readings[0]
    return {name for name, change in changes(readings[-1], old).items() if change < 0}


def gains(readings, window):
    """Yardsticks with a gain over an hour, or None when the run is too young to say."""
    old = hour_ago(readings, window) if readings else None
    return None if old is None else sorted(n for n, change in changes(readings[-1], old).items() if change > 0)


def verdict(readings, window=WINDOW):
    """("go on", "flat" or "falling", why)"""
    twice = falls(readings, window) & falls(readings[:-1], window)
    if twice:
        return "falling", "clearly worse twice in a row against: " + ", ".join(sorted(twice))
    won = gains(readings, window)
    if won is None:
        return "go on", "too early to tell"
    past = readings[-1].minutes - hour_ago(readings, window).minutes
    if won:
        return "go on", f"better than {past:.0f} minutes ago against: " + ", ".join(won)
    if gains(readings[:-1], window) == []:
        return "flat", f"no gain beyond the noise in {past:.0f} minutes, twice in a row"
    return "go on", f"no gain beyond the noise in {past:.0f} minutes; ends if the next check agrees"


def better(new, best):
    names = new.scores.keys() & best.scores.keys()
    gain = sum(new.scores[n][0] - best.scores[n][0] for n in names) / len(names)
    noise = math.sqrt(sum(new.scores[n][1] ** 2 + best.scores[n][1] ** 2 for n in names)) / len(names)
    return gain > noise


def add(folder, reading, best, matchups=()):
    with open(folder / "progress.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps({"minutes": reading.minutes, "scores": reading.scores, "best": bool(best),
                               "matchups": sorted(matchups)}) + "\n")


def read(folder, matchups=None):
    """(all readings, the best version's reading or None). With matchups: refuses readings from other ones, because
    some characters win far more than others and the numbers would not compare."""
    path, readings, best = folder / "progress.jsonl", [], None
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        row = json.loads(line)
        if matchups is not None and row["matchups"] != sorted(matchups):
            raise SystemExit(f"{folder} was measured on {', '.join(row['matchups'])}, not on "
                             f"{', '.join(sorted(matchups))}. Open the same matchups or use a new folder.")
        readings.append(Reading(row["minutes"], {name: tuple(pair) for name, pair in row["scores"].items()}))
        best = readings[-1] if row["best"] else best
    return readings, best
