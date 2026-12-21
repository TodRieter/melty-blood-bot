"""Works through the training queue of the Melty Bot window, one job after the other, also when the window is closed.

    pyw -3.13 -m bot.runner         the Melty Bot window starts it when there is something to do

runs/queue.json: the jobs. runs/queue.log: what they said. runs/queue.stop: stop now (the job saves first). Only one runs.
"""
import json
import os
import pathlib
import subprocess
import time

from . import play, trainer

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
QUEUE, LOG, STOP, LOCK = (RUNS / name for name in ("queue.json", "queue.log", "queue.stop", "runner.pid"))
FIELDS = ("pairs", "minutes", "throws", "start", "memory", "rivals", "title", "give", "gpu", "reads", "shots")
TRIAL_FIELDS = FIELDS + ("variants", "decisions", "matches", "generations", "population")     # a scoring trial (bot/trials.py)


def jobs(file=None):
    file = file or QUEUE
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []


def save(rows, file=None):
    file = file or QUEUE
    part = file.with_suffix(".part")
    part.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    part.replace(file)


def change(job_id, file=None, **values):
    """Change one job in the file, which the window may have changed meanwhile."""
    rows = jobs(file)
    for row in rows:
        if row["id"] == job_id:
            row.update(values)
    save(rows, file)


def say(text, file=None):
    file = file or LOG
    with open(file, "a", encoding="utf-8") as log:
        log.write(time.strftime("%H:%M ") + text + "\n")


def notify(title, text):
    """A Windows notification in the corner of the screen. Nothing happens if Windows will not show it."""
    quote = lambda value: value.replace("'", "''").replace("&", "and").replace("<", "").replace(">", "")
    script = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
              "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
              f"$t = $x.GetElementsByTagName('text'); $t.Item(0).InnerText = '{quote(title)}'; $t.Item(1).InnerText = '{quote(text)}';"
              "$n = [Windows.UI.Notifications.ToastNotification]::new($x);"
              "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Melty Bot').Show($n)")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=20,
                       creationflags=trainer.HIDDEN)
    except (OSError, subprocess.SubprocessError):
        pass


def running(lock=None, lines=None):
    """The process id of the runner that is working, or None. lines: play.python_programs(), if read already."""
    lock = lock or LOCK
    if not lock.exists():
        return None
    try:
        pid = int(lock.read_text())
    except ValueError:
        return None
    lines = play.python_programs() if lines is None else lines
    return pid if pid != os.getpid() and any(line.startswith(f"{pid} ") and "bot.runner" in line for line in lines) else None


def main(make=trainer.Job, wait=60, others=trainer.others):
    if running():
        return
    LOCK.write_text(str(os.getpid()))
    STOP.unlink(missing_ok=True)
    try:
        while not STOP.exists():
            waiting = [row for row in jobs() if row["state"] == "waiting"]
            if not waiting:
                return
            if others():
                change(waiting[0]["id"], note="waits for the training that runs now")
                time.sleep(wait)
                continue
            row = waiting[0]
            change(row["id"], state="running", began=time.time(), note="")
            say(f"Starting: {row['title']}")
            if row.get("kind") == "trial":
                from .trials import Trial
                job = Trial(**{key: row[key] for key in TRIAL_FIELDS if key in row}, say=say, folder=row["folder"])
            else:
                job = make(**{key: row[key] for key in FIELDS if key in row}, say=say, folder=row["folder"])
            done = [False]

            def stopper():
                while not done[0]:
                    if STOP.exists() or any(r["id"] == row["id"] and r.get("cancel") for r in jobs()):
                        job.stop()
                        return
                    time.sleep(2)
            import threading
            threading.Thread(target=stopper, daemon=True).start()
            finished = job.run()
            done[0] = True
            state = "done" if finished else "stopped"
            change(row["id"], state=state, ended=time.time())
            notify("Melty Bot: " + ("training done" if finished else "training stopped"),
                   f"{row['title']}. Open Melty Bot to see what changed.")
    finally:
        LOCK.unlink(missing_ok=True)
        STOP.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
