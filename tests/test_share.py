"""Crew shares a collect out in pieces, so a fast copy does more and none waits long for the slowest."""
import multiprocessing, threading, time, unittest
import numpy as np
from bot import train


def worker(pipe, delay):
    while True:
        name, *details = pipe.recv()
        if name == "close":
            return
        if name not in ("collect", "evaluate"):
            pipe.send(("ok", None))
            continue
        want = details[1]
        time.sleep(delay)
        pipe.send(("ok", ({"adv": np.full(want, delay, np.float32)}, [{"delay": delay}])))


class ShareTests(unittest.TestCase):
    def crew(self, delays):
        crew = train.Crew.__new__(train.Crew)
        crew.pipes, self.threads = [], []
        for delay in delays:
            ours, theirs = multiprocessing.Pipe()
            thread = threading.Thread(target=worker, args=(theirs, delay), daemon=True)
            thread.start()
            crew.pipes.append(ours)
            self.threads.append(thread)
        crew.local, crew.dead, crew.ready, crew.lock, crew.schedule = len(crew.pipes), set(), [], threading.Lock(), None
        crew.kinds = {"pool": [], "anchor": [], "rival": {}, "stage": None, "fade": None}
        crew.names, crew.pairs = [f"game {at}" for at in range(len(crew.pipes))], ["?"] * len(crew.pipes)
        return crew

    def test_the_total_is_kept_and_the_fast_copy_does_more(self):
        crew = self.crew([0.01, 0.2])
        crew.send("collect", "state", 2048, False, 0.0)
        began = time.time()
        parts = crew.receive()
        took = time.time() - began
        self.assertEqual(len(parts), 2)
        fast, slow = (len(part[0]["adv"]) for part in parts)
        self.assertEqual(fast + slow, 2 * 2048)
        self.assertGreater(fast, slow)
        self.assertTrue((parts[0][0]["adv"] == 0.01).all() and (parts[1][0]["adv"] == 0.2).all())     # each copy's own, in order
        self.assertEqual(parts[1][1], [{"delay": 0.2}] * (slow // (2048 // train.PIECES)))
        self.assertLess(took, 0.35)          # one piece of the slow copy, not two
        for pipe in crew.pipes:
            pipe.send(("close",))

    def test_other_requests_are_answered_as_before(self):
        crew = self.crew([0.0])
        crew.send("evaluate", None, 2048)
        self.assertEqual(len(crew.receive()), 1)
        crew.pipes[0].send(("close",))


if __name__ == "__main__":
    unittest.main()
