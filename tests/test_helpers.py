"""Helpers on other PCs: the weakest-first schedule, and workers that join a training run over the network."""
import multiprocessing.connection, pathlib, tempfile, threading, time, unittest
import numpy as np
from bot import helpers, train
from tests.test_share import ShareTests


class ScheduleTests(unittest.TestCase):
    def test_fewest_decisions_first_and_not_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            schedule = helpers.Schedule(folder)
            schedule.add("akiha-aoko", 5000)
            first = schedule.next(3, busy=["aoko-aoko"])
            self.assertEqual(len(first), 3)
            self.assertNotIn("akiha-aoko", first)           # trained most
            self.assertNotIn("aoko-aoko", first)            # being played
            self.assertTrue(set(first).isdisjoint(schedule.next(3)))    # handed out already: not again
            schedule.save()
            self.assertEqual(helpers.Schedule(folder).counts, {"akiha-aoko": 5000})

    def test_the_whole_roster(self):
        with tempfile.TemporaryDirectory() as folder:
            every = helpers.Schedule(folder).next(100)
            self.assertEqual(len(every), 45)                 # 9 characters, mirrors too, either order once
            self.assertEqual(helpers.pair("saber", "aoko"), helpers.pair("aoko", "saber"))


def remote(port, key, mine, seen, close_after=None):
    """A helper's worker, as the network sees it."""
    connection = multiprocessing.connection.Client(("127.0.0.1", port), authkey=key.encode())
    connection.send(("join", mine, 1234, "saber", "mash", "laptop"))
    reply = connection.recv()
    seen.append(reply)
    if reply[0] == "refused":
        return
    connection.send(("ok", "Saber (#12) vs Mash (#20)"))
    collects = 0
    while True:
        try:
            name, *details = connection.recv()
        except EOFError:
            return
        seen.append((name, *details))
        if name == "close":
            return
        if name == "collect":
            collects += 1
            if close_after is not None and collects > close_after:
                connection.close()
                return
            connection.send(("ok", ({"adv": np.full(details[1], 7, np.float32)}, [{"from": "laptop"}])))
        else:
            connection.send(("ok", None))


class DoorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        helpers.KEY_FILE = pathlib.Path(self.folder.name) / "key.txt"
        self.crew = ShareTests.crew(ShareTests(), [0.0])
        self.crew.pairs = ["akiha-aoko"]
        self.crew.schedule = helpers.Schedule(self.folder.name)
        self.door = helpers.Door(self.crew, self.crew.schedule, {"seed": 1, "options": {"a": 1}, "weights": {"moon": 0.5},
                                                                 "env": {"MB_METER": "1"}}, port=0)
        self.port, self.seen = self.door.listener.address[1], []

    def tearDown(self):
        self.door.close()
        self.crew.close = None
        for pipe in self.crew.pipes:
            try:
                pipe.send(("close",))
            except OSError:
                pass
        self.folder.cleanup()

    def join(self, close_after=None):
        self.crew.ask("pool", None, "older bot")
        threading.Thread(target=remote, args=(self.port, helpers.key(), helpers.version(), self.seen, close_after), daemon=True).start()
        for _ in range(100):
            if self.crew.ready:
                return
            time.sleep(0.05)
        self.fail("the helper never got in")

    def test_a_helper_catches_up_shares_the_collect_and_is_counted(self):
        self.join()
        self.assertEqual(self.seen[0][0], "setup")
        self.assertEqual(self.seen[0][4:], ({"moon": 0.5}, {"MB_METER": "1"}))      # the trainer's weights and flags
        self.assertIn(("pool", None, "older bot"), self.seen)                          # caught up before playing
        self.crew.ask("stage", 0.5)
        self.assertIn(("stage", 0.5), self.seen)                                       # kept up while waiting
        self.crew.send("collect", "weights", 2048, False, 0.0)
        parts = self.crew.receive()
        self.assertEqual(len(parts), 2)
        self.assertEqual(sum(len(part[0]["adv"]) for part in parts), 2048)            # the same total as without helpers
        self.assertIn("[laptop]", self.crew.got_names[1])
        self.assertEqual(set(self.crew.schedule.counts), {"akiha-aoko", "mash-saber"})
        self.assertIn("mash-saber", self.crew.playing())

    def test_a_helper_that_leaves_does_not_stop_the_training(self):
        self.join(close_after=0)
        self.crew.send("collect", "weights", 2048, False, 0.0)
        parts = self.crew.receive()
        self.assertEqual(sum(len(part[0]["adv"]) for part in parts), 2048)
        self.assertEqual(len(self.crew.pipes), 1)                                     # let go
        self.crew.send("collect", "weights", 2048, False, 0.0)
        self.assertEqual(len(self.crew.receive()), 1)

    def test_other_code_is_refused(self):
        remote(self.port, helpers.key(), "different", self.seen)
        self.assertEqual(self.seen[0][0], "refused")
        self.assertFalse(self.crew.ready)

    def test_a_wrong_key_gets_nothing(self):
        with self.assertRaises((multiprocessing.AuthenticationError, EOFError, ConnectionError)):
            remote(self.port, "wrong", helpers.version(), self.seen)
        self.assertEqual(self.seen, [])


if __name__ == "__main__":
    unittest.main()
