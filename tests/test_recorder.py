"""Only rounds played by a person are saved, with every input."""
import json
import pathlib
import tempfile
import time
import unittest

import numpy as np

import mbenv
from bot import fight, recorder


class Game:
    characters, full, delay, frame, cpu, still = [15, 12], [12000, 12000], 3, 0, 0, False

    def record(self):
        record = np.zeros(2 * fight.WORDS, np.int32)
        record.view(np.uint8)[recorder.CPU] = self.cpu
        return record

    def pad(self):
        return self.frame, 5 if self.still else self.frame % 9 + 1, 0


class RecorderTests(unittest.TestCase):
    def play(self, change=lambda game, saver, step: None, steps=40):
        with tempfile.TemporaryDirectory() as folder:
            game = Game()
            saver = recorder.Recorder(game, lambda: bytes(recorder.HISTORY_BYTES), folder=folder)
            saver.start()
            for step in range(steps):
                change(game, saver, step)
                saver.see(np.zeros((2, fight.OBS)), np.zeros((2, 2), int), (4, 1))
                for _ in range(4):
                    game.frame += 1
                    time.sleep(0.005)
            said = saver.finish(lives=[0.5, 0.0], level=3, bot="x")
            saver.close()
            files = list(pathlib.Path(folder).iterdir())
            self.assertEqual(len(files), int(said))
            if said:
                with np.load(files[0]) as saved:
                    return {key: saved[key] for key in saved.files}

    def test_a_person_is_saved(self):
        saved = self.play()
        about = json.loads(str(saved["about"]))
        self.assertEqual((about["characters"], about["level"], about["lives"]), ([15, 12], 3, [0.5, 0.0]))
        self.assertEqual(saved["record"].shape, (40, 2 * fight.WORDS))
        self.assertEqual(saved["seen"].shape, (40, 2, fight.OBS))
        self.assertEqual(saved["bot"].tolist()[0], [4, 1])
        self.assertGreater(len(saved["pads"]), 120)              # frames, not just the 40 decisions

    def test_the_games_cpu_is_not(self):
        self.assertIsNone(self.play(lambda game, saver, step: setattr(game, "cpu", 1)))

    def test_a_bot_for_part_of_the_round_is_not(self):
        self.assertIsNone(self.play(lambda game, saver, step: saver.drop() if step == 20 else None))

    def test_nobody_at_the_controller_is_not(self):
        self.assertIsNone(self.play(lambda game, saver, step: setattr(game, "still", True)))

    def test_a_moment_is_not(self):
        self.assertIsNone(self.play(steps=20))


if __name__ == "__main__":
    unittest.main()
