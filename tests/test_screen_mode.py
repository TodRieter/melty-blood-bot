"""The live game and the training copies share one settings file, so each start writes its own screen mode."""
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import melty

INI = b"[System]\r\nWindowed= 1\r\nBpp= 32\r\nPosX= 40\r\nPosY= 9\r\nScreenW= 1280\r\nScreenH= 720\r\nUseVSync= 1\r\n"


class ScreenTests(unittest.TestCase):
    def test_live_is_borderless_full_hd_and_the_rest_stays(self):
        self.assertEqual(melty.with_screen(INI, melty.LIVE_SCREEN),
                         b"[System]\r\nWindowed= 2\r\nBpp= 32\r\nPosX= 0\r\nPosY= 0\r\nScreenW= 1920\r\nScreenH= 1080\r\nUseVSync= 1\r\n")

    def test_a_training_copy_goes_back_to_the_small_window(self):
        live = melty.with_screen(INI, melty.LIVE_SCREEN)
        self.assertIn(b"Windowed= 1\r\n", melty.with_screen(live, melty.TRAINING_SCREEN))
        self.assertIn(b"ScreenW= 1280\r\n", melty.with_screen(live, melty.TRAINING_SCREEN))

    def test_the_file_is_written_before_the_game_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            ini = pathlib.Path(folder, "winsave", "1", "_App.ini")
            ini.parent.mkdir(parents=True)
            ini.write_bytes(INI)
            seen = []

            def run(*_, **__):
                seen.append(ini.read_bytes())
                return mock.Mock(returncode=0, stdout="77")

            with mock.patch.object(melty, "GAME", pathlib.Path(folder)), mock.patch("subprocess.run", run):
                self.assertEqual(melty.start(melty.LIVE_SCREEN), 77)
                melty.start()
            self.assertIn(b"Windowed= 2", seen[0])
            self.assertIn(b"Windowed= 1", seen[1])


if __name__ == "__main__":
    unittest.main()
