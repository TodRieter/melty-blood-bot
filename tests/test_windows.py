"""Each bot in a window of its own, to record a video."""
import pathlib
import socket
import unittest
from unittest import mock

from bot import view

SCREENS = [(0, 0, 1920, 1080, True), (-1920, 0, 0, 1080, False), (1920, 0, 4480, 1440, False)]


class PlaceTests(unittest.TestCase):
    def test_side_by_side_on_a_screen_the_game_is_not_on(self):
        one, two = view.places([0, 1], SCREENS)
        self.assertEqual(one[2:], two[2:])
        self.assertEqual(one[2], one[3])                    # square
        for x, y, size, _ in (one, two):
            self.assertTrue(-1920 <= x and x + size <= 0 and 0 <= y and y + size <= 1080 - 40)
        self.assertGreaterEqual(two[0], one[0] + one[2])

    def test_with_one_screen_they_still_fit(self):
        for x, y, size, _ in view.places([0, 1], SCREENS[:1]):
            self.assertTrue(0 <= x and x + size <= 1920 and y + size <= 1040)

    def test_one_bot_gets_one_window(self):
        self.assertEqual(len(view.places([1], SCREENS)), 1)


class OpenTests(unittest.TestCase):
    def test_plain_windows_that_keep_drawing_when_covered(self):
        with mock.patch.object(view, "browser", lambda: pathlib.Path("edge.exe")), \
                mock.patch.object(view, "screens", lambda: SCREENS), mock.patch("subprocess.Popen") as start:
            view.open_windows([0, 1], 8377)
        lines = [" ".join(map(str, call.args[0])) for call in start.call_args_list]
        self.assertIn("--app=http://127.0.0.1:8377/#player=1", lines[0])
        self.assertIn("--app=http://127.0.0.1:8377/#player=2", lines[1])
        self.assertTrue(all("CalculateNativeWinOcclusion" in line for line in lines))
        # A new Edge profile signs itself in, syncs the user's extensions and opens their pages: not in a video.
        self.assertTrue(all("--guest" in line and "--disable-extensions" in line and "--disable-sync" in line for line in lines))

    def test_the_windows_open_for_a_fight_that_is_already_shown(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken, mock.patch.object(view, "open_windows") as opened:
            taken.bind(("127.0.0.1", 0))
            port = taken.getsockname()[1]
            with mock.patch("sys.argv", ["view", "--port", str(port), "--windows", "12"]), self.assertRaises(SystemExit) as end:
                view.main()
        self.assertEqual(end.exception.code, 0)
        opened.assert_called_once_with([0, 1], port)

    def test_without_such_a_browser_the_normal_one_opens_them(self):
        with mock.patch.object(view, "browser", lambda: None), mock.patch("webbrowser.open") as start:
            view.open_windows([0, 1], 8377)
        self.assertEqual(start.call_count, 2)


if __name__ == "__main__":
    unittest.main()
