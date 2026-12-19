"""The whole play program against a pretend game: two rounds, then the menu, then the game closes."""
import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

import mbenv
from bot import fight, habits, levels, play, profiles, recorder


class Pretend(play.Game):
    """Player 1 loses health until the round is over; the next round follows, then the menu."""

    def __init__(self, pid):
        self.env, self.delay, self.rng = mock.Mock(), 0, np.random.default_rng(0)
        self.env.get.return_value = 0
        self.env.actors = lambda: (np.zeros(0, np.uint32), np.zeros((0, 4), np.uint8))
        self._shift, self.max_decisions, self.listed = 0, 900, True
        self.moves, self.commit, self.seen = fight.moves.MoveList(), fight.Commit(), []
        self.history = np.zeros((2, fight.HISTORY, fight.HISTORY_ROW), np.float32)
        self.books = [habits.Book(0), habits.Book(1)]
        self.simpal = levels.SimPaL(pathlib.Path(tempfile.mkdtemp()) / 'simpal.json')
        self.frame, self.had, self.acted, self.step_, self.round = 0, [], [], 0, 0
        self.full, self.lives = [1, 1], [1, 1]
        Pretend.last = self

    def take(self, after=None, timeout=0.25):
        if self.round == 2:
            play.alive = lambda pid: False
            raise mbenv.EnvError("menu")
        self.frame += 4
        self.step_ += 1
        record = np.zeros(2 * fight.WORDS, np.int32)
        for side, life in ((0, max(0, 12000 - 1000 * self.step_)), (1, 12000)):
            record[side * fight.WORDS + fight.HEALTH] = 12000 if self.step_ > 20 else life
            record[side * fight.WORDS + fight.X] = 30000 * side
            record[side * fight.WORDS + fight.PATTERN] = 620 if record[side * fight.WORDS + fight.HEALTH] <= 0 else 0
        record.view(np.uint8)[fight.CHARACTER], record.view(np.uint8)[mbenv.PLAYER_BYTES + fight.CHARACTER] = 12, 20
        if self.step_ > 20:
            self.step_, self.round = 0, self.round + 1
        self._record = record

    def meet(self, character):
        super().meet(character, tempfile.gettempdir())

    def know(self):
        pass

    def pad(self):
        return self.frame, self.frame // 4 % 9 + 1, 0

    def have(self, sides):
        self.had.append(tuple(sides))

    def act(self, actions):
        self.acted.append(tuple(actions))
        super().act(actions)


class TwoMatches(Pretend):
    """Two rounds, the menu for a moment, then another match of two rounds."""

    def take(self, after=None, timeout=0.25):
        if self.round == 2 and not getattr(self, "menu_seen", False):
            self.menu_seen = True
            raise mbenv.EnvError("menu")
        if self.round == 4:
            play.alive = lambda pid: False
            raise mbenv.EnvError("menu")
        return super().take(after, timeout) if self.round != 2 else self.again(after, timeout)

    def again(self, after, timeout):
        self.round = 2.5                    # past the menu check of Pretend
        super().take(after, timeout)
        self.round = 2 if self.round == 2.5 else 3


class Net:
    remembers, forgot = 0, 0

    def __init__(self, state):
        pass

    def forget(self):
        Net.forgot += 1

    def act(self, obs, frames, rng, lean=None):
        assert len(obs) == 1
        return np.array([1]), np.array([0]), None, None


class Remembers(Net):
    """A network with a memory of two numbers that counts its decisions."""
    remembers = 2

    def __init__(self, state):
        self.mind = {}

    def forget(self):
        self.mind.clear()

    def act(self, obs, frames, rng, lean=None):
        self.mind[1] = self.mind.get(1, np.zeros(2, np.float32)) + 1
        self.before = [self.mind[1]]
        return super().act(obs, frames, rng, lean)


def run(*words, folder=None, net=Net, game=None):
    said = []
    peek = mock.MagicMock()
    peek.Game.return_value.read.return_value = bytes(0x1F8)
    saver = lambda game, history, say: recorder.Recorder(game, history, say, folder or tempfile.mkdtemp())
    path = mock.MagicMock()
    path.__str__.return_value = "best.pt"
    path.name, path.parent.name = "best.pt", "pretend"
    path.stat.return_value.st_mtime = 1.0
    live = mock.Mock()
    live.state.return_value = ({}, path)
    with mock.patch.multiple(play, Game=game or Pretend, Live=lambda only: live, Fast=net, training=lambda: [], running=lambda: 1,
                             alive=lambda pid: True, sound_on=lambda pid: None, say=said.append, peek=peek,
                             recorder=mock.Mock(Recorder=saver, HISTORY=0, HISTORY_BYTES=0)), \
            mock.patch.object(play.Levels, "watch", lambda self: None), mock.patch.object(play.Levels, "follow", lambda *a: False), \
            mock.patch.object(play, "MEMORY", pathlib.Path(tempfile.mkdtemp())), \
            mock.patch.object(sys, "argv", ["play", *words]), redirect_stdout(io.StringIO()):
        play.main()
    return Pretend.last, said


class LoopTests(unittest.TestCase):
    def test_a_second_match_starts_with_the_bots_still_there(self):
        """The health of both players once took the name of the list of bots, and the second match ended the program."""
        Net.forgot = 0
        game, said = run(game=TwoMatches)
        self.assertEqual(sum(line.startswith("fight: ") for line in said), 2, said)
        self.assertEqual(Net.forgot, 4)          # two matches, a network for each player

    def test_a_profile_keeps_the_memory_from_one_match_to_the_next(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(profiles, "PROFILES", pathlib.Path(folder)):
            ident = profiles.create("Tester")
            _, said = run("--profile", ident, net=Remembers)
            file = pathlib.Path(folder) / ident / "memory-pretend-20-vs-12.npz"
            with np.load(file) as saved:
                first = saved["side1"].copy()
            self.assertGreater(first[0], 10)
            self.assertTrue(any("starts to remember you" in line for line in said), said)
            _, said = run("--profile", ident, net=Remembers)
            with np.load(file) as saved:
                self.assertGreater(saved["side1"][0], first[0])       # it went on from where it was
            self.assertTrue(any("player 2 remembers you from the last match" in line for line in said), said)
            self.assertIsNotNone(profiles.info(ident)["used"])

    def test_without_a_profile_every_match_is_fresh(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(profiles, "PROFILES", pathlib.Path(folder)):
            _, said = run(net=Remembers)
            self.assertEqual(list(pathlib.Path(folder).iterdir()), [])
        self.assertTrue(any("fresh memory" in line for line in said), said)

    def test_two_bots_keep_what_player_2_remembers_about_player_1_apart(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(profiles, "PROFILES", pathlib.Path(folder)):
            ident = profiles.create()
            _, said = run("--watch", "--profile", ident, net=Remembers)
            self.assertTrue(any("starts to remember the bot on player 1" in line for line in said), said)
            files = [file.name for file in (pathlib.Path(folder) / ident).glob("memory-*")]
            self.assertEqual(files, ["memory-pretend-vs-pretend-20-vs-12.npz"])       # not the memory of you
            _, said = run("--watch", "--profile", ident, net=Remembers)
            self.assertTrue(any("remembers the bot on player 1 from the last match" in line for line in said), said)

    def test_you_against_the_bot(self):
        game, said = run()
        self.assertEqual(set(game.acted), {(1,)})
        self.assertEqual(set(game.had), {(1,)})
        self.assertTrue(any("rounds: you 0, bot 1" in line for line in said), said)

    def test_a_pause_is_no_new_match(self):
        """Full health, the score and what the network remembers stay. Between rounds it is not told to forget either."""
        Net.forgot = 0
        game, _ = run()
        self.assertEqual(Net.forgot, 2)          # one match, a network for each player
        game.characters, game.full, game.score = [12, 20], [12000, 12000], [1, 0]
        row = np.zeros(2 * fight.WORDS, np.int32)
        game._record = row
        row.view(np.uint8)[fight.CHARACTER], row.view(np.uint8)[mbenv.PLAYER_BYTES + fight.CHARACTER] = 12, 20
        for lives, resumed, full, score in (((5000, 12000), True, 12000, [1, 0]), ((12000, 12000), False, 12000, [0, 0])):
            row[fight.HEALTH], row[fight.WORDS + fight.HEALTH] = lives
            game.new_fight()
            self.assertEqual((game.resumed, game.full[0], game.score), (resumed, full, score))

    def test_two_bots_and_the_menus_stay_yours(self):
        game, said = run("--watch")
        self.assertEqual(set(game.acted), {(0, 1)})
        self.assertIn((0, 1), game.had)
        self.assertEqual(game.had[-1], (1,))
        self.assertTrue(any("Saber vs Mash, both played by bots (pretend and pretend)" in line for line in said), said)
        self.assertTrue(any("round to Mash (player 2). rounds: 0 - 1" in line for line in said), said)
        self.assertFalse(any("noticed" in line or "now trying" in line for line in said), said)

    def test_only_rounds_you_play_are_saved(self):
        for words, files in (([], 1), (["--watch"], 0)):
            with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(recorder, SHORTEST=1, CHANGES=0):
                _, said = run(*words, folder=folder)
                self.assertEqual(bool(list(pathlib.Path(folder).iterdir())), bool(files))
                self.assertEqual(any("round saved" in line for line in said), bool(files), said)

    def test_simpal_changes_after_a_round_you_played(self):
        with mock.patch.multiple(recorder, SHORTEST=1, CHANGES=0):
            game, said = run("--level", "6")
            self.assertTrue(any("SimPaL makes more mistakes next round" in line for line in said), said)
            self.assertGreater(game.simpal.handicap(12, 20), levels.SIMPAL_START)
            game, said = run("--level", "6", "--watch")
            self.assertFalse(any("next round" in line for line in said), said)

    def test_the_window_gets_what_each_bot_saw_and_chose(self):
        from bot import view
        sent = []
        with mock.patch.object(play.Window, "open", lambda self, sides: None), \
                mock.patch.object(view.Feed, "send", lambda self, *message: sent.append(view.unpack(view.pack(*message)))):
            for words, sides in ((["--view"], [1]), (["--view", "--watch"], [0, 1])):
                sent.clear()
                game, _ = run(*words)
                self.assertEqual(len(sent), len(game.acted))
                info, arrays = sent[-1]
                self.assertEqual([bot["side"] for bot in info["bots"]], sides)
                self.assertEqual(info["names"], ["Saber", "Mash"])
                self.assertEqual(arrays["obs"].shape, (2, view.SENT))
                self.assertEqual(info["bots"][0]["leaning"], len(sides) == 1)


if __name__ == "__main__":
    unittest.main()
