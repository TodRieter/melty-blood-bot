import sys
import pathlib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import match_test


class ShareTests(unittest.TestCase):
    def test_copies_of_one_matchup_split_its_matches(self):
        copies = {1: ("aoko", "akiha"), 2: ("saber", "mash"), 3: ("aoko", "akiha")}
        self.assertEqual(match_test.shares(copies, 30), {1: 15, 3: 15, 2: 30})
        self.assertEqual(sum(match_test.shares({1: ("a", "b"), 2: ("a", "b"), 3: ("a", "b"), 4: ("a", "b")}, 30).values()), 30)

    def test_two_versions_from_one_folder_get_their_own_names(self):
        P = pathlib.Path
        self.assertEqual(match_test.label(P("runs/reads-fast/latest.pt")), "reads-fast")
        self.assertEqual(match_test.label(P("runs/reads-fast/at-20.1m.pt")), "reads-fast/at-20.1m")


if __name__ == "__main__":
    unittest.main()
