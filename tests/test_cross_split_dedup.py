import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_splits import drop_cross_split_duplicates, select_balanced  # noqa: E402

LONG = "एक दोन तीन चार पांच सा सात आठ"          # 8 words
SHORT = "होय ना"


class CrossSplitDedupTest(unittest.TestCase):
    def test_drops_long_exact_matches_from_dev_test_only(self):
        docs = {"a": [(LONG, 8), (SHORT, 2)],
                "b": [(LONG + "  ", 8), (SHORT, 2), ("वेगळें वाक्य", 2)],
                "c": [(" ".join(LONG.split()), 8)]}
        split_of = {"a": "train", "b": "dev", "c": "test"}
        out, dropped = drop_cross_split_duplicates(docs, split_of)
        self.assertEqual(out["a"], docs["a"])
        self.assertEqual([s for s, _ in out["b"]], [SHORT, "वेगळें वाक्य"])
        self.assertEqual(out["c"], [])
        self.assertEqual(dropped["dev"], {"sentences": 1, "tokens": 8})
        self.assertEqual(dropped["test"], {"sentences": 1, "tokens": 8})

    def test_seven_word_match_is_kept(self):
        seven = " ".join(LONG.split()[:7])
        docs = {"a": [(seven, 7)], "b": [(seven, 7)]}
        out, dropped = drop_cross_split_duplicates(docs, {"a": "train", "b": "test"})
        self.assertEqual(out["b"], docs["b"])
        self.assertEqual(dropped["test"]["sentences"], 0)

    def test_balanced_uses_filtered_tokens(self):
        docs = {"a": [(LONG, 8)], "b": [(LONG, 8)]}
        out, _ = drop_cross_split_duplicates(docs, {"a": "train", "b": "dev"})
        self.assertEqual(select_balanced(out, {"a": "x", "b": "y"}, 0.6), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
