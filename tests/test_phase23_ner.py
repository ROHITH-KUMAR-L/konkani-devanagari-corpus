"""NER baselines: feature caching and parallel grid search do not change results."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

import ner_baselines as nb  # noqa: E402
from ner_common import Sentence, strip_suffix  # noqa: E402

GAZ = {("गोंय",): "LOC", ("भारत",): "LOC"}
SENTS = [
    Sentence({}, ["आज", "गोंयांत", "पावस", "पडलो"], ["O", "B-LOC", "O", "O"]),
    Sentence({}, ["डॉ", "प्रमोद", "सावंत", "हांणी", "सांगलें"], ["O", "B-PER", "I-PER", "O", "O"]),
    Sentence({}, ["भारताचो", "संघ", "जिखलो"], ["B-LOC", "O", "O"]),
    Sentence({}, ["2024", "वर्सा"], ["B-DATE", "O"]),
    Sentence({}, ["गोंय", "सरकार"], ["B-ORG", "I-ORG"]),
    Sentence({}, ["ताणें", "भारतांत", "प्रवास", "केलो"], ["O", "B-LOC", "O", "O"]),
]


class NerBaselineTests(unittest.TestCase):
    def test_cached_features_equal_fresh_features(self):
        for s in SENTS:
            first = nb.sent2features(s.tokens, GAZ)
            self.assertEqual(first, nb._sent2features(s.tokens, GAZ))
            self.assertIs(first, nb.sent2features(list(s.tokens), GAZ))
        self.assertEqual(strip_suffix("गोंयांत"), "गोंय")

    def test_parallel_grid_equals_serial(self):
        self.assertEqual(nb.pick_hparams(SENTS, GAZ, n_jobs=1), nb.pick_hparams(SENTS, GAZ, n_jobs=2))


if __name__ == "__main__":
    unittest.main()
