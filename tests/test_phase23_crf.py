"""BiLSTM-CRF: log-partition, gold score and Viterbi against brute force on tiny cases."""
import itertools
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from ner_bilstm_crf import TAG_NAMES, BiLSTMCRF  # noqa: E402

T = len(TAG_NAMES)


def path_score(model, emissions, path):
    transitions, starts = model._scores()
    s = starts[path[0]] + emissions[0, path[0]]
    for a, b, k in zip(path, path[1:], range(1, len(path))):
        s = s + transitions[a, b] + emissions[k, b]
    return s + model.end_transitions[path[-1]]


def legacy_decode(model, emissions, lengths):
    """The original per-sentence Viterbi (commit bc8e1a7), kept as a reference."""
    transitions, starts = model._scores()
    outputs = []
    for row, length in zip(emissions, lengths.tolist()):
        score = starts + row[0]
        history = []
        for step in range(1, length):
            score, back = (score.unsqueeze(1) + transitions).max(dim=0)
            score = score + row[step]
            history.append(back)
        last = int((score + model.end_transitions).argmax())
        path = [last]
        for back in reversed(history):
            last = int(back[last])
            path.append(last)
        outputs.append(list(reversed(path)))
    return outputs


class CrfBruteForceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = BiLSTMCRF(5, 5, T, embedding_dim=4, hidden_dim=4)
        with torch.no_grad():
            self.model.transitions.normal_()
            self.model.start_transitions.normal_()
            self.model.end_transitions.normal_()
        self.lengths = torch.tensor([3, 1, 2])
        self.emissions = torch.randn(3, 3, T)
        self.mask = torch.arange(3).unsqueeze(0) < self.lengths.unsqueeze(1)

    def brute(self, row):
        n = int(self.lengths[row])
        paths = list(itertools.product(range(T), repeat=n))
        scores = torch.stack([path_score(self.model, self.emissions[row], p) for p in paths])
        return torch.logsumexp(scores, 0), list(paths[int(scores.argmax())]), paths, scores

    def test_nll_equals_brute_force_with_padding(self):
        tags = torch.full((3, 3), -100, dtype=torch.long)
        gold_paths = [[1, 2, 2], [3], [0, 5]]       # B-PER I-PER I-PER | B-LOC | O B-ORG
        for r, p in enumerate(gold_paths):
            tags[r, :len(p)] = torch.tensor(p)
        with torch.no_grad():
            nll = self.model.neg_log_likelihood(self.emissions, tags, self.mask)
        expected = []
        for r, p in enumerate(gold_paths):
            log_z = self.brute(r)[0]
            expected.append(log_z - path_score(self.model, self.emissions[r], p))
        self.assertAlmostEqual(nll.item(), torch.stack(expected).mean().item(), places=3)

    def test_viterbi_matches_brute_force_and_legacy(self):
        decoded = self.model.decode(self.emissions, self.lengths)
        self.assertEqual(decoded, legacy_decode(self.model, self.emissions, self.lengths))
        for r in range(3):
            self.assertEqual(decoded[r], self.brute(r)[1])

    def test_decoded_paths_are_valid_bio(self):
        torch.manual_seed(1)
        emissions = torch.randn(8, 6, T) * 5
        lengths = torch.tensor([6, 5, 4, 3, 2, 1, 6, 2])
        for path in self.model.decode(emissions, lengths):
            tags = [TAG_NAMES[i] for i in path]
            prev = None
            for tag in tags:
                if tag.startswith("I-"):
                    self.assertEqual(prev, tag[2:])
                prev = tag[2:] if tag != "O" else None


if __name__ == "__main__":
    unittest.main()
