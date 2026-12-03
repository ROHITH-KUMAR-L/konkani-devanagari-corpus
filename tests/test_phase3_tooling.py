"""Tests for the Phase 3 gold-NER and transformer tooling (no model downloads)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))
sys.path.insert(0, str(ROOT / "scripts"))

from dapt_mlm import pack_blocks  # noqa: E402
from ner_agreement import agreement_rows, align, cohen_kappa, span_f1  # noqa: E402
from ner_common import Sentence, write_conll  # noqa: E402
from ner_gold_sample import equal_allocation, merge, output_sets, to_labelstudio  # noqa: E402
from ner_labelstudio_convert import convert, result_to_tags  # noqa: E402
from ner_transformer import TAG2ID, align_labels, repair_bio  # noqa: E402


class KappaTest(unittest.TestCase):
    def test_perfect_and_chance(self):
        self.assertEqual(cohen_kappa(list("ABAB"), list("ABAB")), 1.0)
        self.assertEqual(cohen_kappa(list("OOOO"), list("OOOO")), 1.0)
        # po = 0.5, pe = 0.5 -> kappa 0
        self.assertAlmostEqual(cohen_kappa(list("AABB"), list("ABAB")), 0.0)

    def test_known_value(self):
        a = ["O", "O", "B-PER", "O", "B-LOC", "O"]
        b = ["O", "O", "B-PER", "O", "O", "O"]
        # po = 5/6; pe = (5*4 + 1*1) / 36 = 21/36 -> (30-21)/(36-21) = 0.6
        self.assertAlmostEqual(cohen_kappa(a, b), 0.6)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            cohen_kappa(["O"], ["O", "O"])


class SpanF1Test(unittest.TestCase):
    def test_exact_match_only(self):
        a = [["B-PER", "I-PER", "O", "B-LOC"]]
        b = [["B-PER", "O", "O", "B-LOC"]]          # PER boundary differs
        p, r, f, na, nb = span_f1(a, b)
        self.assertEqual((na, nb), (2, 2))
        self.assertAlmostEqual(f, 0.5)

    def test_symmetric_and_empty(self):
        a = [["B-ORG", "I-ORG", "O"], ["O", "O"]]
        b = [["B-ORG", "I-ORG", "B-DATE"], ["O", "O"]]
        self.assertAlmostEqual(span_f1(a, b)[2], span_f1(b, a)[2])
        self.assertEqual(span_f1([["O"]], [["O"]])[2], 1.0)

    def test_type_mismatch_counts_as_error(self):
        self.assertEqual(span_f1([["B-PER"]], [["B-LOC"]])[2], 0.0)

    def test_files_and_rows(self):
        with tempfile.TemporaryDirectory() as d:
            toks = ["गोंयांत", "प्रमोद", "सावंत"]
            tagsets = [["B-LOC", "B-PER", "I-PER"], ["B-LOC", "B-PER", "O"], ["O", "B-PER", "I-PER"]]
            files = []
            for k, tags in enumerate(tagsets):
                path = Path(d) / f"ann{k}.conll"
                write_conll(path, [Sentence({"sent_id": "s1"}, toks, tags)])
                files.append(path)
            rows = agreement_rows(align(files))
            self.assertEqual(len(rows), 4)                # 3 pairs + mean
            self.assertEqual(rows[-1]["annotator_a"], "mean")
            self.assertAlmostEqual(rows[0]["span_f1"], 0.5)


class AlignLabelsTest(unittest.TestCase):
    def test_first_subword_labels(self):
        pieces = [[10, 11], [12], [13, 14, 15]]
        ids, labels, kept = align_labels(pieces, ["B-PER", "I-PER", "O"], [1], [2], max_len=32)
        self.assertEqual(ids, [1, 10, 11, 12, 13, 14, 15, 2])
        self.assertEqual(labels, [-100, TAG2ID["B-PER"], -100, TAG2ID["I-PER"], TAG2ID["O"], -100, -100, -100])
        self.assertEqual(kept, 3)

    def test_truncation_keeps_whole_words(self):
        pieces = [[10, 11], [12, 13], [14]]
        ids, labels, kept = align_labels(pieces, ["O", "B-LOC", "O"], [1], [2], max_len=5)
        self.assertEqual(kept, 1)                    # second word would not fit in 5 - 2 slots
        self.assertEqual(ids, [1, 10, 11, 2])
        self.assertEqual(len(ids), len(labels))

    def test_repair_bio(self):
        self.assertEqual(repair_bio(["I-PER", "I-PER", "O", "I-LOC", "B-ORG", "I-LOC"]),
                         ["B-PER", "I-PER", "O", "B-LOC", "B-ORG", "B-LOC"])


class LabelStudioTest(unittest.TestCase):
    def test_round_trip(self):
        s = Sentence({"sent_id": "g1", "text": "x"}, ["डॉ", "प्रमोद", "सावंत", "गोंयांत"],
                     ["O", "B-PER", "I-PER", "B-LOC"])
        task = to_labelstudio([s], True, "test")[0]
        result = task["predictions"][0]["result"]
        self.assertEqual(result[0]["value"]["text"], "प्रमोद सावंत")
        self.assertEqual(result_to_tags(s.tokens, result), s.tags)
        task["annotations"] = [{"completed_by": 7, "result": result, "updated_at": "2026-12-01"}]
        per, latest = convert([task])
        self.assertEqual(latest[0].tags, s.tags)
        self.assertEqual(list(per), ["7"])

    def test_partial_word_span_covers_token(self):
        res = [{"type": "labels", "value": {"start": 1, "end": 3, "labels": ["LOC"]}}]
        self.assertEqual(result_to_tags(["गोंयांत", "आसा"], res), ["B-LOC", "O"])


class SamplingHelpersTest(unittest.TestCase):
    def test_equal_allocation(self):
        self.assertEqual(equal_allocation({"a": 100, "b": 100, "c": 2}, 30), {"a": 14, "b": 14, "c": 2})
        self.assertEqual(sum(equal_allocation({"a": 5, "b": 50}, 20).values()), 20)

    def test_merge_does_not_overwrite(self):
        self.assertEqual(merge(["B-PER", "O", "O"], ["B-LOC", "I-LOC", "B-ORG"]), ["B-PER", "O", "B-ORG"])

    def test_test_export_has_no_preannotations(self):
        train = Sentence({"sent_id": "train1"}, ["डॉ", "प्रमोद"], ["O", "B-PER"])
        dev = Sentence({"sent_id": "dev1"}, ["गोंयांत"], ["B-LOC"])
        test = Sentence({"sent_id": "test1"}, ["भारत"], ["B-LOC"])
        sets = output_sets({"train": [train], "dev": [dev], "test": [test]}, [train])
        test_sents, with_preds = sets["gold_test_unannotated"]
        self.assertFalse(with_preds)
        self.assertEqual(test_sents[0].tags, ["O"])
        self.assertEqual(test_sents[0].meta["preannotation"], "none")
        self.assertTrue("predictions" not in to_labelstudio(test_sents, with_preds, "test")[0])
        train_sents, train_with_preds = sets["gold_train_preann"]
        self.assertTrue(train_with_preds)
        self.assertIn("predictions", to_labelstudio(train_sents, train_with_preds, "train")[0])

    def test_pack_blocks(self):
        blocks = pack_blocks([[5, 6, 7], [8, 9]], 5, [1], [2])
        self.assertTrue(all(len(b) == 5 and b[0] == 1 and b[-1] == 2 for b in blocks))
        self.assertEqual(blocks[0], [1, 5, 6, 7, 2])


if __name__ == "__main__":
    unittest.main()
