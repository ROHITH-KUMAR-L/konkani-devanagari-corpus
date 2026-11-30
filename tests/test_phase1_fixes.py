"""Regression tests for Phase 1 pipeline fixes (clean_text, deduplicate, segment_sentences, corpus_utils)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from clean_text import clean_doc, normalise  # noqa: E402
from corpus_utils import devanagari_ratio, is_deva_letter  # noqa: E402
from deduplicate import para_key  # noqa: E402
from segment_sentences import is_boundary, split_sentences, TERMINATOR  # noqa: E402


class NormaliseTests(unittest.TestCase):
    def test_double_danda_does_not_eat_blank_lines(self):
        self.assertEqual(normalise("पयली ओळ ।।\n\nदुसरी ओळ").split("\n")[1:], ["", "दुसरी ओळ"])

    def test_ascii_danda_does_not_pull_page_number_into_text(self):
        out = normalise("वाक्य\n\n29\n\n| फुडें")
        self.assertIn("\n29\n", out)
        self.assertIn("।", out)

    def test_inline_ascii_danda(self):
        self.assertEqual(normalise("हांव आसां | तूं"), "हांव आसां । तूं")
        self.assertEqual(normalise("ओवी || दुसरी"), "ओवी ॥ दुसरी")

    def test_control_chars_removed_but_newline_and_tab_kept(self):
        self.assertEqual(normalise("क\x07ख\tग\r\nघ"), "कख\tग\nघ")

    def test_paragraph_does_not_start_with_stray_danda(self):
        text, _ = clean_doc("आमी घरा गेले आनी जेवले\n\n| उपरांत आमी न्हिदले आनी उठले\n", "lit_x")
        self.assertEqual(text.split("\n")[1], "उपरांत आमी न्हिदले आनी उठले")

    def test_verse_marker_kept_at_paragraph_start(self):
        text, _ = clean_doc("॥ १ ॥ देवा तुका नमन करतां सदांच\n", "lit_x")
        self.assertTrue(text.startswith("॥ १"))   # fix_line closes "१ ॥" to "१॥"


class DevanagariRatioTests(unittest.TestCase):
    def test_counts_letters_and_marks(self):
        self.assertEqual(devanagari_ratio("कोंकणी abc"), (6 / 9, 6))
        self.assertEqual(devanagari_ratio("123 ।"), (0.0, 0))

    def test_matches_per_character_definition(self):
        import unicodedata
        s = "गोंयांत Goa ३ தமிழ் ॐ ॥"
        letters = [c for c in s if unicodedata.category(c)[0] in "LM"]
        deva = sum(is_deva_letter(c) for c in letters)
        self.assertEqual(devanagari_ratio(s), (deva / len(letters), deva))


class DedupKeyTests(unittest.TestCase):
    def test_vowel_signs_distinguish_paragraphs(self):
        self.assertNotEqual(para_key("तो घरा गेलो."), para_key("ती घरी गेली."))

    def test_punctuation_digits_spaces_ignored(self):
        self.assertEqual(para_key("तो घरा, गेलो १२."), para_key("तो  घरा गेलो"))
        self.assertIsNone(para_key("१२ ।"))


class SegmentationTests(unittest.TestCase):
    def test_decimal_initials_abbreviation(self):
        self.assertEqual(split_sentences("दर 3.5 टक्के जालो. डॉ. नायक आयलो. के.के. पै गेलो."),
                         ["दर 3.5 टक्के जालो.", "डॉ. नायक आयलो.", "के.के. पै गेलो."])

    def test_ellipsis_not_a_boundary(self):
        self.assertEqual(len(split_sentences("तो गेलो... आनी आयलो.")), 1)

    def test_long_word_before_full_stop(self):
        # word longer than the look-back window must still be found whole
        word = "क" * 100
        para = f"हें {word}. पुढें वाक्य."
        m = [m for m in TERMINATOR.finditer(para)][0]
        self.assertTrue(is_boundary(para, m))
        self.assertEqual(len(split_sentences(para)), 2)


if __name__ == "__main__":
    unittest.main()
