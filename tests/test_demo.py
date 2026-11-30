import re
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts" / "demo"))

import app  # noqa: E402


class DemoInputTests(unittest.TestCase):
    def test_language_check_and_segmentation_return_structured_results(self):
        language = app.api_langid("आनी आसा")
        self.assertEqual(len(language["paragraphs"]), 1)
        self.assertIn("label", language["paragraphs"][0])

        segmented = app.api_segment("पयलें वाक्य. दुसरें वाक्य!")
        self.assertEqual(len(segmented["sentences"]), 2)

    def test_language_check_strips_latin_and_rejects_mostly_latin_lines(self):
        mixed = app.api_langid("एक दीस म्हाका भोव रंजक माहिती दिली.hbh h bbbb")["paragraphs"][0]
        self.assertEqual(mixed["removed"], ["hbh", "h", "bbbb"])
        self.assertNotIn("hbh", mixed["text"])
        latin = app.api_langid("hello this is English आनी")["paragraphs"][0]
        self.assertFalse(latin["kept"])

    def test_language_check_leaves_no_punctuation_from_removed_english(self):
        p = app.api_langid("एक दीस नवी दिल्लींत म्हाका एका पायलट इश्टान भोव रंजक माहिती दिली. "
                           "he's coming tomorrow.")["paragraphs"][0]
        self.assertTrue(p["kept"])
        self.assertEqual(p["text"], "एक दीस नवी दिल्लींत म्हाका एका पायलट इश्टान भोव रंजक माहिती दिली.")
        self.assertEqual(p["removed"], ["he's", "coming", "tomorrow"])
        from clean_text import fix_line
        self.assertEqual(fix_line('तो म्हणालो "hello world" आनी गेलो.'), "तो म्हणालो आनी गेलो.")
        self.assertEqual(fix_line("“अ” “ब” आनी गेलो."), "“अ” “ब” आनी गेलो.")   # Devanagari quotes untouched

    def test_blank_similarity_and_search_inputs_are_rejected_without_loading_models(self):
        with self.assertRaisesRegex(ValueError, "all three analogy terms"):
            app.api_similar(" ")
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            app.api_search(" ")
        with self.assertRaisesRegex(ValueError, "must be a string"):
            app.api_langid(None)

    def test_ner_preprocessing_keeps_date_digits_and_drops_punctuation(self):
        self.assertEqual(app.ner_tokens("गोंयांत 15 ऑगस्ट."), ["गोंयांत", "15", "ऑगस्ट"])

    def test_generator_reports_missing_checkpoint_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app, "MODELS", Path(tmp)):
                with self.assertRaisesRegex(FileNotFoundError, "no LSTM checkpoint found"):
                    app.Generator()

    def test_corpus_search_reports_a_missing_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app, "ROOT", Path(tmp)), patch.dict(app._cache, {}, clear=True), \
                    patch.dict(app._failed, {}, clear=True):
                with self.assertRaises(FileNotFoundError):
                    app.api_search("गोंय")


def tiny_corpus(sentences):
    starts, pos = [], 0
    for s in sentences:
        starts.append(pos)
        pos += len(s) + 1
    return SimpleNamespace(freq={}, docs=[f"d{i}" for i in range(len(sentences))],
                           blob="\n".join(sentences), starts=starts)


class DemoSearchTests(unittest.TestCase):
    SENTS = ["गोंय आनी", "गोंयांत पावस", "x गोंय, y", "आआआ", "ागोंय गोंय", "", "गोंय"]

    def reference(self, word, limit):
        pat = re.compile(r"(?<![ऀ-ॿ\u200c\u200d])" + re.escape(word) + r"(?![ऀ-ॿ\u200c\u200d])")
        idx = [i for i, s in enumerate(self.SENTS) if pat.search(s)]
        return len(idx), idx[:limit]

    def test_blob_scan_matches_the_per_sentence_regex(self):
        corpus = tiny_corpus(self.SENTS)
        for word in ["गोंय", "आनी", "आआ", "आ", "ा", "x", "y", ",", "गोंय आनी", "पावस", "नाही"]:
            for limit in (1, 2, 25):
                self.assertEqual(app.find_sentences(corpus, word, limit), self.reference(word, limit), word)

    def test_word_with_a_newline_never_spans_two_sentences(self):
        self.assertEqual(app.find_sentences(tiny_corpus(["क ख", "ग घ"]), "ख\nग", 5), (0, []))

    def test_api_search_returns_sentence_text_and_caps_the_limit(self):
        corpus = tiny_corpus(self.SENTS)
        with patch.dict(app._cache, {"corpus": corpus}), patch.object(app, "_search_cache", app.LRU(4)):
            res = app.api_search("गोंय", limit=10_000)
        self.assertEqual(res["sentences_total"], 4)
        self.assertEqual([h["text"] for h in res["hits"]], ["गोंय आनी", "x गोंय, y", "ागोंय गोंय", "गोंय"])
        self.assertEqual(res["hits"][-1]["doc"], "d6")
        self.assertEqual(res["corpus_sentences"], len(self.SENTS))


class DemoCacheTests(unittest.TestCase):
    def test_concurrent_first_requests_build_a_resource_once(self):
        calls = []

        def build():
            calls.append(1)
            time.sleep(0.2)
            return "model"

        with patch.dict(app._cache, {}, clear=True):
            threads = [threading.Thread(target=app.cached, args=("slow", build)) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(app._cache["slow"], "model")
        self.assertEqual(len(calls), 1)

    def test_a_slow_build_does_not_block_other_resources(self):
        started = threading.Event()

        def slow():
            started.set()
            time.sleep(0.5)
            return 1

        with patch.dict(app._cache, {}, clear=True):
            t = threading.Thread(target=app.cached, args=("slow2", slow))
            t.start()
            started.wait()
            t0 = time.time()
            self.assertEqual(app.cached("fast", lambda: 2), 2)
            self.assertLess(time.time() - t0, 0.3)
            t.join()

    def test_a_missing_model_is_not_reloaded_on_every_request(self):
        calls = []

        def build():
            calls.append(1)
            raise FileNotFoundError("no model")

        with patch.dict(app._cache, {}, clear=True), patch.dict(app._failed, {}, clear=True):
            for _ in range(3):
                with self.assertRaisesRegex(FileNotFoundError, "no model"):
                    app.cached("missing", build)
        self.assertEqual(len(calls), 1)


class DemoTranslateAndGenerateTests(unittest.TestCase):
    def test_translations_keep_the_position_of_blank_sentences(self):
        fake = SimpleNamespace(translate=lambda sents: [s.upper() for s in sents])
        with patch.dict(app._cache, {"translator": fake}), patch.object(app, "_translation_cache", app.LRU(4)):
            res = app.api_translate(["ab", " ", "cd"])
        self.assertEqual(res["translations"], ["AB", "", "CD"])

    def test_temperature_must_be_a_number(self):
        with self.assertRaisesRegex(ValueError, "temperature must be a number"):
            app.api_generate("गोंय", temperature=[1])

    @unittest.skipUnless((app.MODELS / "phase3_lstm.pt").exists() or (app.MODELS / "extended/phase3_lstm.pt").exists(),
                         "no LSTM checkpoint")
    def test_incremental_lstm_steps_match_a_full_forward_pass(self):
        g = app.Generator()
        torch, nl = g.torch, g.nl
        seq = [nl.BOS] + g.sp.encode("गोंय सरकारान नवो कायदो", out_type=int)
        with torch.no_grad():
            full = g.model.out.full_logprob(nl.forward(g.model, torch.tensor([seq]))[0, -1:])
            h, state = g.step(torch.tensor([seq[:3]]), None)
            for unit in seq[3:]:
                h, state = g.step(torch.tensor([[unit]]), state)
            step = g.model.out.full_logprob(h)
        self.assertTrue(torch.allclose(full, step, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
