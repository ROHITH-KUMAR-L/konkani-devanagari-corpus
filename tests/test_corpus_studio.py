import sys
import unittest
import os
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "corpus_studio"))

from server import MAX_PAGE_PIXELS, analyze_paragraphs, extract_image, extract_pdf, origin_allowed, prepare_text  # noqa: E402


class CorpusStudioTests(unittest.TestCase):
    def test_project_tokenizers_file_does_not_hide_hugging_face_package(self):
        # scripts/phase2/tokenizers.py must not replace the real package that translation needs.
        loaded = sys.modules.get("tokenizers")
        if loaded is None:
            self.skipTest("Hugging Face tokenizers is not installed")
        self.assertTrue(hasattr(loaded, "Tokenizer"), getattr(loaded, "__file__", ""))

    def test_prepare_marks_uncertain_without_auto_including(self):
        result = prepare_text("हांव आयज घरा आसां आनी म्हाका बरें दिसता.\n\nमी आज घरी आहे आणि मला बरे वाटते.")
        self.assertEqual(len(result["paragraphs"]), 2)
        self.assertIn("मी आज घरी आहे", result["original_text"])
        self.assertTrue(result["paragraphs"][0]["include"])
        self.assertEqual(result["paragraphs"][1]["label"], "Likely Marathi")
        self.assertFalse(result["paragraphs"][1]["include"])

    def test_uncertain_paragraph_is_not_auto_included(self):
        result = prepare_text("धातु अव्यय विशेषण भाववाचक कृदन्त")
        self.assertEqual(result["paragraphs"][0]["label"], "Uncertain")
        self.assertFalse(result["paragraphs"][0]["include"])

    def test_analyze_splits_and_counts_text(self):
        result = analyze_paragraphs(["हांव घरा वता. तो परत येता!"])
        self.assertEqual(result["sentence_count"], 2)
        self.assertGreater(result["token_count"], 0)
        self.assertEqual([s["sent_id"] for s in result["sentences"]], [1, 2])

    def test_rejects_bad_pdf_signature(self):
        with self.assertRaisesRegex(ValueError, "valid PDF"):
            extract_pdf(b"not a pdf")

    def test_rejects_invalid_image_payload(self):
        with self.assertRaisesRegex(ValueError, "read this image"):
            extract_image(b"not an image")

    def test_rejects_pdf_with_too_many_pages_before_ocr(self):
        import pymupdf

        document = pymupdf.open()
        for _ in range(13):
            document.new_page()
        raw = document.tobytes()
        document.close()
        with self.assertRaisesRegex(ValueError, "between 1 and 12 pages"):
            extract_pdf(raw)

    def test_cors_is_exact_and_disallowed_origins_are_rejected(self):
        with patch.dict(os.environ, {"CORPUS_STUDIO_ALLOWED_ORIGINS": "https://studio.example,https://studio.example/"}):
            self.assertTrue(origin_allowed("https://studio.example"))
            self.assertFalse(origin_allowed("https://attacker.example"))
        self.assertTrue(origin_allowed(None))

    def test_same_origin_is_allowed_on_arbitrary_local_port(self):
        self.assertTrue(origin_allowed("http://127.0.0.1:8062", host="127.0.0.1:8062"))
        self.assertFalse(origin_allowed("http://127.0.0.1:8061", host="127.0.0.1:8062"))

    def test_cross_origin_access_requires_exact_allowlist_entry(self):
        with patch.dict("os.environ", {"CORPUS_STUDIO_ALLOWED_ORIGINS": "https://studio.example,https://other.example"}):
            self.assertTrue(origin_allowed("https://studio.example"))
            self.assertTrue(origin_allowed("https://studio.example/"))
            self.assertFalse(origin_allowed("https://unlisted.example"))
        self.assertTrue(origin_allowed(None))

    def test_large_page_dimensions_adapt_to_pixel_ceiling(self):
        import pymupdf

        page = pymupdf.Rect(0, 0, 1500, 2364)
        scale = min(250 / 72, (MAX_PAGE_PIXELS * 0.95 / (page.width * page.height)) ** 0.5)
        self.assertLessEqual(page.width * scale * page.height * scale, MAX_PAGE_PIXELS)
        self.assertGreaterEqual(scale * 72, 100)

    def test_rejects_oversized_text(self):
        with self.assertRaisesRegex(ValueError, "character limit"):
            prepare_text("x" * 300_001)

    def test_rejects_multiword_lookup(self):
        from server import lookup_word
        with self.assertRaisesRegex(ValueError, "one word"):
            lookup_word("आनी घर")

    def test_complete_text_returns_suggestions_and_prefix(self):
        from server import complete_text
        res = complete_text("हांव आ")
        self.assertEqual(res["prefix"], "आ")
        self.assertIsInstance(res["suggestions"], list)
        self.assertTrue(all(s["word"].startswith("आ") for s in res["suggestions"]))

    def test_proofread_flags_dropped_anusvara_and_invalid_orthography(self):
        import nlp_features as nf
        res = nf.proofread_paragraphs(["ताचें शाराचे घर ािचें आसा."])
        issues = {i["word"]: i for i in res["paragraphs"][0]["issues"]}
        self.assertIn("ािचें", issues)
        self.assertEqual(issues["ािचें"]["kind"], "orthography")

    def test_ner_rules_and_bilstm_return_bio_spans(self):
        import nlp_features as nf
        res_rules = nf.tag_ner_sentences(["डॉ प्रमोद सावंत मडगांवांत उलयले"], method="rules")
        self.assertTrue(any(sp["type"] == "LOC" for sp in res_rules["sentences"][0]["spans"]))
        if (nf.MODELS / "phase3_ner_bilstm_crf.pt").is_file():
            res_bilstm = nf.tag_ner_sentences(["गोंय सरकारान पणजेंत बसका घेतली"], method="bilstm_crf")
            self.assertEqual(len(res_bilstm["sentences"]), 1)

    def test_compare_tokenizers_and_analogy_and_generation(self):
        import nlp_features as nf
        toks = nf.compare_tokenizers("हांव आयज घरा वता")
        self.assertEqual(toks["word_count"], 4)
        self.assertGreaterEqual(len(toks["rows"]), 2)
        if (nf.MODELS / "ft25.kv").is_file():
            ana = nf.solve_analogy("भाव", "भयण", "पूत", model_name="ft25")
            self.assertGreater(len(ana["results"]), 0)
            lk = nf.lookup_word_full("आनी", model_name="ft25")
            self.assertGreater(len(lk["map_points"]), 2)
        if (nf.MODELS / "extended/phase3_transformer.pt").is_file():
            gen = nf.generate_continuations("पणजी: गोंय सरकारान", model_kind="transformer", n=1, max_units=8)
            self.assertEqual(len(gen["continuations"]), 1)

    def test_decompression_bomb_returns_value_error(self):
        from PIL import Image
        with patch.object(Image, "open", side_effect=Image.DecompressionBombError("too large")):
            with self.assertRaisesRegex(ValueError, "safe OCR limit"):
                extract_image(b"fake-image-bytes")

    def test_zero_area_pdf_page_returns_value_error(self):
        import pymupdf
        fake_page = unittest.mock.Mock()
        fake_page.get_text.return_value = ""
        fake_page.rect = pymupdf.Rect(0, 0, 0, 0)
        fake_doc = unittest.mock.MagicMock()
        fake_doc.__enter__.return_value = fake_doc
        fake_doc.__exit__.return_value = False
        fake_doc.needs_pass = False
        fake_doc.page_count = 1
        fake_doc.__iter__.return_value = iter([fake_page])
        with patch("pymupdf.open", return_value=fake_doc):
            with self.assertRaisesRegex(ValueError, "invalid dimensions"):
                extract_pdf(b"%PDF-1.4\n")

    def test_http_head_and_same_origin_cors_headers(self):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer
        from server import Handler

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("HEAD", "/healthz")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)

            origin = f"http://127.0.0.1:{port}"
            conn.request("OPTIONS", "/api/prepare", headers={"Origin": origin, "Host": f"127.0.0.1:{port}"})
            opt = conn.getresponse()
            opt.read()
            self.assertEqual(opt.status, 204)
            self.assertEqual(opt.getheader("Access-Control-Allow-Origin"), origin)

            conn.request("GET", "/api/status", headers={"Origin": origin, "Host": f"127.0.0.1:{port}"})
            st = conn.getresponse()
            st.read()
            self.assertEqual(st.status, 200)
            self.assertEqual(st.getheader("Access-Control-Allow-Origin"), origin)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()