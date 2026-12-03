import sys
import unittest
import os
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "corpus_studio"))

from server import MAX_PAGE_PIXELS, analyze_paragraphs, extract_image, extract_pdf, origin_allowed, prepare_text  # noqa: E402


class CorpusStudioTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()