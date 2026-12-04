"""Local-first Konkani Corpus Studio API and static-site server."""
import argparse
import base64
import binascii
import csv
import json
import logging
import mimetypes
import os
import shutil
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
# scripts/phase2/tokenizers.py would hide Hugging Face's `tokenizers` package (used for translation),
# so load the real package before the project folders go on sys.path.
try:
    import tokenizers as _hf_tokenizers  # noqa: F401
except ImportError:
    pass
for folder in ("scripts", "scripts/phase2", "scripts/phase3", "scripts/corpus_studio"):
    p = str(ROOT / folder)
    if p not in sys.path:
        sys.path.insert(0, p)

from corpus_utils import NUM, aksharas, devanagari_ratio, tokenize  # noqa: E402
from clean_text import clean_doc, normalise  # noqa: E402
from segment_sentences import split_sentences  # noqa: E402
from validate_konkani import judge  # noqa: E402
import nlp_features as nf  # noqa: E402

DIST = Path(__file__).with_name("dist")
ASSET_ROOT = Path(os.environ.get("CORPUS_STUDIO_ASSET_ROOT", ROOT)).resolve()
FREQUENCIES = ASSET_ROOT / "results/word_frequencies.csv"
MODELS = ASSET_ROOT / "data/models"
MAX_BODY = 18 * 1024 * 1024
MAX_FILE = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
MAX_TEXT_CHARS = 300_000
MAX_PDF_PAGES = 12
MAX_PAGE_PIXELS = 30_000_000
MAX_OCR_DPI = 250
MIN_OCR_DPI = 100
MAX_PARAGRAPHS = 500
MAX_ANALYZE_CHARS = 300_000
log = logging.getLogger("konkani_corpus_studio")


def prepare_text(text, source="Pasted text"):
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text exceeds the {MAX_TEXT_CHARS:,} character limit")
    if not text.strip():
        raise ValueError("provide non-empty text")

    original_text = normalise(text)
    cleaned, stats = clean_doc(original_text, "studio_upload")
    paragraphs = []
    for index, paragraph in enumerate((p for p in cleaned.splitlines() if p.strip()), 1):
        reason, token_count, invalid, (konkani, marathi, hindi) = judge(paragraph)
        label = {
            "marathi": "Likely Marathi",
            "hindi": "Likely Hindi",
            "orthography": "Text quality issue",
            "numeric": "Number-heavy text",
        }.get(reason, "Likely Konkani" if konkani else "Uncertain")
        paragraphs.append({
            "id": index,
            "text": paragraph,
            "tokens": token_count,
            "label": label,
            "reason": reason,
            "include": reason is None and konkani > 0,
            "uncertain": reason is None and konkani == 0,
            "markers": {"konkani": konkani, "marathi": marathi, "hindi": hindi},
            "invalid_words": invalid,
        })

    return {
        "source": source[:180],
        "original_text": original_text,
        "paragraphs": paragraphs,
        "summary": {
            "input_lines": stats.get("lines_in", 0),
            "junk_lines_removed": stats.get("junk_lines", 0),
            "short_paragraphs_removed": stats.get("short_paragraphs", 0),
            "paragraphs_ready": len(paragraphs),
        },
    }


def _tesseract_executable():
    cmd = os.environ.get("TESSERACT_CMD", "tesseract")
    return shutil.which(cmd) or (cmd if Path(cmd).is_file() else None)


def ocr_image(image, description):
    import pytesseract

    cmd = _tesseract_executable()
    if not cmd:
        raise RuntimeError("Tesseract is unavailable; install Tesseract with Marathi and Hindi data")
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        languages = set(pytesseract.get_languages(config=""))
    except (RuntimeError, pytesseract.TesseractError, OSError) as error:
        raise RuntimeError("Tesseract failed to list installed languages") from error
    if not {"mar", "hin"}.issubset(languages):
        raise RuntimeError("Tesseract needs both Marathi (mar) and Hindi (hin) language data")
    try:
        return pytesseract.image_to_string(image, lang="mar+hin", config="--psm 3", timeout=40)
    except (RuntimeError, pytesseract.TesseractError) as error:
        raise RuntimeError(f"OCR failed while processing {description}") from error


def extract_pdf(raw, source="Uploaded PDF"):
    if not isinstance(raw, bytes) or len(raw) > MAX_FILE:
        raise ValueError(f"PDF must be smaller than {MAX_FILE // (1024 * 1024)} MB")
    if not raw.startswith(b"%PDF-"):
        raise ValueError("the uploaded file is not a valid PDF")

    import pymupdf

    try:
        document = pymupdf.open(stream=raw, filetype="pdf")
    except Exception as error:
        raise ValueError("could not read this PDF") from error
    with document:
        if document.needs_pass:
            raise ValueError("password-protected PDFs are not supported")
        if not 1 <= document.page_count <= MAX_PDF_PAGES:
            raise ValueError(f"PDF must contain between 1 and {MAX_PDF_PAGES} pages")

        page_texts, methods = [], []
        for page_number, page in enumerate(document, 1):
            layer = page.get_text()
            ratio, deva_count = devanagari_ratio(layer)
            if "\ufffd" not in layer and ratio >= 0.5 and deva_count >= 200:
                text, method = layer, "PDF text layer"
            else:
                from PIL import Image

                area = page.rect.width * page.rect.height
                if page.rect.width <= 0 or page.rect.height <= 0 or area <= 0:
                    raise ValueError(f"PDF page {page_number} has invalid dimensions")
                scale = min(MAX_OCR_DPI / 72,
                            (MAX_PAGE_PIXELS * 0.95 / area) ** 0.5)
                if scale * 72 < MIN_OCR_DPI:
                    raise ValueError(f"PDF page {page_number} is too large to OCR safely")
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                         colorspace=pymupdf.csGRAY, alpha=False)
                image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
                text = ocr_image(image, f"PDF page {page_number}")
                method = "Tesseract mar+hin OCR"
            page_texts.append(text.strip())
            methods.append({"page": page_number, "method": method})

    if not any(page_texts):
        raise ValueError("no text could be extracted from this PDF")
    result = prepare_text("\n\n".join(page_texts), source)
    result["pages"] = methods
    return result


def extract_image(raw, source="Uploaded image"):
    if not isinstance(raw, bytes) or len(raw) > MAX_FILE:
        raise ValueError(f"image must be smaller than {MAX_FILE // (1024 * 1024)} MB")

    from io import BytesIO
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        image = Image.open(BytesIO(raw))
    except Image.DecompressionBombError as error:
        raise ValueError("image dimensions exceed the safe OCR limit") from error
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("could not read this image") from error
    with image:
        if image.format not in {"PNG", "JPEG", "TIFF", "WEBP"}:
            raise ValueError("image format must be PNG, JPEG, TIFF, or WEBP")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated or multi-frame images are not supported")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("image dimensions exceed the safe OCR limit")
        gray = ImageOps.exif_transpose(image).convert("L")
        text = ocr_image(gray, "uploaded image")
    if not text.strip():
        raise ValueError("OCR found no readable text in this image")
    result = prepare_text(text, source)
    result["pages"] = [{"page": 1, "method": "Tesseract mar+hin OCR (image)"}]
    return result


def analyze_paragraphs(paragraphs):
    if not isinstance(paragraphs, list) or not paragraphs:
        raise ValueError("select at least one paragraph to split")
    if len(paragraphs) > MAX_PARAGRAPHS or any(not isinstance(p, str) for p in paragraphs):
        raise ValueError(f"provide at most {MAX_PARAGRAPHS} paragraph strings")
    if sum(map(len, paragraphs)) > MAX_ANALYZE_CHARS:
        raise ValueError("selected text is too large to analyze in one request")

    sentences = []
    for paragraph_index, paragraph in enumerate(paragraphs, 1):
        for sentence in split_sentences(paragraph):
            words = [word for word in tokenize(sentence) if word != NUM]
            sentences.append({
                "sent_id": len(sentences) + 1,
                "paragraph_id": paragraph_index,
                "text": sentence,
                "tokens": len(tokenize(sentence)),
                "aksharas": [{"word": word, "parts": aksharas(word)} for word in words[:12]],
            })
    sent_texts = [s["text"] for s in sentences]
    try:
        fluencies = nf.score_sentences_fluency(sent_texts)
    except Exception:
        fluencies = [None] * len(sent_texts)
    try:
        ner_res = nf.tag_ner_sentences(sent_texts, method="rules")
        ner_items = ner_res["sentences"]
    except Exception:
        ner_items = [None] * len(sent_texts)
    for s, fl, ner in zip(sentences, fluencies, ner_items):
        s["fluency"] = fl
        if ner is not None:
            s["ner_tokens"] = ner["tokens"]
            s["ner_spans"] = ner["spans"]
    return {"sentences": sentences, "sentence_count": len(sentences),
            "token_count": sum(sentence["tokens"] for sentence in sentences)}


def frequency_index():
    return nf.frequency_index()


def sentencepiece_model(name):
    return nf.sentencepiece_model(name)


def fasttext_model():
    return nf.fasttext_model()


def trigram_model():
    return nf.trigram_model()


def complete_text(text, k=10):
    return nf.complete_text(text, max_chars=MAX_TEXT_CHARS, k=k)


def lookup_word(word, model="ft25"):
    return nf.lookup_word_full(word, model_name=model)


def _ocr_available():
    cmd = _tesseract_executable()
    if not cmd:
        return False
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = cmd
        return {"mar", "hin"}.issubset(set(pytesseract.get_languages(config="")))
    except Exception:
        return False


def status():
    return {
        "ocr": _ocr_available(),
        "corpus_statistics": FREQUENCIES.is_file(),
        "fasttext": (MODELS / "ft25.kv").is_file() or (MODELS / "ft.kv").is_file(),
        "tokenizers": (MODELS / "spm_bpe_32000.model").is_file() and
                      (MODELS / "spm_unigram_16000.model").is_file(),
        **nf.extended_status(),
    }


def origin_allowed(origin, configured=None, host=None, scheme="http"):
    if not origin:
        return True
    parsed_origin = urlsplit(origin)
    if host and parsed_origin.netloc == host and parsed_origin.scheme == scheme:
        return True
    if configured is None:
        configured = os.environ.get("CORPUS_STUDIO_ALLOWED_ORIGINS")
    entries = configured.split(",") if configured is not None else [
        "http://127.0.0.1:5173", "http://localhost:5173",
        "http://127.0.0.1:8060", "http://localhost:8060",
    ]
    allowed = {item.strip().rstrip("/") for item in entries if item.strip()}
    return origin.rstrip("/") in allowed


def _handler_origin_allowed(handler):
    forwarded_proto = handler.headers.get("X-Forwarded-Proto", "http").split(",", 1)[0].strip()
    return origin_allowed(handler.headers.get("Origin"), host=handler.headers.get("Host"), scheme=forwarded_proto)


def send_json(handler, code, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        origin = handler.headers.get("Origin")
        if origin and _handler_origin_allowed(handler):
            handler.send_header("Access-Control-Allow-Origin", origin)
            handler.send_header("Vary", "Origin")
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = "KonkaniCorpusStudio"
    sys_version = ""

    def do_GET(self):
        route = unquote(urlsplit(self.path).path)
        if route.startswith("/api/") and not self._origin_allowed():
            return send_json(self, 403, {"error": "origin is not allowed"})
        if route == "/healthz":
            return send_json(self, 200, {"ok": True})
        if route == "/api/status":
            return send_json(self, 200, status())
        if route in ("/", "/index.html"):
            path = DIST / "index.html"
        elif route.startswith("/assets/"):
            path = (DIST / route.lstrip("/")).resolve()
            if not path.is_relative_to((DIST / "assets").resolve()):
                return self.send_error(404)
        else:
            return self.send_error(404)
        if not path.is_file():
            return self.send_error(503, "Studio build missing; run npm run build")
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json", "image/svg+xml"):
            content_type += "; charset=utf-8"
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache" if path.name == "index.html" else "public, max-age=31536000, immutable")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_HEAD = do_GET

    def do_POST(self):
        if not self._origin_allowed():
            return send_json(self, 403, {"error": "origin is not allowed"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.close_connection = True
            return send_json(self, 400, {"error": "invalid Content-Length"})
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            return send_json(self, 413, {"error": "request body is too large"})
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return send_json(self, 415, {"error": "send JSON requests"})
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            route = urlsplit(self.path).path
            if route == "/api/prepare":
                if "pdf_base64" in payload:
                    encoded = payload["pdf_base64"]
                    if not isinstance(encoded, str) or len(encoded) > MAX_FILE * 4 // 3 + 8:
                        raise ValueError("PDF upload is too large")
                    try:
                        raw = base64.b64decode(encoded, validate=True)
                    except (binascii.Error, ValueError) as error:
                        raise ValueError("invalid PDF encoding") from error
                    result = extract_pdf(raw, payload.get("filename", "Uploaded PDF"))
                elif "image_base64" in payload:
                    encoded = payload["image_base64"]
                    if not isinstance(encoded, str) or len(encoded) > MAX_FILE * 4 // 3 + 8:
                        raise ValueError("image upload is too large")
                    try:
                        raw = base64.b64decode(encoded, validate=True)
                    except (binascii.Error, ValueError) as error:
                        raise ValueError("invalid image encoding") from error
                    result = extract_image(raw, payload.get("filename", "Uploaded image"))
                else:
                    result = prepare_text(payload.get("text"), payload.get("filename", "Pasted text"))
            elif route == "/api/analyze":
                result = analyze_paragraphs(payload.get("paragraphs"))
            elif route == "/api/proofread":
                result = nf.proofread_paragraphs(payload.get("paragraphs"))
            elif route == "/api/ner":
                result = nf.tag_ner_sentences(payload.get("sentences"), payload.get("method", "rules"))
            elif route == "/api/lookup":
                result = lookup_word(payload.get("word"), payload.get("model", "ft25"))
            elif route == "/api/analogy":
                result = nf.solve_analogy(payload.get("a"), payload.get("b"), payload.get("c"),
                                          payload.get("model", "ft25"))
            elif route == "/api/tokenize_sentence":
                result = nf.compare_tokenizers(payload.get("text"))
            elif route == "/api/complete":
                result = complete_text(payload.get("text"))
            elif route == "/api/generate":
                result = nf.generate_continuations(
                    payload.get("prompt"),
                    model_kind=payload.get("model", "transformer"),
                    temperature=payload.get("temperature", 0.8),
                )
            elif route == "/api/translate":
                result = nf.translate_sentences(payload.get("sentences"))
            else:
                return send_json(self, 404, {"error": "unknown endpoint"})
            return send_json(self, 200, result)
        except ValueError as error:
            return send_json(self, 400, {"error": str(error)})
        except ImportError:
            log.exception("Optional package missing")
            return send_json(self, 503, {"error": "this feature needs a package that is not installed on the server"})
        except (FileNotFoundError, RuntimeError) as error:
            return send_json(self, 503, {"error": str(error)})
        except Exception:
            log.exception("Corpus Studio request failed")
            return send_json(self, 500, {"error": "processing failed; see server log"})

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _origin_allowed(self):
        return _handler_origin_allowed(self)

    def do_OPTIONS(self):
        if not self._origin_allowed():
            return send_json(self, 403, {"error": "origin is not allowed"})
        self.send_response(204)
        origin = self.headers.get("Origin")
        if origin and self._origin_allowed():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8060")))
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("Studio has no login; expose it only behind an authenticated private proxy")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Konkani Corpus Studio on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()