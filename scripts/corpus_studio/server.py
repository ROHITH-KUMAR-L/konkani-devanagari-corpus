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
for folder in ("scripts", "scripts/phase2", "scripts/phase3"):
    sys.path.insert(0, str(ROOT / folder))

from corpus_utils import NUM, aksharas, devanagari_ratio, tokenize  # noqa: E402
from clean_text import clean_doc, normalise  # noqa: E402
from segment_sentences import split_sentences  # noqa: E402
from validate_konkani import judge  # noqa: E402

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


def ocr_image(image, description):
    import pytesseract

    if not shutil.which(os.environ.get("TESSERACT_CMD", "tesseract")):
        raise RuntimeError("Tesseract is unavailable; install Tesseract with Marathi and Hindi data")
    languages = set(pytesseract.get_languages(config=""))
    if not {"mar", "hin"}.issubset(languages):
        raise RuntimeError("Tesseract needs both Marathi (mar) and Hindi (hin) language data")
    try:
        return pytesseract.image_to_string(image, lang="mar+hin", config="--psm 3", timeout=40)
    except RuntimeError as error:
        raise RuntimeError(f"OCR timed out while processing {description}") from error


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
            if ratio >= 0.5 and deva_count >= 200:
                text, method = layer, "PDF text layer"
            else:
                from PIL import Image

                scale = min(MAX_OCR_DPI / 72,
                            (MAX_PAGE_PIXELS * 0.95 / (page.rect.width * page.rect.height)) ** 0.5)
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
    return {"sentences": sentences, "sentence_count": len(sentences),
            "token_count": sum(sentence["tokens"] for sentence in sentences)}


@lru_cache(maxsize=1)
def frequency_index():
    if not FREQUENCIES.exists():
        return {}
    with FREQUENCIES.open(encoding="utf-8", newline="") as handle:
        return {row["type"]: {"rank": int(row["rank"]), "count": int(row["freq"])}
                for row in csv.DictReader(handle)}


@lru_cache(maxsize=4)
def sentencepiece_model(name):
    import sentencepiece

    allowed = {"spm_bpe_32000", "spm_unigram_16000"}
    if name not in allowed:
        raise ValueError("unsupported tokenizer")
    path = MODELS / f"{name}.model"
    if not path.is_file():
        return None
    return sentencepiece.SentencePieceProcessor(model_file=str(path))


@lru_cache(maxsize=1)
def fasttext_model():
    from gensim.models import KeyedVectors

    path = MODELS / ("ft25.kv" if (MODELS / "ft25.kv").is_file() else "ft.kv")
    return KeyedVectors.load(str(path)) if path.is_file() else None


def lookup_word(word):
    if not isinstance(word, str) or not word.strip() or len(word) > 80 or "\n" in word:
        raise ValueError("enter one word (up to 80 characters)")
    word = word.strip()
    result = {"word": word, "frequency": frequency_index().get(word)}
    pieces = {}
    for name in ("spm_bpe_32000", "spm_unigram_16000"):
        model = sentencepiece_model(name)
        if model:
            pieces[name] = model.encode(word, out_type=str)
    result["pieces"] = pieces
    vectors = fasttext_model()
    if vectors:
        try:
            result["neighbours"] = [{"word": w, "similarity": round(float(score), 3)}
                                     for w, score in vectors.most_similar(word, topn=6)]
        except KeyError:
            result["neighbours"] = []
    else:
        result["neighbours"] = []
    return result


def status():
    return {
        "ocr": shutil.which(os.environ.get("TESSERACT_CMD", "tesseract")) is not None,
        "corpus_statistics": FREQUENCIES.is_file(),
        "fasttext": (MODELS / "ft25.kv").is_file() or (MODELS / "ft.kv").is_file(),
        "tokenizers": (MODELS / "spm_bpe_32000.model").is_file() and
                      (MODELS / "spm_unigram_16000.model").is_file(),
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


def send_json(handler, code, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    origin = handler.headers.get("Origin")
    if origin and origin_allowed(origin):
        handler.send_header("Access-Control-Allow-Origin", origin)
        handler.send_header("Vary", "Origin")
    handler.end_headers()
    handler.wfile.write(body)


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
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache" if path.name == "index.html" else "public, max-age=31536000, immutable")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self._origin_allowed():
            return send_json(self, 403, {"error": "origin is not allowed"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return send_json(self, 400, {"error": "invalid Content-Length"})
        if length < 0 or length > MAX_BODY:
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
            elif route == "/api/lookup":
                result = lookup_word(payload.get("word"))
            else:
                return send_json(self, 404, {"error": "unknown endpoint"})
            return send_json(self, 200, result)
        except ValueError as error:
            return send_json(self, 400, {"error": str(error)})
        except (ImportError, FileNotFoundError, RuntimeError) as error:
            return send_json(self, 503, {"error": str(error)})
        except Exception:
            log.exception("Corpus Studio request failed")
            return send_json(self, 500, {"error": "processing failed; see server log"})

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _origin_allowed(self):
        forwarded_proto = self.headers.get("X-Forwarded-Proto", "http").split(",", 1)[0].strip()
        return origin_allowed(self.headers.get("Origin"), host=self.headers.get("Host"), scheme=forwarded_proto)

    def do_OPTIONS(self):
        if not self._origin_allowed():
            return send_json(self, 403, {"error": "origin is not allowed"})
        self.send_response(204)
        origin = self.headers.get("Origin")
        if origin and origin_allowed(origin):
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