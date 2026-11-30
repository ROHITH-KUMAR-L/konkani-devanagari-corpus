"""Shared helpers for the Phase 1 pipeline: document trees, tokenisation, aksharas.

Every pipeline stage reads and writes a *document tree*:

    <root>/<category>/<doc_id>.txt     one paragraph per line, UTF-8, LF

so each stage is `--in <tree> --out <tree>` and the analysis script can run on
any iteration (iter0 = raw, iter1 = cleaned, ...).

Usage: imported by the other scripts, e.g. `from corpus_utils import tokenize`.
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

CATEGORIES = [
    "01_literature", "02_news_media", "03_education_science", "04_culture_history",
    "05_public_information", "06_web_articles", "07_oral_transcripts",
]

# --------------------------------------------------------------- characters

# Devanagari block U+0900-0963 and U+0971-097F: letters, vowel signs (matras),
# nukta (dot below a letter) and virama (removes the inherent "a").
DEVA_LETTER = r"ऀ-ॣॱ-ॿ"           # no danda (। ॥, the full stops), no digits
DEVA_DIGITS = "०१२३४५६७८९"
ZW = "‌‍"                                     # ZWNJ, ZWJ: invisible joiners that change how a conjunct is drawn

# A token is one of: a number (digits, with . , : / inside, e.g. 3.5 or 12/08),
# a Devanagari word, a Latin word, or a word in any other script.
# Punctuation matches none of these, so it is skipped.
TOKEN_RE = re.compile(
    rf"(?P<num>[0-9{DEVA_DIGITS}]+(?:[.,:/][0-9{DEVA_DIGITS}]+)*)"
    rf"|(?P<deva>[{DEVA_LETTER}][{DEVA_LETTER}{ZW}]*)"
    rf"|(?P<latin>[A-Za-z]+)"
    rf"|(?P<other>[^\W\d_]+)"
)
NUM = "<NUM>"


def tokenize(text, keep_kind=False):
    """Word tokens with punctuation removed and every number mapped to <NUM>.

    Tokens of other scripts (Latin, Tamil, ...) are kept so the raw analysis
    shows the noise; cleaning removes them later.
    """
    if keep_kind:
        return [(NUM if m.lastgroup == "num" else m.group(), m.lastgroup) for m in TOKEN_RE.finditer(text)]
    return [NUM if m.lastgroup == "num" else m.group() for m in TOKEN_RE.finditer(text)]


def is_deva_letter(ch):
    """True for a Devanagari letter or combining mark (matra, virama, nukta, ...)."""
    o = ord(ch)
    return (0x0900 <= o <= 0x0963 or 0x0971 <= o <= 0x097F) and unicodedata.category(ch)[0] in "LM"


_CHAR_CLASS = {}          # char -> (is letter or mark, is Devanagari letter or mark); filled lazily


def _char_class(ch):
    cls = _CHAR_CLASS.get(ch)
    if cls is None:
        cls = _CHAR_CLASS[ch] = (unicodedata.category(ch)[0] in "LM", is_deva_letter(ch))
    return cls


def devanagari_ratio(text):
    """Share of alphabetic characters (letters + combining marks) that are Devanagari.

    Returns (ratio, number of Devanagari characters)."""
    letters = deva = 0
    for ch, n in Counter(text).items():          # count each distinct character once (C speed)
        is_letter, is_deva = _char_class(ch)
        if is_letter:
            letters += n
            deva += n * is_deva
    if not letters:
        return 0.0, 0
    return deva / letters, deva


# --------------------------------------------------------------- aksharas

_C = "क-हक़-य़ॸ-ॿ"          # consonants
_V = "ऄ-औॠॡॲ-ॷ"          # independent vowels
_MATRA = "ऺऻा-ौॎॏॕ-ॗॢॣ"                  # dependent vowel signs (matras)
_MOD = "ऀ-ः"                                  # candrabindu, anusvara (nasal dot), visarga
_NUKTA, _VIRAMA = "़", "्"
# One akshara is: (consonant + virama)* + consonant, then a virama or matras, then
# nasal/visarga signs (e.g. क्षे = क ् ष े); or an independent vowel with its signs;
# or any other single character.
AKSHARA_RE = re.compile(
    rf"(?:[{_C}]{_NUKTA}?{_VIRAMA}[{ZW}]?)*[{_C}]{_NUKTA}?(?:{_VIRAMA}[{ZW}]?|[{_MATRA}]*)[{_MOD}]*"
    rf"|[{_V}][{_MATRA}]*[{_MOD}]*"
    rf"|."
)


def aksharas(word):
    """Split a Devanagari word into aksharas (orthographic syllables), e.g. क्षेत्र -> क्षे|त्र."""
    return AKSHARA_RE.findall(word)


# --------------------------------------------------------------- document trees

def iter_docs(root):
    """Yield (category, doc_id, path) for every document in a tree, sorted."""
    root = Path(root)
    for cat in CATEGORIES:
        d = root / cat
        if d.is_dir():
            for p in sorted(d.glob("*.txt")):
                yield cat, p.stem, p


def read_doc(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_doc(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def paragraphs(text):
    """Non-empty lines of a document."""
    return [p for p in text.split("\n") if p.strip()]
