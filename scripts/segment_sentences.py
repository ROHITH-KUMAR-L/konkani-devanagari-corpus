"""Sentence segmentation and assembly of the final processed corpus.

Reads data/interim/iter3 (one paragraph per line) and writes
data/processed/by_category/<cat>/{corpus_clean.txt, sentences.tsv} and
data/processed/combined/ (konkani_devanagari_clean.txt, sentences.txt,
sentences.tsv with doc_id/sent_id/n_tokens/sentence, documents.jsonl).

Rules (PRD FR-S1..S4):
  - Boundaries after । ॥ ? ! and '.', plus any closing quotes/brackets; a verse
    number "॥ १ ॥" is one boundary.
  - A newspaper dateline ("पणजी:") or a list number ("... ना 13. समासांत") starts a new sentence.
  - '.' is NOT a boundary in decimals (3.5), ellipses (...), known abbreviations
    (डॉ. श्री. क्र. किमी.) and initials: a one-akshara word before '.' (के.के.,
    पी. नायक), unless it is a short word that often ends a sentence (ना, हो, जा, ...).

Usage:
    python scripts/segment_sentences.py --in data/interim/iter3 --out data/processed
    python scripts/segment_sentences.py --eval data/eval/segmentation_gold.txt
"""
import argparse
import json
import re
from pathlib import Path

from corpus_utils import CATEGORIES, aksharas, iter_docs, read_doc, tokenize, write_doc

# Abbreviations written with a full stop, e.g. doctor, Mr/Shri, number, kilometre, date
ABBREVIATIONS = set("""डॉ डा श्री श्रीम सौ कुं कु प्रा प्रो क्र किमी कि मी सेंमी सेमी मिमी चौ इ स ता नं रु
वि अॅड ॲड ज मा सं पृ पा आ ले उ दि जि ऑ स्व कै मिं""".split()) | set(
    # English letter names used as initials (के.आर., जी.एन., पी.ओ.)
    """ए बी सी डी ई इ एफ जी एच आय जे के एल एम एन ओ पी क्यू आर एस टी यू व्ही डब्ल्यू एक्स वाय झेड""".split())
# one-akshara words that often end a sentence, so a '.' after them is a real boundary
FINAL_MONO = set("ना हो जा घे दी ये यो खा वा गे गो रे तो ती ते तें ही हे को".split())
# a verse number ॥ १ ॥, a run of dandas/?/!, an ellipsis, or a single full stop
TERMINATOR = re.compile(r"॥\s*[०-९0-9]+\s*॥|[।॥?!]+|\.{2,}|\.")
# closing quotes and brackets that stay with the sentence they close
CLOSERS = re.compile(r"[”’\"')\]]+")


# helpers for is_boundary(): digit before / after a '.', list number at sentence start,
# last word before a position (no spaces, dots, brackets or quotes), '.' not followed by a digit
DIGIT_END = re.compile(r"[0-9०-९]$")
DIGIT = re.compile(r"[0-9०-९]")
LIST_START = re.compile(r"\s*[(\[]?[0-9०-९]{1,3}")
WORD_END = re.compile(r"([^\s.()\"“”'‘’]+)$")
NEXT_NOT_DIGIT = re.compile(r"\s*[^\s0-9०-९]")
WINDOW = 64                                  # characters scanned back for the word before a '.'


def _word_before(text, end):
    """Same as re.search(WORD_END, text[:end]), but scans only the last WINDOW characters.

    Scanning the whole prefix every time would make long paragraphs quadratic."""
    pos = max(0, end - WINDOW)
    w = WORD_END.search(text, pos, end)
    if w and w.start() == pos and pos > 0:          # the word may start before the window
        w = WORD_END.search(text, 0, end)
    return w


def is_boundary(text, m, start=0):
    """Is this terminator match a sentence end? Only a single '.' needs the extra checks."""
    tok = m.group()
    if tok != ".":
        return not tok.startswith("..")             # ellipsis is not a boundary
    s, e = m.start(), m.end()
    if DIGIT_END.search(text, max(0, s - 2), s) and DIGIT.match(text, e):
        return False                                 # decimal
    if LIST_START.fullmatch(text, start, s):
        return False                                 # list number "12." at sentence start
    w = _word_before(text, s)
    if not w:
        return True
    word = w.group(1)
    if word in ABBREVIATIONS:
        return False
    if len(aksharas(word)) == 1 and word not in FINAL_MONO and not re.fullmatch(r"[0-9०-९]+", word):
        return False                                 # initial
    return True


DATELINE_PLACES = """पणजी मडगांव म्हापशें म्हापसा पेडणें फोंडें दिल्ली सत्तरी दिवचल डिचोली माशेल सांखळी वाळपय बाळपय
मुरगांव वास्को मुंबय केरी-सत्तरी सांगें दिवची काणकोण केपें कुडचडें पर्वरी हणजूण कळंगुट शिवोली बेळगांव कारवार
बार्देस तिसवाडी साश्टी कुंकळ्ळी नावेली मंड्या बंगळूर""".split()
# a newspaper dateline ("'पणजी: ...") starts a new sentence even when the headline before it has no full stop
DATELINE = re.compile(r"(?<!\S)['‘’]?(?:" + "|".join(map(re.escape, DATELINE_PLACES)) + r")\s?[:ः]\s")
# "... केलें ना 13. समासांत ..." : a list number that starts the next item
LIST_NUMBER = re.compile(r"(?<=\s)[(\[]?[0-9०-९]{1,3}$")


def split_sentences(para):
    """Split one paragraph into a list of sentences."""
    cuts, start = set(), 0
    for m in TERMINATOR.finditer(para):
        if m.start() < start:
            continue
        if m.group() == "." and NEXT_NOT_DIGIT.match(para, m.end()):
            n = LIST_NUMBER.search(para, start, m.start())
            if n and tokenize(para[start:n.start()]):
                cuts.add(n.start())                  # boundary before the number, not after it
                start = n.start()
                continue
        if not is_boundary(para, m, start):
            continue
        end = m.end()
        c = CLOSERS.match(para, end)
        if c:
            end = c.end()
        cuts.add(end)
        start = end
    for d in DATELINE.finditer(para):
        if tokenize(para[:d.start()]):
            cuts.add(d.start())
    out, prev = [], 0
    for c in sorted(cuts) + [len(para)]:
        piece = para[prev:c].strip()
        if piece:
            out.append(piece)
        prev = c
    merged = []
    for s in out:                                    # punctuation-only pieces join the previous sentence
        if not tokenize(s):
            if merged:
                merged[-1] += " " + s
        else:
            merged.append(s)
    return merged


def build(inp, out):
    """Write the data/processed files from the final cleaned document tree."""
    out = Path(out)
    comb = out / "combined"
    header = "doc_id\tsent_id\tn_tokens\tsentence\n"
    files = {}                       # per-category files, opened only for categories that have text
    for c in CATEGORIES:             # clear old outputs so empty categories leave no empty files behind
        d = out / "by_category" / c
        for name in ("corpus_clean.txt", "sentences.tsv"):
            (d / name).unlink(missing_ok=True)
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    def cat_files(c):
        if c not in files:
            d = out / "by_category" / c
            d.mkdir(parents=True, exist_ok=True)
            files[c] = (open(d / "corpus_clean.txt", "w", encoding="utf-8", newline="\n"),
                        open(d / "sentences.tsv", "w", encoding="utf-8", newline="\n"))
            files[c][1].write(header)
        return files[c]

    comb.mkdir(parents=True, exist_ok=True)
    f_clean = open(comb / "konkani_devanagari_clean.txt", "w", encoding="utf-8", newline="\n")
    f_sent = open(comb / "sentences.txt", "w", encoding="utf-8", newline="\n")
    f_tsv = open(comb / "sentences.tsv", "w", encoding="utf-8", newline="\n")
    f_docs = open(comb / "documents.jsonl", "w", encoding="utf-8", newline="\n")
    f_tsv.write(header)
    n_sent = 0
    for cat, doc_id, path in iter_docs(inp):
        text = read_doc(path).strip()
        if not text:
            continue
        f_docs.write(json.dumps({"doc_id": doc_id, "category": cat, "text": text}, ensure_ascii=False) + "\n")
        clean, tsv = cat_files(cat)
        clean.write(text + "\n")
        f_clean.write(text + "\n")
        sid = 0
        for para in text.split("\n"):
            for s in split_sentences(para):
                sid += 1
                row = f"{doc_id}\t{sid}\t{len(tokenize(s))}\t{s}\n"
                tsv.write(row)
                f_tsv.write(row)
                f_sent.write(s + "\n")
        n_sent += sid
    for fh in [f_clean, f_sent, f_tsv, f_docs] + [h for pair in files.values() for h in pair]:
        fh.close()
    print(f"{n_sent:,} sentences -> {comb}")


def evaluate(gold_path):
    """Precision/recall/F1 of sentence boundaries against a gold file.

    Gold file: one paragraph per line, sentence boundaries marked with ' || '.
    Returns (scores, system output for paragraphs with errors)."""
    tp = fp = fn = 0
    errors = []
    for line in Path(gold_path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        gold_sents = [s.strip() for s in line.split("||")]
        para = " ".join(gold_sents)

        def offsets(sents):
            # boundary = number of word tokens before the cut, so the side a
            # quote mark or bracket lands on does not count as an error
            pos, cuts = 0, set()
            for s in sents[:-1]:
                pos += len(tokenize(s))
                cuts.add(pos)
            return cuts
        g, p = offsets(gold_sents), offsets(split_sentences(para))
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
        if g != p:
            errors.append(" || ".join(split_sentences(para)))
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"boundaries_gold": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1}, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/interim/iter3")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--eval", help="gold file to evaluate against instead of building the corpus")
    ap.add_argument("--eval-out", default="results/segmentation_eval.txt")
    args = ap.parse_args()
    if args.eval:
        res, errors = evaluate(args.eval)
        lines = [f"Sentence segmentation evaluation on {args.eval}",
                 f"gold boundaries {res['boundaries_gold']}, TP {res['tp']}, FP {res['fp']}, FN {res['fn']}",
                 f"precision {res['precision']:.4f}  recall {res['recall']:.4f}  F1 {res['f1']:.4f}",
                 "", f"paragraphs with errors ({len(errors)}), system output:"] + errors
        Path(args.eval_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines[:3]))
    else:
        build(args.inp, args.out)


if __name__ == "__main__":
    main()
