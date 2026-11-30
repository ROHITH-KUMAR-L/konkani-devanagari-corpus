"""Inter-annotator agreement for NER: token-level Cohen's kappa and exact-span F1.

Give two or more CoNLL files with the same sentences (matched by sent_id, else
by order; tokens must agree). For every annotator pair it reports Cohen's kappa
over BIO tags of all tokens, kappa over entity type only (B/I ignored), and
exact-span F1 (same type and boundaries; symmetric, so the pair order does not
matter). A final "mean" row averages the pairs.

Usage:
    python scripts/phase3/ner_agreement.py shared.ann1.conll shared.ann2.conll shared.ann3.conll \
        --out results/phase3/ner_kappa.csv
"""
import argparse
import csv
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ner_common import read_conll, spans  # noqa: E402


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists (1.0 if both are constant and equal)."""
    if len(a) != len(b) or not a:
        raise ValueError("label lists must be non-empty and the same length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def span_f1(tags_a, tags_b):
    """Exact-span P/R/F1 of b against a over lists of tag sequences (F1 is symmetric)."""
    sa = {(i, *s) for i, t in enumerate(tags_a) for s in spans(t)}
    sb = {(i, *s) for i, t in enumerate(tags_b) for s in spans(t)}
    tp = len(sa & sb)
    p = tp / len(sb) if sb else 1.0 if not sa else 0.0
    r = tp / len(sa) if sa else 1.0 if not sb else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, len(sa), len(sb)


def align(files):
    """Read files and return {name: [tag lists]} over sentences common to all."""
    stems = [Path(f).stem for f in files]
    keys = stems if len(set(stems)) == len(stems) else [str(f) for f in files]
    data = {k: read_conll(f) for k, f in zip(keys, files)}
    names = list(data)
    keyed = all(all("sent_id" in s.meta for s in v) for v in data.values())
    if keyed:
        maps = {n: {s.meta["sent_id"]: s for s in v} for n, v in data.items()}
        ids = [i for i in maps[names[0]] if all(i in maps[n] for n in names)]
        dropped = max(len(m) for m in maps.values()) - len(ids)
        if dropped:
            print(f"warning: {dropped} sentences not in every file, skipped", file=sys.stderr)
        rows = {n: [maps[n][i] for i in ids] for n in names}
    else:
        if len({len(v) for v in data.values()}) != 1:
            raise ValueError("files without sent_id must have the same number of sentences")
        rows = data
    for n in names[1:]:
        for s0, s1 in zip(rows[names[0]], rows[n]):
            if s0.tokens != s1.tokens:
                raise ValueError(f"token mismatch in {s0.meta.get('sent_id')} between {names[0]} and {n}")
    return {n: [s.tags for s in v] for n, v in rows.items()}


def agreement_rows(tagsets):
    """One dict per annotator pair plus a mean row."""
    rows = []
    for x, y in combinations(tagsets, 2):
        a, b = tagsets[x], tagsets[y]
        flat_a = [t for s in a for t in s]
        flat_b = [t for s in b for t in s]
        p, r, f, na, nb = span_f1(a, b)
        rows.append({"annotator_a": x, "annotator_b": y, "sentences": len(a), "tokens": len(flat_a),
                     "kappa_bio": round(cohen_kappa(flat_a, flat_b), 4),
                     "kappa_type": round(cohen_kappa([t[2:] or "O" for t in flat_a],
                                                     [t[2:] or "O" for t in flat_b]), 4),
                     "span_f1": round(f, 4), "spans_a": na, "spans_b": nb})
    if len(rows) > 1:
        mean = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("kappa_bio", "kappa_type", "span_f1")}
        rows.append({"annotator_a": "mean", "annotator_b": f"{len(rows)} pairs", "sentences": rows[0]["sentences"],
                     "tokens": rows[0]["tokens"], **mean, "spans_a": "", "spans_b": ""})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results/phase3/ner_kappa.csv")
    a = ap.parse_args()
    if len(a.files) < 2:
        ap.error("need at least two annotators' files")
    rows = agreement_rows(align(a.files))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['annotator_a']:>20s} vs {r['annotator_b']:<20s} kappa={r['kappa_bio']:.3f} "
              f"type-kappa={r['kappa_type']:.3f} span-F1={r['span_f1']:.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
