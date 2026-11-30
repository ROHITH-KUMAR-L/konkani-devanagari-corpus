"""Document-level train/dev/test split of the processed corpus (PRD FR-H2).

Reads data/processed/by_category/*/sentences.tsv -> writes data/splits/{train,dev,test}.txt
(one sentence per line), data/splits/balanced/, split_manifest.csv and results/split_summary.json.
Whole documents go to one split, so no book, newspaper issue or Wikipedia shard
is in both train and test. Per category, documents are shuffled with a fixed seed;
dev and test each get 10% (at least 1 if the category has >= 3 documents).
Then every dev/test sentence of >= MIN_DEDUP_WORDS words that also occurs in train
(whitespace-normalised, exact) is dropped from dev/test, never from train.
The balanced copy (PRD FR-C6) caps every category at --max-share (60%) of the tokens
by keeping evenly spaced documents in doc_id order (for news: spread over all dates).

Usage:
    python scripts/make_splits.py --processed data/processed --out data/splits
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from corpus_utils import CATEGORIES

SEED = 2026
MIN_DEDUP_WORDS = 8     # shorter repeats ("होय", headings) are natural and stay


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--dev", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--max-share", type=float, default=0.6)
    ap.add_argument("--summary", default="results/split_summary.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    docs = defaultdict(list)                     # doc_id -> [(sentence, n_tokens)]
    cat_of = {}
    for cat in CATEGORIES:
        tsv = Path(args.processed) / "by_category" / cat / "sentences.tsv"
        if not tsv.exists():
            continue
        with open(tsv, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                docs[row["doc_id"]].append((row["sentence"], int(row["n_tokens"])))
                cat_of[row["doc_id"]] = cat

    split_of = {}
    rng = random.Random(SEED)
    for cat in CATEGORIES:
        ids = sorted(d for d, c in cat_of.items() if c == cat)
        rng.shuffle(ids)
        n = len(ids)
        n_dev = max(1, round(args.dev * n)) if n >= 3 else 0
        n_test = max(1, round(args.test * n)) if n >= 3 else 0
        for i, d in enumerate(ids):
            # first n_test shuffled documents -> test, next n_dev -> dev, the rest -> train
            split_of[d] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"

    docs, dropped = drop_cross_split_duplicates(docs, split_of)
    balanced = select_balanced(docs, cat_of, args.max_share)
    (out / "balanced").mkdir(exist_ok=True)
    handles = {s: open(out / f"{s}.txt", "w", encoding="utf-8", newline="\n") for s in ("train", "dev", "test")}
    bal_handles = {s: open(out / "balanced" / f"{s}.txt", "w", encoding="utf-8", newline="\n")
                   for s in ("train", "dev", "test")}
    totals = defaultdict(lambda: [0, 0, 0])
    with open(out / "split_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["doc_id", "category", "split", "sentences", "tokens", "in_balanced"])
        for d in sorted(docs, key=lambda x: (cat_of[x], x)):
            s = split_of[d]
            ntok = sum(n for _, n in docs[d])
            for sent, _ in docs[d]:
                handles[s].write(sent + "\n")
                if d in balanced:
                    bal_handles[s].write(sent + "\n")
            w.writerow([d, cat_of[d], s, len(docs[d]), ntok, int(d in balanced)])
            t = totals[s]
            t[0] += 1
            t[1] += len(docs[d])
            t[2] += ntok
    for h in list(handles.values()) + list(bal_handles.values()):
        h.close()
    grand = sum(t[2] for t in totals.values())
    for s in ("train", "dev", "test"):
        docs_n, sents, toks = totals[s]
        print(f"{s:5s} {docs_n:4d} docs {sents:>9,d} sentences {toks:>10,d} tokens ({100 * toks / grand:.1f}%)")
    bal_tok = defaultdict(int)
    for d in balanced:
        bal_tok[cat_of[d]] += sum(n for _, n in docs[d])
    bt = sum(bal_tok.values())
    print(f"balanced subset (max share {args.max_share:.0%}): {len(balanced)} docs, {bt:,} tokens; "
          + ", ".join(f"{c} {100 * t / bt:.1f}%" for c, t in sorted(bal_tok.items())))
    for s in ("dev", "test"):
        print(f"cross-split dedup: dropped {dropped[s]['sentences']:,} {s} sentences ({dropped[s]['tokens']:,} tokens)")
    summary = {"seed": SEED, "max_share": args.max_share, "min_dedup_words": MIN_DEDUP_WORDS,
               "cross_split_dropped": dropped,
               "splits": {s: dict(zip(["documents", "sentences", "tokens"], totals[s])) for s in ("train", "dev", "test")},
               "balanced": {"documents": len(balanced), "tokens": bt, "category_tokens": dict(sorted(bal_tok.items()))}}
    Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def norm(sentence):
    return " ".join(sentence.split())


def drop_cross_split_duplicates(docs, split_of, min_words=MIN_DEDUP_WORDS):
    """Remove long dev/test sentences that also occur in train. Returns (docs, dropped counts)."""
    train = {norm(sent) for d, v in docs.items() if split_of[d] == "train" for sent, _ in v}
    dropped = {s: {"sentences": 0, "tokens": 0} for s in ("dev", "test")}
    out = {}
    for d, v in docs.items():
        s = split_of[d]
        if s == "train":
            out[d] = v
            continue
        kept = []
        for sent, n in v:
            if len(sent.split()) >= min_words and norm(sent) in train:
                dropped[s]["sentences"] += 1
                dropped[s]["tokens"] += n
            else:
                kept.append((sent, n))
        out[d] = kept
    return out, dropped


def select_balanced(docs, cat_of, max_share):
    """Doc ids of a subset in which no category exceeds max_share of the tokens."""
    tok = {d: sum(n for _, n in v) for d, v in docs.items()}
    by_cat = defaultdict(list)
    for d in sorted(docs):
        by_cat[cat_of[d]].append(d)
    keep = set(docs)
    changed = True
    while changed:                      # capping one category shrinks the others' base; repeat until stable
        changed = False
        cat_tok = {c: sum(tok[d] for d in ids if d in keep) for c, ids in by_cat.items()}
        for c, ids in by_cat.items():
            others = sum(t for k, t in cat_tok.items() if k != c)
            cap = max_share / (1 - max_share) * others   # c / (c + others) <= max_share, solved for c
            if cat_tok[c] <= cap:
                continue
            # evenly spaced documents: the largest such subset that fits under the cap
            for n in range(len(ids), 0, -1):
                step = len(ids) / n
                chosen = [ids[int(i * step)] for i in range(n)]
                if sum(tok[d] for d in chosen) <= cap:
                    break
            if not (set(ids) - set(chosen)) & keep:
                continue                # already down to one document: nothing more to drop
            keep -= set(ids) - set(chosen)
            changed = True
            break
    return keep


if __name__ == "__main__":
    main()
