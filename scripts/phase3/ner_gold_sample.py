"""Sample sentences for gold NER annotation, split-aware and domain-balanced.

Each gold split is drawn only from the matching corpus split (gold train from
data/splits/train.txt, gold dev from dev.txt, gold test from test.txt), so no
gold dev/test sentence comes from a training document. Categories come from
split_manifest.csv: make_splits.py writes documents in manifest order, so line
ranges map to documents. Every category gets an equal share (capped by what it
has; the shortfall goes to the others). Sentences in the silver test half are
excluded. Pre-annotation: silver tags where a sentence is already in the silver
set, else the gazetteer + rule tagger of ner_baselines.py, optionally with CRF
spans (--crf) filling untagged tokens.

Outputs in --out (default data/eval/ner/gold/):
    gold_{train,dev}_preann.conll       pre-annotated, to correct
    gold_test_unannotated.conll         O placeholders; test export has no predictions
  shared_preann.conll / shared_noprean.conll   100 agreement sentences (taken
      from gold train) with and without pre-annotation
    labelstudio_{train,dev,test,shared_preann,shared_noprean}.json   import files;
            labelstudio_test.json is blind (no pre-annotation)

Usage:
    python scripts/phase3/ner_gold_sample.py --n 800 --out data/eval/ner/gold
    python scripts/phase3/ner_gold_sample.py --n 20 --shared 5 --out /tmp/x   # dry run
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from corpus_utils import devanagari_ratio  # noqa: E402
from ner_common import Sentence, load_gazetteer, read_conll, spans, write_conll  # noqa: E402
from sample_ner_sentences import ner_tokens  # noqa: E402

SEED = 2026
SPLIT_SHARE = {"train": 0.75, "dev": 0.125, "test": 0.125}


def line_categories(manifest, split):
    """Category of each line of data/splits/<split>.txt, in file order."""
    cats = []
    with open(manifest, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                cats += [row["category"]] * int(row["sentences"])
    return cats


def candidates(path, cats, exclude, min_tok, max_tok, min_deva):
    """Sentences passing length/script filters, grouped by category."""
    by_cat = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            sent = line.rstrip("\n")
            if sent in exclude:
                continue
            toks = ner_tokens(sent)
            if min_tok <= len(toks) <= max_tok and devanagari_ratio(sent)[0] >= min_deva:
                by_cat[cats[i] if i < len(cats) else "unknown"].append((i, sent, toks))
    if len(cats) and i + 1 != len(cats):
        print(f"warning: {path} has {i + 1} lines but manifest says {len(cats)}", file=sys.stderr)
    return by_cat


def equal_allocation(sizes, n):
    """Equal share per category; leftover from small categories goes to larger ones."""
    alloc, left, open_cats = {c: 0 for c in sizes}, n, sorted(sizes)
    while left > 0 and open_cats:
        share = max(1, left // len(open_cats))
        for c in list(open_cats):
            take = min(share, sizes[c] - alloc[c], left)
            alloc[c] += take
            left -= take
            if alloc[c] >= sizes[c]:
                open_cats.remove(c)
            if left == 0:
                break
    return alloc


def stratified_sample(by_cat, n, rng):
    """Sample n sentences, interleaved so any prefix keeps the category mix."""
    alloc = equal_allocation({c: len(v) for c, v in by_cat.items()}, n)
    ranked = []
    for c in sorted(by_cat):
        for i, item in enumerate(rng.sample(by_cat[c], alloc[c])):
            ranked.append(((i + rng.random()) / max(alloc[c], 1), c, item))
    ranked.sort(key=lambda r: r[0])
    return [(c, item) for _, c, item in ranked], alloc


def crf_tagger(ner_dir):
    """Train the baseline CRF on silver dev and return a tagging function."""
    from ner_baselines import predict, train_crf
    seed_gaz = load_gazetteer(ner_dir / "gazetteer_seed.tsv")
    crf = train_crf(read_conll(ner_dir / "silver_dev.conll"), seed_gaz, 0.1, 0.05)
    return lambda toks: predict(crf, [Sentence({}, toks, ["O"] * len(toks))], seed_gaz)[0]


def merge(base, extra):
    """Add spans from extra that do not overlap any span in base."""
    tags = list(base)
    for typ, a, b in spans(extra):
        if all(t == "O" for t in tags[a:b]):
            tags[a] = "B-" + typ
            tags[a + 1:b] = ["I-" + typ] * (b - a - 1)
    return tags


def to_labelstudio(sents, with_preds, model_version):
    """Label Studio tasks: text = tokens joined by spaces; spans as char offsets."""
    tasks = []
    for s in sents:
        text = " ".join(s.tokens)
        task = {"data": {"text": text, "tokens": s.tokens, **{k: v for k, v in s.meta.items() if k != "text"}}}
        if with_preds:
            starts, pos = [], 0
            for t in s.tokens:
                starts.append(pos)
                pos += len(t) + 1
            result = []
            for k, (typ, a, b) in enumerate(spans(s.tags)):
                st, en = starts[a], starts[b - 1] + len(s.tokens[b - 1])
                result.append({"id": f"{s.meta['sent_id']}_{k}", "from_name": "label", "to_name": "text",
                               "type": "labels", "value": {"start": st, "end": en, "text": text[st:en],
                                                           "labels": [typ]}})
            task["predictions"] = [{"model_version": model_version, "result": result}]
        tasks.append(task)
    return tasks


def output_sets(gold, shared):
    """Output pre-annotated train/dev, blind test, and shared agreement variants."""
    blind_test = [Sentence(dict(s.meta, preannotation="none"), s.tokens, ["O"] * len(s.tokens))
                  for s in gold["test"]]
    blank_shared = [Sentence(dict(s.meta, preannotation="none"), s.tokens, ["O"] * len(s.tokens))
                    for s in shared]
    return {
        "gold_train_preann": (gold["train"], True),
        "gold_dev_preann": (gold["dev"], True),
        "gold_test_unannotated": (blind_test, False),
        "shared_preann": (shared, True),
        "shared_noprean": (blank_shared, False),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--ner-dir", default="data/eval/ner")
    ap.add_argument("--out", default="data/eval/ner/gold")
    ap.add_argument("--n", type=int, default=800, help="total sentences, split 75/12.5/12.5")
    ap.add_argument("--shared", type=int, default=100, help="agreement sentences taken from gold train")
    ap.add_argument("--crf", action="store_true", help="also fill gaps with CRF spans (slower)")
    ap.add_argument("--min-tokens", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--min-deva", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    splits, ner_dir, out = Path(a.splits), Path(a.ner_dir), Path(a.out)
    rng = random.Random(a.seed)
    from ner_baselines import rule_tag
    gaz = load_gazetteer(ner_dir / "gazetteer_seed.tsv")
    crf = crf_tagger(ner_dir) if a.crf else None
    silver = {s.meta.get("text"): s for s in read_conll(ner_dir / "silver_all.conll")}
    silver_test = {s.meta.get("text") for s in read_conll(ner_dir / "silver_test.conll")}

    sizes = {"train": round(a.n * SPLIT_SHARE["train"]), "dev": round(a.n * SPLIT_SHARE["dev"])}
    sizes["test"] = a.n - sizes["train"] - sizes["dev"]
    k = 0
    gold = {}
    for split in ("test", "dev", "train"):       # test first: it is frozen first
        cats = line_categories(splits / "split_manifest.csv", split)
        by_cat = candidates(splits / f"{split}.txt", cats, silver_test, a.min_tokens, a.max_tokens, a.min_deva)
        picked, alloc = stratified_sample(by_cat, sizes[split], rng)
        sents = []
        for cat, (line_no, text, toks) in picked:
            k += 1
            s_sil = silver.get(text)
            if s_sil is not None and s_sil.tokens == toks:
                tags, src = list(s_sil.tags), "silver"
            else:
                tags, src = rule_tag(toks, gaz), "gazetteer+rules"
                if crf:
                    tags, src = merge(tags, crf(toks)), "gazetteer+rules+crf"
            meta = {"sent_id": f"gold{k:05d}", "source": f"{split}.txt:{line_no + 1}", "category": cat,
                    "split": split, "text": text, "preannotation": src}
            sents.append(Sentence(meta, toks, tags))
        gold[split] = sents
        print(f"{split}: {len(sents)} sentences; per category " + ", ".join(f"{c}={n}" for c, n in alloc.items()))

    header = ["GOLD NER SAMPLE: tags are PRE-ANNOTATION, not gold. Correct every sentence.",
              "Guidelines: docs/ner_guidelines.md. Tags: BIO over PER LOC ORG MISC DATE."]
    shared = gold["train"][: a.shared]
    files = output_sets(gold, shared)
    for name, (sents, with_preds) in files.items():
        file_header = header
        if name == "gold_test_unannotated":
            file_header = header + ["TEST SET: O tags are placeholders; no model predictions are included."]
        write_conll(out / f"{name}.conll", sents, file_header)
        if name == "gold_test_unannotated":
            ls_name = "test"
        else:
            ls_name = name.replace("gold_", "").replace("_preann", "") if name.startswith("gold_") else name
        tasks = to_labelstudio(sents, with_preds, "gazetteer+rules")
        (out / f"labelstudio_{ls_name}.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n",
                                                          encoding="utf-8")
    print(f"wrote {sum(len(v) for v in gold.values())} sentences (+{len(shared)} shared) to {out}")


if __name__ == "__main__":
    main()
