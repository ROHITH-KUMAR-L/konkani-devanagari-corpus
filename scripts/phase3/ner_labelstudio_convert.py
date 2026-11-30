"""Convert a Label Studio JSON export (NER tasks) to token<TAB>tag CoNLL.

Tasks must come from ner_gold_sample.py: data.text is the tokens joined by
single spaces (data.tokens holds them). A labelled character span tags every
token it overlaps. By default the latest non-cancelled annotation per task is
used; --per-annotator writes one file per annotator instead
(<out stem>.<annotator>.conll), for ner_agreement.py.

Usage:
    python scripts/phase3/ner_labelstudio_convert.py export.json --out data/eval/ner/gold/gold_train.conll
    python scripts/phase3/ner_labelstudio_convert.py export.json --out shared.conll --per-annotator
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ner_common import LABELS, Sentence, write_conll  # noqa: E402

META_KEYS = ("sent_id", "source", "category", "split", "text")


def token_offsets(tokens):
    """(start, end) character offsets of tokens joined by single spaces."""
    out, pos = [], 0
    for t in tokens:
        out.append((pos, pos + len(t)))
        pos += len(t) + 1
    return out


def result_to_tags(tokens, result):
    """Label Studio span results -> BIO tags (overlap with a span marks a token)."""
    tags = ["O"] * len(tokens)
    offs = token_offsets(tokens)
    items = [r for r in result if r.get("type") == "labels" and r.get("value", {}).get("labels")]
    for r in sorted(items, key=lambda r: r["value"]["start"]):
        typ = r["value"]["labels"][0]
        if typ not in LABELS:
            raise ValueError(f"unknown label {typ!r}")
        hit = [i for i, (s, e) in enumerate(offs) if s < r["value"]["end"] and e > r["value"]["start"]]
        if not hit:
            continue
        if any(tags[i] != "O" for i in hit):
            print(f"warning: overlapping span {r['value'].get('text')!r} skipped", file=sys.stderr)
            continue
        tags[hit[0]] = "B-" + typ
        for i in hit[1:]:
            tags[i] = "I-" + typ
    return tags


def annotator_name(ann):
    """Readable annotator id: email if Label Studio exported it, else the user id."""
    who = ann.get("completed_by")
    if isinstance(who, dict):
        who = who.get("email") or who.get("id")
    return re.sub(r"[^\w.@-]", "_", str(who))


def convert(tasks):
    """Return {annotator: [Sentence]} and the latest-annotation list."""
    per, latest = defaultdict(list), []
    for task in tasks:
        d = task["data"]
        tokens = d.get("tokens") or d["text"].split(" ")
        meta = {k: str(d[k]) for k in META_KEYS if k in d}
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        for a in anns:
            per[annotator_name(a)].append(Sentence(meta, tokens, result_to_tags(tokens, a["result"])))
        if anns:
            last = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
            latest.append(Sentence(meta, tokens, result_to_tags(tokens, last["result"])))
    return per, latest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="Label Studio JSON export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-annotator", action="store_true")
    a = ap.parse_args()
    tasks = json.loads(Path(a.export).read_text(encoding="utf-8"))
    per, latest = convert(tasks)
    out = Path(a.out)
    if a.per_annotator:
        for who, sents in sorted(per.items()):
            path = out.with_name(f"{out.stem}.{who}.conll")
            write_conll(path, sents)
            print(f"{who}: {len(sents)} sentences -> {path}")
    else:
        write_conll(out, latest)
        print(f"{len(latest)} of {len(tasks)} tasks annotated -> {out}")


if __name__ == "__main__":
    main()
