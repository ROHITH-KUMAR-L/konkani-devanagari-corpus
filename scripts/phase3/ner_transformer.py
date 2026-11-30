"""Fine-tune a pretrained transformer for Konkani NER (token classification).

Input: train/dev/test CoNLL (token<TAB>BIO tag). Each word is tokenised on its
own; its first subword carries the word's label and the other subwords get
-100 (ignored by the loss). Words cut off by --max-len are predicted "O" so
the test score stays honest. The epoch with the best dev micro F1 is kept and
scored on test with seqeval (micro + per-entity F1). One row is appended to
--results. Runs on CPU or GPU (mixed precision on CUDA).

Usage:
    python scripts/phase3/ner_transformer.py --train data/eval/ner/gold/gold_train.conll \
        --dev data/eval/ner/gold/gold_dev.conll --test data/eval/ner/gold/gold_test.conll \
        --model ai4bharat/IndicBERTv2-MLM-only --epochs 15 --lr 5e-5 --seed 1 --out runs/ner_ibv2_s1
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ner_common import LABELS, read_conll  # noqa: E402

TAGS = ["O"] + [f"{p}-{t}" for t in LABELS for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(TAGS)}


def align_labels(word_pieces, tags, cls_ids, sep_ids, max_len):
    """Build input ids and labels: first subword of a word gets its tag id, the rest -100.

    word_pieces: list of subword-id lists, one per word (empty lists count as one unk piece
    supplied by the caller). Returns (input_ids, labels, n_words_kept).
    """
    ids, labels = list(cls_ids), [-100] * len(cls_ids)
    budget = max_len - len(cls_ids) - len(sep_ids)
    kept = 0
    for pieces, tag in zip(word_pieces, tags):
        if len(ids) - len(cls_ids) + len(pieces) > budget:
            break
        ids += pieces
        labels += [TAG2ID[tag]] + [-100] * (len(pieces) - 1)
        kept += 1
    return ids + list(sep_ids), labels + [-100] * len(sep_ids), kept


def special_ids(tok):
    """Ids the tokenizer adds before and after a single sequence (e.g. [CLS] ... [SEP])."""
    probe = tok.build_inputs_with_special_tokens([-1])
    k = probe.index(-1)
    return probe[:k], probe[k + 1:]


def encode(sents, tok, max_len):
    """Turn sentences into feature dicts (ids, labels, number of words kept)."""
    cls_ids, sep_ids = special_ids(tok)
    feats = []
    for s in sents:
        pieces = [tok(w, add_special_tokens=False)["input_ids"] or [tok.unk_token_id] for w in s.tokens]
        ids, labels, kept = align_labels(pieces, s.tags, cls_ids, sep_ids, max_len)
        feats.append({"input_ids": ids, "labels": labels, "kept": kept})
    return feats


def batches(feats, size, pad_id, shuffle, rng):
    """Yield padded (input_ids, attention_mask, labels, indices) tensors."""
    order = list(range(len(feats)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        n = max(len(feats[j]["input_ids"]) for j in idx)
        ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), n), dtype=torch.long)
        lab = torch.full((len(idx), n), -100, dtype=torch.long)
        for r, j in enumerate(idx):
            m = len(feats[j]["input_ids"])
            ids[r, :m] = torch.tensor(feats[j]["input_ids"])
            mask[r, :m] = 1
            lab[r, :m] = torch.tensor(feats[j]["labels"])
        yield ids, mask, lab, idx


def repair_bio(tags):
    """Turn an I-X that does not continue X into B-X (model output may be invalid BIO)."""
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and prev[2:] != t[2:]:
            t = "B-" + t[2:]
        out.append(t)
        prev = t
    return out


@torch.no_grad()
def predict(model, feats, sents, pad_id, device, bs=32):
    """Word-level BIO predictions (words beyond max-len get "O")."""
    model.eval()
    preds = [None] * len(feats)
    for ids, mask, lab, idx in batches(feats, bs, pad_id, False, None):
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu()
        for r, j in enumerate(idx):
            word_tags = [TAGS[p] for p, l in zip(logits[r].tolist(), lab[r].tolist()) if l != -100]
            preds[j] = repair_bio(word_tags + ["O"] * (len(sents[j].tokens) - len(word_tags)))
    return preds


def scores(gold, pred):
    """Micro P/R/F1 and per-entity F1 (seqeval, default non-strict mode)."""
    rep = classification_report(gold, pred, output_dict=True, zero_division=0)
    out = {"p": precision_score(gold, pred, zero_division=0), "r": recall_score(gold, pred, zero_division=0),
           "f1": f1_score(gold, pred, zero_division=0)}
    out.update({f"f1_{t}": rep.get(t, {}).get("f1-score", 0.0) for t in LABELS})
    return out


def set_seed(seed):
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only", help="HF name or local checkpoint dir")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.1, help="warmup share of total steps")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True, help="output dir (predictions, metrics, optional model)")
    ap.add_argument("--results", default="results/phase3/ner_transformer_scores.csv")
    ap.add_argument("--tag", default="", help="free-text label for the results row (e.g. dapt)")
    ap.add_argument("--save-model", action="store_true", help="save the best model to --out/model")
    a = ap.parse_args()

    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {k: read_conll(getattr(a, k)) for k in ("train", "dev", "test")}
    tok = AutoTokenizer.from_pretrained(a.model)
    feats = {k: encode(v, tok, a.max_len) for k, v in data.items()}
    for k, f in feats.items():
        cut = sum(x["kept"] < len(s.tokens) for x, s in zip(f, data[k]))
        print(f"{k}: {len(f)} sentences, {cut} truncated at {a.max_len} subwords")
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id=TAG2ID).to(device)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": a.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr)
    steps = a.epochs * math.ceil(len(feats["train"]) / a.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    rng = random.Random(a.seed)
    gold_dev = [s.tags for s in data["dev"]]

    best, best_state, best_epoch, log = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for ids, mask, lab, _ in batches(feats["train"], a.batch_size, pad_id, True, rng):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device)).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            nb += 1
        dev = scores(gold_dev, predict(model, feats["dev"], data["dev"], pad_id, device))
        log.append({"epoch": ep, "train_loss": total / max(nb, 1), "dev_f1": dev["f1"]})
        print(f"epoch {ep}: loss {total / max(nb, 1):.4f} dev F1 {dev['f1']:.4f} ({time.time() - t0:.0f}s)")
        if dev["f1"] > best:
            best, best_epoch = dev["f1"], ep
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    train_s = time.time() - t0

    model.load_state_dict(best_state)
    pred = predict(model, feats["test"], data["test"], pad_id, device)
    test = scores([s.tags for s in data["test"]], pred)
    with open(out / "test_predictions.conll", "w", encoding="utf-8") as f:
        for s, p in zip(data["test"], pred):
            f.write(f"# sent_id = {s.meta.get('sent_id', '')}\n")
            f.writelines(f"{t}\t{g}\t{q}\n" for t, g, q in zip(s.tokens, s.tags, p))
            f.write("\n")
    metrics = {"args": vars(a), "device": str(device), "best_epoch": best_epoch, "dev_f1": best,
               "test": test, "train_seconds": round(train_s, 1), "log": log}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    if a.save_model:
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")

    row = {"model": a.model, "tag": a.tag, "seed": a.seed, "epochs": a.epochs, "best_epoch": best_epoch,
           "lr": a.lr, "batch_size": a.batch_size, "train": a.train, "n_train": len(data["train"]),
           "n_test": len(data["test"]), "dev_f1": round(best, 4), "test_p": round(test["p"], 4),
           "test_r": round(test["r"], 4), "test_f1": round(test["f1"], 4),
           **{f"f1_{t}": round(test[f"f1_{t}"], 4) for t in LABELS},
           "device": device.type, "train_seconds": round(train_s, 1)}
    res = Path(a.results)
    res.parent.mkdir(parents=True, exist_ok=True)
    new = not res.exists()
    with open(res, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"best epoch {best_epoch}: dev F1 {best:.4f}; test P {test['p']:.4f} R {test['r']:.4f} "
          f"F1 {test['f1']:.4f}; trained {train_s:.0f}s on {device.type}; row -> {res}")


if __name__ == "__main__":
    main()
