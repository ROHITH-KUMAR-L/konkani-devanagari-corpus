"""Extended NLP features for Konkani Corpus Studio backed by the project's trained models."""
import bisect
import csv
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
# Import Hugging Face `tokenizers` before putting scripts/phase2 on sys.path (avoids shadowing).
try:
    import tokenizers as _hf_tokenizers  # noqa: F401
except ImportError:
    pass
for folder in ("scripts", "scripts/phase2", "scripts/phase3"):
    p = str(ROOT / folder)
    if p not in sys.path:
        sys.path.insert(0, p)

from corpus_utils import NUM, TOKEN_RE, aksharas, tokenize  # noqa: E402
from validate_konkani import invalid_token  # noqa: E402

ASSET_ROOT = Path(os.environ.get("CORPUS_STUDIO_ASSET_ROOT", ROOT)).resolve()
MODELS = ASSET_ROOT / "data/models"
FREQUENCIES = ASSET_ROOT / "results/word_frequencies.csv"
SENTENCES_TSV = ASSET_ROOT / "data/processed/combined/sentences.tsv"
NER_DIR = ASSET_ROOT / "data/eval/ner" if (ASSET_ROOT / "data/eval/ner").is_dir() else ROOT / "data/eval/ner"

EMBEDDING_MODELS = ["ft25", "ft", "sg", "cbow", "glove"]
SPM_MODELS = [
    ("spm_bpe_32000", "BPE 32k"),
    ("spm_bpe_16000", "BPE 16k"),
    ("spm_bpe_8000", "BPE 8k"),
    ("spm_unigram_32000", "Unigram 32k"),
    ("spm_unigram_16000", "Unigram 16k"),
    ("spm_unigram_8000", "Unigram 8k"),
]

_DEVA = "ऀ-ॿ‌‍"
_DEVA_CHAR = re.compile(f"[{_DEVA}]")
_ANUSVARA = "ं"
_VIRAMA = "्"
_MATRAS = set("ािीुूृेैोौॅॉ")
_VOWEL_SWAPS = {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु", "े": "ै", "ै": "े", "ो": "ौ", "ौ": "ो"}
_CONSONANT_CONFUSIONS = {
    "व": "ब", "ब": "व",
    "य": "थ", "थ": "य",
    "म": "भ", "भ": "म",
    "ग": "त", "त": "ग",
    "न": "त", "प": "ष", "ष": "प",
    "च": "ज", "ज": "च",
}

_lock = threading.Lock()
_locks = {}
_cache = {}
_failed = {}


def cached_resource(name, builder):
    """Thread-safe lazy one-time loader; caches missing-resource failures."""
    if name in _cache:
        return _cache[name]
    with _lock:
        lock = _locks.setdefault(name, threading.Lock())
    with lock:
        if name in _cache:
            return _cache[name]
        if name in _failed:
            raise _failed[name]
        try:
            value = builder()
        except (FileNotFoundError, ImportError) as exc:
            _failed[name] = exc
            raise
        _cache[name] = value
        return value


class LRU:
    def __init__(self, size):
        self.size, self.data, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key, build):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        value = build()
        with self.lock:
            self.data[key] = value
            if len(self.data) > self.size:
                self.data.popitem(last=False)
        return value


# ------------------------------------------------------------------ Frequencies & Tokenisers

@lru_cache(maxsize=1)
def frequency_index():
    if not FREQUENCIES.is_file():
        return {}
    with FREQUENCIES.open(encoding="utf-8", newline="") as handle:
        return {
            row["type"]: {"rank": int(row["rank"]), "count": int(row["freq"])}
            for row in csv.DictReader(handle)
        }


@lru_cache(maxsize=8)
def sentencepiece_model(name):
    import sentencepiece

    if name not in {m[0] for m in SPM_MODELS}:
        raise ValueError("unsupported tokenizer")
    path = MODELS / f"{name}.model"
    if not path.is_file():
        return None
    return sentencepiece.SentencePieceProcessor(model_file=str(path))


def compare_tokenizers(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("provide non-empty text to tokenise")
    words = tokenize(text)
    line = " ".join(words)
    rows = [{"id": "word", "name": "Whole words", "pieces": words, "fertility": 1.0, "piece_count": len(words)}]
    for model_id, label in SPM_MODELS:
        sp = sentencepiece_model(model_id)
        if sp is None:
            continue
        pieces = sp.encode(line, out_type=str)
        rows.append({
            "id": model_id,
            "name": label,
            "pieces": pieces,
            "piece_count": len(pieces),
            "fertility": round(len(pieces) / max(1, len(words)), 2),
        })
    return {"word_count": len(words), "rows": rows}


# ------------------------------------------------------------------ Trigram LM & Autocomplete

def _load_trigram():
    path = MODELS / "demo_ngram.npz"
    if not path.is_file():
        return None
    import numpy as np

    z = np.load(path, allow_pickle=False)
    vocab = list(z["vocab"])
    return {
        "vocab": vocab,
        "V": len(vocab),
        "index": {w: i for i, w in enumerate(vocab)},
        "uni": z["uni"],
        "k2": z["k2"],
        "c2": z["c2"],
        "k3": z["k3"],
        "c3": z["c3"],
        "top_uni": np.argsort(-z["uni"])[:2000],
        "total_uni": int(z["uni"].sum()),
    }


def trigram_model():
    return cached_resource("trigram_model", _load_trigram)


def trigram_context_score(prev2, prev1, word):
    """Stupid-backoff pseudo-probability of `word` given (prev2, prev1)."""
    model = trigram_model()
    if model is None:
        return 0.0
    import numpy as np

    w_id = model["index"].get(word, -1)
    if w_id < 0:
        return 0.0
    V = model["V"]
    i1 = model["index"].get(prev1 or "<s>", -1)
    i2 = model["index"].get(prev2 or "<s>", -1)

    def lookup_prob(keys, counts, base, weight):
        lo, hi = np.searchsorted(keys, [base, base + V])
        if lo == hi:
            return 0.0
        sub_k = keys[lo:hi] - base
        pos = int(np.searchsorted(sub_k, w_id))
        if pos < len(sub_k) and sub_k[pos] == w_id:
            return weight * float(counts[lo + pos]) / float(counts[lo:hi].sum())
        return 0.0

    if i2 >= 0 and i1 >= 0:
        p3 = lookup_prob(model["k3"], model["c3"], (i2 * V + i1) * V, 1.0)
        if p3 > 0:
            return p3
    if i1 >= 0:
        p2 = lookup_prob(model["k2"], model["c2"], i1 * V, 0.4)
        if p2 > 0:
            return p2
    return 0.16 * float(model["uni"][w_id]) / max(1, model["total_uni"])


def complete_text(text, max_chars=300_000, k=10):
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > max_chars:
        raise ValueError(f"text exceeds the {max_chars:,} character limit")

    words = tokenize(text)
    prefix = ""
    if text and not text[-1].isspace() and words:
        prefix = words.pop()

    model = trigram_model()
    if model is not None:
        import numpy as np

        V = model["V"]
        vocab = model["vocab"]
        index = model["index"]
        h = [index.get(w, -1) for w in (["<s>", "<s>"] + words)[-2:]]
        scores = {}

        def _range(keys, counts, base):
            lo, hi = np.searchsorted(keys, [base, base + V])
            return keys[lo:hi] - base, counts[lo:hi]

        def add(ids, cnts, weight):
            if len(cnts) == 0:
                return
            total = cnts.sum()
            for i, c in zip(ids.tolist(), cnts.tolist()):
                w = vocab[i]
                if (not prefix or w.startswith(prefix)) and w != "<s>":
                    scores[w] = max(scores.get(w, 0), weight * c / total)

        sources = []
        if h[0] >= 0 and h[1] >= 0:
            add(*_range(model["k3"], model["c3"], (h[0] * V + h[1]) * V), 1.0)
            sources.append("trigram")
        if len(scores) < k and h[1] >= 0:
            add(*_range(model["k2"], model["c2"], h[1] * V), 0.4)
            sources.append("bigram")
        if len(scores) < k:
            add(model["top_uni"], model["uni"][model["top_uni"]], 0.16)
            sources.append("unigram")
        best = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return {
            "suggestions": [{"word": w, "score": round(float(s), 4)} for w, s in best],
            "prefix": prefix,
            "backoff": sources,
        }

    freq = frequency_index()
    if not freq:
        return {"suggestions": [], "prefix": prefix, "backoff": []}
    matches = []
    for w, info in freq.items():
        if w != "<NUM>" and (not prefix or w.startswith(prefix)):
            matches.append({"word": w, "score": info["count"]})
            if len(matches) >= k:
                break
    return {"suggestions": matches, "prefix": prefix, "backoff": ["frequency"]}


# ------------------------------------------------------------------ Embeddings, Analogies, 2D Map

def available_embeddings():
    return [name for name in EMBEDDING_MODELS if (MODELS / f"{name}.kv").is_file()]


def load_embedding(name="ft25"):
    if name not in EMBEDDING_MODELS:
        raise ValueError(f"unknown embedding model: {name}")
    path = MODELS / f"{name}.kv"
    if not path.is_file():
        raise FileNotFoundError(f"embedding model not found: {path.name}")
    from gensim.models import KeyedVectors

    return cached_resource(f"emb:{name}", lambda: KeyedVectors.load(str(path)))


def fasttext_model():
    for name in ("ft25", "ft"):
        if (MODELS / f"{name}.kv").is_file():
            return load_embedding(name)
    return None


def _cosine(kv, a, b):
    import numpy as np

    va, vb = kv[a], kv[b]
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))


def project_2d_neighbours(kv, center_word, neighbour_words):
    """Project `center_word` + `neighbour_words` to 2D via PCA/SVD (normalized to [-1, 1])."""
    import numpy as np

    words = [center_word] + [w for w in neighbour_words if w != center_word]
    vecs = []
    kept = []
    for w in words:
        try:
            v = kv[w]
            vecs.append(v / (np.linalg.norm(v) + 1e-12))
            kept.append(w)
        except KeyError:
            continue
    if len(kept) < 2:
        return []
    X = np.stack(vecs).astype(np.float64)
    X_centered = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
    coords = X_centered @ vt[:2].T
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords = coords / max_abs
    points = []
    for i, w in enumerate(kept):
        sim = 1.0 if i == 0 else _cosine(kv, center_word, w)
        points.append({
            "word": w,
            "x": round(float(coords[i, 0]), 3),
            "y": round(float(coords[i, 1]), 3),
            "similarity": round(sim, 3),
            "is_query": i == 0,
        })
    return points


def solve_analogy(a, b, c, model_name="ft25"):
    for label, val in (("a", a), ("b", b), ("c", c)):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"analogy term '{label}' is required")
    a, b, c = a.strip(), b.strip(), c.strip()
    kv = load_embedding(model_name)
    try:
        res = kv.most_similar(positive=[b, c], negative=[a], topn=6)
    except KeyError as exc:
        raise ValueError(f"word not in {model_name} vocabulary: {exc}") from None
    return {
        "model": model_name,
        "a": a,
        "b": b,
        "c": c,
        "results": [{"word": w, "similarity": round(float(s), 3)} for w, s in res],
    }


# ------------------------------------------------------------------ Corpus Search / Concordance

def _load_corpus_search():
    if not SENTENCES_TSV.is_file():
        return None
    docs, texts, names = [], [], {}
    with SENTENCES_TSV.open(encoding="utf-8") as f:
        next(f)
        for line in f:
            doc, _, _, s = line.rstrip("\n").split("\t", 3)
            docs.append(names.setdefault(doc, doc))
            texts.append(s)
    starts = [0] * len(texts)
    pos = 0
    for i, s in enumerate(texts):
        starts[i] = pos
        pos += len(s) + 1
    return SimpleNamespace(docs=docs, blob="\n".join(texts), starts=starts)


_search_cache = LRU(128)


def search_concordance(word, limit=6):
    corpus = cached_resource("corpus_search", _load_corpus_search)
    if corpus is None or "\n" in word:
        return {"available": False, "sentences_total": 0, "corpus_sentences": 0, "hits": []}

    def scan():
        blob, starts, n = corpus.blob, corpus.starts, len(word)
        find, letter = blob.find, _DEVA_CHAR.match
        total, hits, pos = 0, [], 0
        while True:
            p = find(word, pos)
            if p < 0:
                return total, hits
            if (p and letter(blob, p - 1)) or letter(blob, p + n):
                pos = p + 1
                continue
            i = bisect.bisect_right(starts, p) - 1
            total += 1
            if len(hits) < limit:
                hits.append(i)
            if i + 1 >= len(starts):
                return total, hits
            pos = starts[i + 1]

    total, idx = _search_cache.get((word, limit), scan)
    blob, starts = corpus.blob, corpus.starts
    hits = [
        {"doc": corpus.docs[i], "text": blob[starts[i]:(starts[i + 1] - 1 if i + 1 < len(starts) else None)]}
        for i in idx
    ]
    return {
        "available": True,
        "sentences_total": total,
        "corpus_sentences": len(corpus.starts),
        "hits": hits,
    }


def lookup_word_full(word, model_name="ft25"):
    if not isinstance(word, str) or not word.strip() or len(word) > 80 or any(ch.isspace() for ch in word.strip()):
        raise ValueError("enter one word without spaces (up to 80 characters)")
    word = word.strip()
    freq = frequency_index().get(word)
    pieces = {}
    for spm_id, _ in SPM_MODELS:
        sp = sentencepiece_model(spm_id)
        if sp:
            pieces[spm_id] = sp.encode(word, out_type=str)

    neighbours, map_points, in_vocab = [], [], False
    avail = available_embeddings()
    chosen_model = model_name if model_name in avail else (avail[0] if avail else None)
    if chosen_model:
        kv = load_embedding(chosen_model)
        in_vocab = word in kv.key_to_index
        try:
            neighbours = [
                {"word": w, "similarity": round(float(score), 3)}
                for w, score in kv.most_similar(word, topn=10)
            ]
            map_points = project_2d_neighbours(kv, word, [n["word"] for n in neighbours[:12]])
        except KeyError:
            neighbours, map_points = [], []

    concordance = search_concordance(word, limit=6) if SENTENCES_TSV.is_file() else {
        "available": False, "sentences_total": 0, "corpus_sentences": 0, "hits": []
    }
    return {
        "word": word,
        "model": chosen_model,
        "available_models": avail,
        "in_vocab": in_vocab,
        "frequency": freq,
        "pieces": pieces,
        "neighbours": neighbours,
        "map_points": map_points,
        "concordance": concordance,
    }


# ------------------------------------------------------------------ OCR & Spelling Proofreader

def _ocr_candidates(word):
    """Generate targeted Devanagari OCR-repair candidates (anusvara, virama, matra swaps, confusions)."""
    cands = {}

    def add(cand, reason):
        if cand and cand != word and not invalid_token(cand) and cand not in cands:
            cands[cand] = reason

    # 1. Dropped or extra anusvara
    if _ANUSVARA in word:
        add(word.replace(_ANUSVARA, "", 1), "remove extra anusvara")
    else:
        add(word + _ANUSVARA, "restore final anusvara (ं)")
        for i in range(1, len(word)):
            if word[i] in _MATRAS or (0x0915 <= ord(word[i]) <= 0x0939):
                add(word[:i + 1] + _ANUSVARA + word[i + 1:], "restore internal anusvara (ं)")

    # 2. Short <-> long vowel sign swaps
    for i, ch in enumerate(word):
        if ch in _VOWEL_SWAPS:
            add(word[:i] + _VOWEL_SWAPS[ch] + word[i + 1:], "vowel length correction")

    # 3. Dropped virama / doubled virama / stray leading matra
    if word[0] in _MATRAS or word[0] in (_ANUSVARA, _VIRAMA, "ँ", "ः", "़"):
        add(word[1:], "remove stray leading sign")
    if "््" in word:
        add(word.replace("््", "्"), "fix doubled virama")
    for i in range(len(word) - 1):
        if word[i] in _MATRAS and word[i + 1] in _MATRAS:
            add(word[:i] + word[i + 1:], "remove doubled matra")
            add(word[:i + 1] + word[i + 2:], "remove doubled matra")
    if _VIRAMA in word:
        add(word.replace(_VIRAMA, "", 1), "remove extra virama")
    else:
        for i in range(len(word) - 1):
            if 0x0915 <= ord(word[i]) <= 0x0939 and 0x0915 <= ord(word[i + 1]) <= 0x0939:
                add(word[:i + 1] + _VIRAMA + word[i + 1:], "restore virama (्)")

    # 4. Single-char Devanagari OCR confusions
    for i, ch in enumerate(word):
        if ch in _CONSONANT_CONFUSIONS:
            add(word[:i] + _CONSONANT_CONFUSIONS[ch] + word[i + 1:], f"OCR char {ch}->{_CONSONANT_CONFUSIONS[ch]}")

    # 5. Dropped final aa matra
    if not word.endswith("ा"):
        add(word + "ा", "restore vowel sign ा")

    return cands


def proofread_paragraphs(paragraphs):
    if not isinstance(paragraphs, list) or not paragraphs:
        raise ValueError("provide paragraphs to proofread")
    if len(paragraphs) > 500 or any(not isinstance(p, str) for p in paragraphs):
        raise ValueError("paragraphs must be a list of strings")

    freq = frequency_index()
    kv = fasttext_model()
    results = []
    total_issues = 0

    for idx, para in enumerate(paragraphs, 1):
        toks = tokenize(para)
        issues = []
        seen_in_para = set()
        for pos, w in enumerate(toks):
            if w == NUM or len(w) < 2 or w in seen_in_para:
                continue
            if not any("\u0900" <= ch <= "\u097f" for ch in w):
                continue
            bad = invalid_token(w)
            count = freq.get(w, {}).get("count", 0)
            if not bad and (not freq or count >= 3):
                continue

            raw_cands = _ocr_candidates(w)
            prev1 = toks[pos - 1] if pos >= 1 else "<s>"
            prev2 = toks[pos - 2] if pos >= 2 else "<s>"
            scored = []
            for cand, reason in raw_cands.items():
                c_count = freq.get(cand, {}).get("count", 0)
                if freq and c_count < 5:
                    continue
                sim = 0.0
                if kv is not None:
                    try:
                        sim = _cosine(kv, w, cand)
                    except KeyError:
                        sim = 0.0
                ctx = trigram_context_score(prev2, prev1, cand)
                score = (3.5 * max(sim, 0.0)) + (0.6 * math.log1p(c_count)) + (12.0 * ctx)
                scored.append({
                    "word": cand,
                    "count": c_count,
                    "similarity": round(sim, 3),
                    "reason": reason,
                    "_score": score,
                })
            scored.sort(key=lambda r: -r["_score"])
            top = [{k: v for k, v in item.items() if k != "_score"} for item in scored[:4]]
            if bad or top:
                seen_in_para.add(w)
                issues.append({
                    "word": w,
                    "kind": "orthography" if bad else "rare_oov",
                    "count": count,
                    "suggestions": top,
                })
        total_issues += len(issues)
        results.append({"paragraph_id": idx, "issues": issues})
    return {"paragraphs": results, "total_issues": total_issues}


# ------------------------------------------------------------------ NER Tagging (Rules, CRF, BiLSTM-CRF)

def ner_tokens(line):
    return [m.group() for m in TOKEN_RE.finditer(line)]


def _ner_spans(tokens, tags):
    from ner_common import spans

    return [
        {"type": typ, "start": a, "end": b, "text": " ".join(tokens[a:b])}
        for typ, a, b in spans(tags)
    ]


def _load_rules_ner():
    from ner_baselines import rule_tag
    from ner_common import gazetteer_from_sents, load_gazetteer, read_conll

    gaz_path = NER_DIR / "gazetteer_seed.tsv"
    if not gaz_path.is_file():
        raise FileNotFoundError(f"gazetteer not found: {gaz_path}")
    gaz = load_gazetteer(gaz_path)
    dev_path = NER_DIR / "silver_dev.conll"
    if dev_path.is_file():
        gaz = {**gazetteer_from_sents(read_conll(dev_path)), **gaz}
    return rule_tag, gaz


def _load_crf_ner():
    from ner_baselines import predict, train_crf
    from ner_common import load_gazetteer, read_conll

    gaz_path = NER_DIR / "gazetteer_seed.tsv"
    dev_path = NER_DIR / "silver_dev.conll"
    if not gaz_path.is_file() or not dev_path.is_file():
        raise FileNotFoundError("CRF NER requires gazetteer_seed.tsv and silver_dev.conll")
    seed_gaz = load_gazetteer(gaz_path)
    dev = read_conll(dev_path)
    crf = train_crf(dev, seed_gaz, 0.05, 0.01)
    return crf, seed_gaz, predict


def _load_bilstm_ner():
    import torch
    from ner_bilstm_crf import load_model, predict

    ckpt = MODELS / "phase3_ner_bilstm_crf.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"BiLSTM-CRF checkpoint not found: {ckpt}")
    device = torch.device("cpu")
    model, word_vocab, suffix_vocab, tag_vocab = load_model(ckpt, device)
    return model, word_vocab, suffix_vocab, tag_vocab, device, predict


def tag_ner_sentences(sentences, method="rules"):
    if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
        raise ValueError("sentences must be a list of strings")
    if method not in ("rules", "crf", "bilstm_crf"):
        raise ValueError("NER method must be 'rules', 'crf', or 'bilstm_crf'")

    toks_list = [ner_tokens(s) for s in sentences]
    note = ""
    if method == "rules":
        rule_tag, gaz = cached_resource("ner:rules", _load_rules_ner)
        tags_list = [rule_tag(toks, gaz) if toks else [] for toks in toks_list]
        note = f"Gazetteer + Konkani rules ({len(gaz)} entries)."
    elif method == "crf":
        from ner_common import Sentence

        crf, seed_gaz, predict = cached_resource("ner:crf", _load_crf_ner)
        sents_obj = [Sentence({}, toks, ["O"] * len(toks)) for toks in toks_list if toks]
        pred_iter = iter(predict(crf, sents_obj, seed_gaz)) if sents_obj else iter([])
        tags_list = [next(pred_iter) if toks else [] for toks in toks_list]
        note = "CRF trained on silver_dev (AI-generated silver labels; provisional baseline)."
    else:
        from ner_common import Sentence

        model, word_vocab, suffix_vocab, tag_vocab, device, predict = cached_resource("ner:bilstm", _load_bilstm_ner)
        sents_obj = [Sentence({}, toks, ["O"] * len(toks)) for toks in toks_list if toks]
        pred_iter = iter(predict(model, sents_obj, word_vocab, suffix_vocab, tag_vocab, device)) if sents_obj else iter([])
        tags_list = [next(pred_iter) if toks else [] for toks in toks_list]
        note = "Experimental BiLSTM-CRF pilot trained on silver_dev (provisional baseline)."

    tagged = []
    for toks, tags in zip(toks_list, tags_list):
        tagged.append({
            "tokens": [{"t": t, "tag": g} for t, g in zip(toks, tags)],
            "spans": _ner_spans(toks, tags),
        })
    return {"method": method, "sentences": tagged, "note": note}


# ------------------------------------------------------------------ Neural LM Fluency Scoring & Generation

def _load_neural_lm(kind="transformer"):
    if kind not in ("transformer", "lstm"):
        raise ValueError("neural LM must be 'transformer' or 'lstm'")
    spm_path = MODELS / "spm_unigram_16000.model"
    if not spm_path.is_file():
        raise FileNotFoundError(f"SentencePiece model not found: {spm_path}")
    ckpt = MODELS / "extended" / f"phase3_{kind}.pt"
    if not ckpt.is_file():
        ckpt = MODELS / f"phase3_{kind}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"neural LM checkpoint not found for {kind}")

    import numpy as np
    import sentencepiece as spm
    import torch
    import neural_lm as nl

    sp = spm.SentencePieceProcessor(model_file=str(spm_path))
    V = sp.vocab_size()
    counts_path = MODELS / "demo_piece_counts.npy"
    if counts_path.is_file():
        counts = np.load(counts_path)
    else:
        from common import Corpus

        corpus = Corpus(ASSET_ROOT / "data/splits", splits=("train",))
        flat, off, length = nl.spm_table(corpus, sp)
        d = nl.build_split(corpus, "train", flat, off, length, 0, corpus.counts("train") >= 2)
        counts = np.bincount(d.seq, minlength=V)
    model = nl.make_model(kind, V, counts, SimpleNamespace(ff_context=3, max_len=128))
    nl.load_checkpoint(model, ckpt, model_name=kind, vocab_size=V)
    model.eval()
    return {
        "kind": kind,
        "ckpt": str(ckpt.relative_to(ASSET_ROOT)) if ckpt.is_relative_to(ASSET_ROOT) else ckpt.name,
        "sp": sp,
        "nl": nl,
        "torch": torch,
        "model": model,
        "lock": threading.Lock(),
    }


def score_sentences_fluency(sentences):
    """Score sentences using the extended Transformer LM (per-word PPL) or trigram fallback."""
    if not sentences:
        return []
    try:
        lm = cached_resource("lm:transformer", lambda: _load_neural_lm("transformer"))
    except (FileNotFoundError, ImportError):
        lm = None

    if lm is not None:
        torch, nl, sp, model = lm["torch"], lm["nl"], lm["sp"], lm["model"]
        out = []
        with lm["lock"], torch.no_grad():
            for s in sentences:
                words = tokenize(s)
                if not words:
                    out.append(None)
                    continue
                pieces = sp.encode(" ".join(words), out_type=int)
                seq = (pieces[:126] + [nl.EOS])
                x = torch.tensor([[nl.BOS] + seq[:-1]], dtype=torch.long)
                y = torch.tensor(seq, dtype=torch.long)
                h = model(x)[0]
                lp = model.out.target_logprob(h, y).sum().item() / math.log(2)
                ppl = 2.0 ** (-lp / (len(words) + 1))
                ppl = min(ppl, 999999.0)
                label = "Natural" if ppl < 1500 else "Check" if ppl < 6000 else "Unusual / OCR?"
                out.append({"ppl": round(ppl, 1), "label": label, "model": "Transformer (extended)"})
        return out

    # Fallback: trigram score if neural LM unavailable
    model = trigram_model()
    if model is None:
        return [None] * len(sentences)
    out = []
    for s in sentences:
        words = tokenize(s)
        if not words:
            out.append(None)
            continue
        seq = words + ["</s>"]
        logp = 0.0
        for i, w in enumerate(seq):
            p1 = seq[i - 1] if i >= 1 else "<s>"
            p2 = seq[i - 2] if i >= 2 else "<s>"
            p = max(trigram_context_score(p2, p1, w), 1e-6)
            logp += math.log2(p)
        ppl = min(2.0 ** (-logp / len(seq)), 999999.0)
        label = "Natural" if ppl < 1500 else "Check" if ppl < 6000 else "Unusual / OCR?"
        out.append({"ppl": round(ppl, 1), "label": label, "model": "Trigram LM"})
    return out


def generate_continuations(prompt, model_kind="transformer", temperature=0.8, n=3, top_k=40, max_units=40):
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    try:
        t = float(temperature)
    except (TypeError, ValueError):
        raise ValueError("temperature must be a number") from None
    t = 0.8 if t != t else max(0.3, min(1.5, t))

    lm = cached_resource(f"lm:{model_kind}", lambda: _load_neural_lm(model_kind))
    torch, nl, sp, model = lm["torch"], lm["nl"], lm["sp"], lm["model"]
    prompt_words = tokenize(prompt)
    prompt_ids = sp.encode(" ".join(prompt_words), out_type=int) if prompt_words else []
    gen = torch.Generator().manual_seed(int(time.time()))
    new = [[] for _ in range(n)]

    with lm["lock"], torch.no_grad():
        if model_kind == "lstm":
            h, (hx, cx) = model.rnn(model.emb(torch.tensor([[nl.BOS] + prompt_ids])), None)
            h = h[:, -1].expand(n, -1)
            state = (hx.expand(-1, n, -1).contiguous(), cx.expand(-1, n, -1).contiguous())
            alive = list(range(n))
            for _ in range(max_units):
                logits = model.out.full_logprob(h) / t
                logits[:, nl.UNK] = -float("inf")
                v, i = torch.topk(logits, top_k)
                pick = torch.multinomial(torch.softmax(v, -1), 1, generator=gen)
                nxt = i.gather(1, pick)[:, 0].tolist()
                keep = [r for r, u in enumerate(nxt) if u != nl.EOS]
                for r in keep:
                    new[alive[r]].append(nxt[r])
                if not keep:
                    break
                alive = [alive[r] for r in keep]
                rows = torch.tensor(keep)
                state = (state[0][:, rows], state[1][:, rows])
                h, state = model.rnn(model.emb(torch.tensor([[nxt[r]] for r in keep])), state)
                h = h[:, -1]
        else:
            seqs = [[nl.BOS] + prompt_ids for _ in range(n)]
            alive = list(range(n))
            max_len = model.max_len
            for _ in range(max_units):
                batch_seqs = [seqs[r][-max_len:] for r in alive]
                x = torch.tensor(batch_seqs, dtype=torch.long)
                h = model(x)[:, -1]
                logits = model.out.full_logprob(h) / t
                logits[:, nl.UNK] = -float("inf")
                v, i = torch.topk(logits, top_k)
                pick = torch.multinomial(torch.softmax(v, -1), 1, generator=gen)
                nxt = i.gather(1, pick)[:, 0].tolist()
                next_alive = []
                for idx_pos, u in enumerate(nxt):
                    row_id = alive[idx_pos]
                    if u != nl.EOS:
                        new[row_id].append(u)
                        seqs[row_id].append(u)
                        next_alive.append(row_id)
                if not next_alive:
                    break
                alive = next_alive

    return {
        "prompt": " ".join(prompt_words),
        "model": model_kind,
        "checkpoint": lm["ckpt"],
        "continuations": [sp.decode(units) for units in new],
    }


# ------------------------------------------------------------------ Optional Translation (IndicTrans2)

MT_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"


class _Translator:
    def __init__(self):
        import torch
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError:
            raise ImportError("Translation requires transformers<4.50 installed.") from None
        try:
            try:
                from IndicTransToolkit.processor import IndicProcessor
            except ImportError:
                from IndicTransToolkit import IndicProcessor
        except ImportError:
            raise ImportError("Translation requires IndicTransToolkit installed.") from None
        self.torch = torch
        try:
            self.tok = AutoTokenizer.from_pretrained(MT_MODEL, trust_remote_code=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL, trust_remote_code=True).eval()
        except OSError as exc:
            if "gated" in str(exc) or "401" in str(exc):
                raise FileNotFoundError(
                    f"Translation model {MT_MODEL} is gated on Hugging Face; accept its terms and run `hf auth login`."
                ) from None
            raise
        self.ip = IndicProcessor(inference=True)
        self.lock = threading.Lock()

    def translate(self, sents):
        with self.lock:
            batch = self.ip.preprocess_batch(sents, src_lang="gom_Deva", tgt_lang="eng_Latn")
            inp = self.tok(batch, truncation=True, padding="longest", return_tensors="pt")
            with self.torch.no_grad():
                out = self.model.generate(**inp, num_beams=4, max_length=256, use_cache=True)
            dec = self.tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            return self.ip.postprocess_batch(dec, lang="eng_Latn")


_translation_cache = LRU(128)


def translation_available():
    try:
        import transformers  # noqa: F401
        import IndicTransToolkit  # noqa: F401
        return True
    except ImportError:
        return False


def translate_sentences(sentences):
    if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
        raise ValueError("sentences must be a list of strings")
    sentences = sentences[:40]
    sents = [s.strip() for s in sentences if s.strip()]
    if not sents:
        return {"translations": [""] * len(sentences), "model": MT_MODEL}
    mt = cached_resource("translator", _Translator)
    out = []
    for i in range(0, len(sents), 8):
        chunk = tuple(sents[i:i + 8])
        out += _translation_cache.get(chunk, lambda: list(mt.translate(list(chunk))))
    it = iter(out)
    return {"translations": [next(it) if s.strip() else "" for s in sentences], "model": MT_MODEL}


def extended_status():
    return {
        "autocomplete": (MODELS / "demo_ngram.npz").is_file() or FREQUENCIES.is_file(),
        "ner": (NER_DIR / "gazetteer_seed.tsv").is_file(),
        "ner_bilstm": (MODELS / "phase3_ner_bilstm_crf.pt").is_file(),
        "neural_lm": ((MODELS / "extended/phase3_transformer.pt").is_file() or (MODELS / "phase3_transformer.pt").is_file())
                     and (MODELS / "spm_unigram_16000.model").is_file(),
        "corpus_search": SENTENCES_TSV.is_file(),
        "embeddings": available_embeddings(),
        "translation": translation_available(),
    }
