"""Konkani NLP demo server: one local web page that runs the project's own code and models.

The React page (built into dist/) is served from "/". Each tool on the page sends
POST /api/<tool> with a JSON body; the server calls the matching api_<tool> function
and replies with JSON. Models load on first use and stay in memory.

Tool            Endpoint    Project code it uses
  Language check  langid      clean_text + validate_konkani.judge (Konkani/Marathi/Hindi markers)
  Sentences       segment     clean_text + segment_sentences (sentences, words, aksharas)
  Tokenisers      tokenize    SentencePiece models (BPE / Unigram pieces, pieces per word)
  Autocomplete    complete    word trigram counts from train.txt, stupid backoff
  Similar words   similar     FastText vectors (ft25): neighbours and analogies
  Generate        generate    Phase 3 LSTM language model
  Names (NER)     ner         ner_baselines.rule_tag with the gazetteer
  Corpus search   search      data/processed sentences + results/word_frequencies.csv
  Translate       translate   IndicTrans2 (AI4Bharat): an OUTSIDE pretrained model, not project work

Needs .venv-phase2 and the trained models in data/models. Translation also needs
`transformers<4.50`, `IndicTransToolkit` and Hugging Face access to the gated model
ai4bharat/indictrans2-indic-en-dist-200M (accept its terms, then `.venv-phase2/bin/hf auth login`).

Usage:
    .venv-phase2/bin/python scripts/demo/app.py            # then open http://127.0.0.1:8050
    .venv-phase2/bin/python scripts/demo/app.py --port 8060 --warm --verbose
"""
import argparse
import bisect
import inspect
import ipaddress
import json
import logging
import mimetypes
import re
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# scripts/phase2/tokenizers.py would shadow Hugging Face's `tokenizers` package (needed by transformers
# for translation), so import the real package before the project folders go on sys.path.
try:
    import tokenizers as _hf_tokenizers  # noqa: F401
except ImportError:
    pass
for sub in ("scripts", "scripts/phase2", "scripts/phase3"):
    sys.path.insert(0, str(ROOT / sub))

from corpus_utils import NUM, aksharas, devanagari_ratio, tokenize  # noqa: E402

MODELS = ROOT / "data/models"
DIST = Path(__file__).with_name("dist")
MAX_BODY = 1 << 20                  # bytes per API request; the demo inputs are a few lines of text
log = logging.getLogger("konkani_demo")
_lock = threading.Lock()            # guards _locks only
_locks = {}                         # one build lock per resource, so a slow model does not block the others
_cache = {}                         # resource name -> loaded model or data
_failed = {}                        # resources that cannot load (missing file or package): not retried per request


class NotInVocab(ValueError):
    """A word the embedding model cannot represent (HTTP 422)."""


def cached(name, build):
    """Build each heavy resource once and report how long it took.

    Concurrent first requests for the same resource wait for one build instead of loading it twice;
    requests for other resources are not blocked. A missing file or package is remembered, so every
    later request fails fast with the same message instead of retrying a slow load.
    """
    if name in _cache:
        return _cache[name]
    with _lock:
        lock = _locks.setdefault(name, threading.Lock())
    with lock:
        if name in _cache:
            return _cache[name]
        if name in _failed:
            raise _failed[name]
        t = time.time()
        try:
            value = build()
        except (FileNotFoundError, ImportError) as e:
            _failed[name] = e
            raise
        _cache[name] = value
        print(f"loaded {name} in {time.time() - t:.1f}s", flush=True)
        return value


class LRU:
    """Small thread-safe cache of the most recent results (search hits, translations)."""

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


def require_text(value, name):
    """Reject a JSON field that is not a string (the server turns ValueError into HTTP 400)."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


# ------------------------------------------------------------------ language check

def api_langid(text):
    """Clean each paragraph like the pipeline does, then say whether it is Konkani and why."""
    text = require_text(text, "text")
    from clean_text import LATIN_WORD, OTHER_LETTER, fix_line, is_junk, normalise
    from validate_konkani import judge
    out = []
    # Same order as the pipeline: clean_text (iteration 1) drops junk lines and strips
    # Latin / other-script words, then validate_konkani (iteration 2) judges what is left.
    for para in [p for p in normalise(text).split("\n") if p.strip()]:
        ratio, _ = devanagari_ratio(para)
        removed = LATIN_WORD.findall(para) + OTHER_LETTER.findall(LATIN_WORD.sub(" ", para))
        if is_junk(para):
            reason, n, bad, (k, m, h), cleaned = "junk", len(tokenize(para)), 0, (0, 0, 0), para
        else:
            cleaned = fix_line(para)
            reason, n, bad, (k, m, h) = judge(cleaned)
        label = {"marathi": "Marathi", "hindi": "Hindi", "orthography": "OCR garbage",
                 "numeric": "Number table", "junk": "under 70% Devanagari or boilerplate"
                 }.get(reason, "Konkani" if k else "Konkani (no markers)")
        out.append(dict(text=cleaned, label=label, kept=reason is None, konkani=k, marathi=m, hindi=h,
                        tokens=n, invalid=bad, deva=round(ratio * 100, 1),
                        removed=removed if reason != "junk" else []))
    return {"paragraphs": out}


# ------------------------------------------------------------------ sentences

def api_segment(text):
    """Split text into sentences; list each word's aksharas (written syllables)."""
    text = require_text(text, "text")
    from clean_text import fix_line, normalise
    from segment_sentences import split_sentences
    sents = []
    for para in normalise(text).split("\n"):
        para = fix_line(para)
        for s in split_sentences(para) if para else []:
            words = [w for w in tokenize(s) if w != NUM]
            sents.append(dict(text=s, tokens=len(tokenize(s)),
                              aksharas=[{"w": w, "a": aksharas(w)} for w in words[:12]]))
    return {"sentences": sents}


# ------------------------------------------------------------------ tokenisers

def _spm(name):
    """Load a SentencePiece model from data/models once."""
    import sentencepiece as spm
    return cached(name, lambda: spm.SentencePieceProcessor(model_file=str(MODELS / f"{name}.model")))


def api_tokenize(text):
    """Show the same text as whole words and as pieces from each SentencePiece model."""
    text = require_text(text, "text")
    words = tokenize(text)
    line = " ".join(words)
    rows = [dict(name="Whole words", pieces=words, fertility=1.0)]
    for name, label in (("spm_bpe_32000", "BPE 32k"), ("spm_unigram_16000", "Unigram 16k"),
                        ("spm_bpe_8000", "BPE 8k")):
        pieces = _spm(name).encode(line, out_type=str)
        rows.append(dict(name=label, pieces=pieces, fertility=round(len(pieces) / max(1, len(words)), 2)))
    return {"words": len(words), "rows": rows}


# ------------------------------------------------------------------ autocomplete (word trigram, stupid backoff)

class Trigram:
    """Sorted int64 n-gram keys with counts; a context's continuations are one searchsorted range."""

    def __init__(self):
        path = MODELS / "demo_ngram.npz"            # counted once from train.txt, then loaded from this file
        if path.exists():
            z = np.load(path, allow_pickle=False)
            self.vocab = list(z["vocab"])
            self.uni, self.k2, self.c2, self.k3, self.c3 = z["uni"], z["k2"], z["c2"], z["k3"], z["c3"]
        else:
            self._build(path)
        self.V = len(self.vocab)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.top_uni = np.argsort(-self.uni)[:2000]

    def _build(self, path):
        index, vocab, ids = {"<s>": 0}, ["<s>"], []
        with open(ROOT / "data/splits/train.txt", encoding="utf-8") as f:
            for line in f:
                toks = tokenize(line)
                if not toks:
                    continue
                ids.append(0)
                for t in toks:
                    i = index.get(t)
                    if i is None:
                        i = index[t] = len(vocab)
                        vocab.append(t)
                    ids.append(i)
        a = np.array(ids, np.int64)
        V = len(vocab)
        self.vocab = vocab
        self.uni = np.bincount(a, minlength=V)
        b2 = a[:-1] * V + a[1:]
        b2 = b2[a[1:] != 0]                               # never predict <s>
        self.k2, self.c2 = np.unique(b2, return_counts=True)
        t3 = (a[:-2] * V + a[1:-1]) * V + a[2:]
        t3 = t3[(a[2:] != 0) & (a[1:-1] != 0)]           # no n-gram across a sentence start
        self.k3, self.c3 = np.unique(t3, return_counts=True)
        np.savez(path, vocab=np.array(vocab), uni=self.uni, k2=self.k2, c2=self.c2, k3=self.k3, c3=self.c3)

    def _range(self, keys, counts, base):
        lo, hi = np.searchsorted(keys, [base, base + self.V])
        return keys[lo:hi] - base, counts[lo:hi]

    def suggest(self, history, prefix="", k=10):
        """Top k next words: trigram first, then bigram (x0.4) and unigram (x0.16) if too few."""
        h = [self.index.get(w, -1) for w in (["<s>", "<s>"] + history)[-2:]]
        scores = {}

        def add(ids, cnts, weight):
            if len(cnts) == 0:
                return
            total = cnts.sum()
            for i, c in zip(ids.tolist(), cnts.tolist()):
                w = self.vocab[i]
                if (not prefix or w.startswith(prefix)) and w != "<s>":
                    scores[w] = max(scores.get(w, 0), weight * c / total)

        sources = []
        if h[0] >= 0 and h[1] >= 0:
            add(*self._range(self.k3, self.c3, (h[0] * self.V + h[1]) * self.V), 1.0)
            sources.append("trigram")
        if len(scores) < k and h[1] >= 0:
            add(*self._range(self.k2, self.c2, h[1] * self.V), 0.4)
            sources.append("bigram")
        if len(scores) < k:
            add(self.top_uni, self.uni[self.top_uni], 0.16)
            sources.append("unigram")
        best = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [dict(word=w, score=round(s, 4)) for w, s in best], sources


def api_complete(text):
    """Next-word suggestions for the text typed so far."""
    text = require_text(text, "text")
    model = cached("trigram", Trigram)
    words = tokenize(text)
    prefix = ""
    if text and not text[-1].isspace() and words:
        prefix = words.pop()                            # still typing this word
    sugg, sources = model.suggest(words, prefix)
    return {"suggestions": sugg, "prefix": prefix, "backoff": sources}


# ------------------------------------------------------------------ embeddings

def _kv():
    """Load the FastText vectors (ft25 if present, else ft)."""
    from gensim.models import KeyedVectors
    name = "ft25" if (MODELS / "ft25.kv").exists() else "ft"
    return cached("fasttext", lambda: KeyedVectors.load(str(MODELS / f"{name}.kv")))


def api_similar(word, a="", b="", c=""):
    """Nearest neighbours of `word`, or the analogy a : b :: c : ?"""
    word, a, b, c = (
        require_text(value, name) for value, name in ((word, "word"), (a, "a"), (b, "b"), (c, "c"))
    )
    word, a, b, c = (value.strip() for value in (word, a, b, c))
    if not word and not (a and b and c):
        raise ValueError("provide a word or all three analogy terms")
    kv = _kv()
    out = {}
    try:
        if word:
            known = word in kv.key_to_index
            out["neighbours"] = [dict(word=w, sim=round(s, 3)) for w, s in kv.most_similar(word, topn=12)]
            out["known"] = known
        if a and b and c:
            res = kv.most_similar(positive=[b, c], negative=[a], topn=5)
            out["analogy"] = [dict(word=w, sim=round(s, 3)) for w, s in res]
    except KeyError as e:          # gensim: no vector and no character n-gram for the word
        raise NotInVocab(f"not in the model's vocabulary: {e}") from None
    return out


# ------------------------------------------------------------------ LSTM generation

class Generator:
    """The Phase 3 LSTM language model, loaded once, used to continue a prompt."""

    def __init__(self):
        ckpt = MODELS / "extended/phase3_lstm.pt"
        if not ckpt.exists():
            ckpt = MODELS / "phase3_lstm.pt"
        if not ckpt.exists():
            raise FileNotFoundError(
                "no LSTM checkpoint found; run scripts/phase3/neural_lm.py with verified train/dev/test splits"
            )
        spm_path = MODELS / "spm_unigram_16000.model"
        if not spm_path.exists():
            raise FileNotFoundError(f"SentencePiece model not found: {spm_path}")
        import torch
        import sentencepiece as spm
        import neural_lm as nl
        self.torch, self.nl = torch, nl
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        V = self.sp.vocab_size()
        counts_path = MODELS / "demo_piece_counts.npy"
        if counts_path.exists():
            counts = np.load(counts_path)
        else:                                       # same unit counts the trainer used for the adaptive softmax
            from common import Corpus
            corpus = Corpus(ROOT / "data/splits", splits=("train",))
            flat, off, length = nl.spm_table(corpus, self.sp)
            d = nl.build_split(corpus, "train", flat, off, length, 0, corpus.counts("train") >= 2)
            counts = np.bincount(d.seq, minlength=V)
            np.save(counts_path, counts)
        args = SimpleNamespace(ff_context=3, max_len=128)
        self.model = nl.make_model("lstm", V, counts, args)
        nl.load_checkpoint(self.model, ckpt, model_name="lstm", vocab_size=V)
        self.model.eval()
        self.ckpt = str(ckpt.relative_to(ROOT))
        self.lock = threading.Lock()

    def step(self, ids, state):
        """Hidden state after feeding `ids` (B x T) to the LSTM, carrying `state` forward.

        Same computation as nl.forward on the whole prefix (dropout is off in eval mode), but each new
        unit costs one LSTM step instead of re-reading the prompt and everything generated so far.
        """
        h, state = self.model.rnn(self.model.emb(ids), state)
        return h[:, -1], state

    def generate(self, prompt, n=3, temperature=0.8, top_k=40, max_units=40):
        """Sample n continuations of `prompt` with top-k sampling, stopping at end of sentence."""
        torch, nl = self.torch, self.nl
        prompt_ids = self.sp.encode(" ".join(tokenize(prompt)), out_type=int) if prompt.strip() else []
        gen = torch.Generator().manual_seed(int(time.time()))
        new = [[] for _ in range(n)]
        with self.lock, torch.no_grad():
            h, (hx, cx) = self.step(torch.tensor([[nl.BOS] + prompt_ids]), None)   # the prompt is read once
            # The n continuations are sampled side by side as one batch: one output-layer call per step
            # instead of n. Each row is still an independent top-k sample from the same distribution.
            h, state = h.expand(n, -1), (hx.expand(-1, n, -1).contiguous(), cx.expand(-1, n, -1).contiguous())
            alive = list(range(n))
            for _ in range(max_units):
                logits = self.model.out.full_logprob(h) / temperature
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
                h, state = self.step(torch.tensor([[nxt[r]] for r in keep]), state)
        return [self.sp.decode(units) for units in new]


def api_generate(prompt, temperature=0.8):
    """Continue a prompt three times; temperature is clamped to the slider range 0.3-1.5."""
    prompt = require_text(prompt, "prompt")
    try:
        t = float(temperature)
    except (TypeError, ValueError):
        raise ValueError("temperature must be a number") from None
    t = 0.8 if t != t else max(0.3, min(1.5, t))       # NaN falls back to the default
    g = cached("lstm", Generator)
    return {"prompt": " ".join(tokenize(prompt)), "continuations": g.generate(prompt, temperature=t),
            "checkpoint": g.ckpt}


# ------------------------------------------------------------------ NER

def ner_tokens(line):
    """Same tokens as the NER data: corpus words with punctuation dropped and numbers kept as written."""
    from corpus_utils import TOKEN_RE
    return [m.group() for m in TOKEN_RE.finditer(line)]


def _ner():
    """The rule tagger and its gazetteer (seed list plus names from the silver dev set)."""
    from ner_baselines import rule_tag
    from ner_common import gazetteer_from_sents, load_gazetteer, read_conll
    gaz = load_gazetteer(ROOT / "data/eval/ner/gazetteer_seed.tsv")
    dev = ROOT / "data/eval/ner/silver_dev.conll"
    if dev.exists():
        gaz = {**gazetteer_from_sents(read_conll(dev)), **gaz}
    return rule_tag, gaz


def api_ner(text):
    """Tag each line with PER/LOC/ORG/MISC/DATE using rules and the gazetteer."""
    text = require_text(text, "text")
    rule_tag, gaz = cached("ner", _ner)
    out = []
    for line in [l for l in text.split("\n") if l.strip()]:
        toks = ner_tokens(line)
        tags = rule_tag(toks, gaz)
        out.append([dict(t=t, tag=g) for t, g in zip(toks, tags)])
    return {
        "sentences": out,
        "gazetteer_entries": len(gaz),
        "note": "Rule/gazetteer suggestions only; silver_dev entries are AI-generated and not human-verified gold.",
    }


# ------------------------------------------------------------------ corpus search

def _corpus():
    """Load word frequencies and all corpus sentences for search."""
    freq = {}
    with open(ROOT / "results/word_frequencies.csv", encoding="utf-8") as f:
        next(f)
        for line in f:
            rank, typ, n, rel, cum = line.rstrip("\n").split(",")[:5]
            freq[typ] = (int(rank), int(n), float(cum))
    docs, texts, names = [], [], {}
    with open(ROOT / "data/processed/combined/sentences.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            doc, _, _, s = line.rstrip("\n").split("\t", 3)
            docs.append(names.setdefault(doc, doc))         # one string object per document id
            texts.append(s)
    # All sentences in one string, one per line, so a search is a C-level substring scan instead of
    # a Python loop over a million sentences. starts[i] is the offset of sentence i in the blob.
    starts = [0] * len(texts)
    pos = 0
    for i, s in enumerate(texts):
        starts[i] = pos
        pos += len(s) + 1
    return SimpleNamespace(freq=freq, docs=docs, blob="\n".join(texts), starts=starts)


DEVA = "ऀ-ॿ‌‍"                   # Devanagari block plus ZWNJ / ZWJ: letters that continue a word
_deva_char = re.compile(f"[{DEVA}]")
_search_cache = LRU(256)
MAX_SEARCH_LIMIT = 200


def find_sentences(corpus, word, limit):
    """(number of sentences containing `word` as a whole word, the first `limit` of them as indices).

    A match is `word` not preceded or followed by a Devanagari letter, as in
    re.search(r"(?<![DEVA])word(?![DEVA])", sentence). Overlapping occurrences are tried, and after a
    hit the scan skips to the next sentence, so each sentence is counted once.
    """
    if "\n" in word:                          # sentences never contain a newline
        return 0, []
    blob, starts, n = corpus.blob, corpus.starts, len(word)
    find, letter = blob.find, _deva_char.match    # str.find is a fast C substring search
    total, hits, pos = 0, [], 0
    while True:
        p = find(word, pos)
        if p < 0:
            return total, hits
        if (p and letter(blob, p - 1)) or letter(blob, p + n):
            pos = p + 1                       # inside a longer word: try the next (overlapping) start
            continue
        i = bisect.bisect_right(starts, p) - 1
        total += 1
        if len(hits) < limit:
            hits.append(i)
        if i + 1 >= len(starts):
            return total, hits
        pos = starts[i + 1]


def api_search(word, limit=25):
    """Frequency, rank and example sentences for one word."""
    word = require_text(word, "word")
    word = word.strip()
    if not word:
        raise ValueError("search word must not be empty")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("search result limit must be positive")
    limit = min(limit, MAX_SEARCH_LIMIT)
    corpus = cached("corpus", _corpus)
    total, idx = _search_cache.get((word, limit), lambda: find_sentences(corpus, word, limit))
    blob, starts = corpus.blob, corpus.starts
    hits = [dict(doc=corpus.docs[i], text=blob[starts[i]:(starts[i + 1] - 1 if i + 1 < len(starts) else None)])
            for i in idx]
    rank, n, cum = corpus.freq.get(word, (None, 0, None))
    return {"word": word, "rank": rank, "count": n, "sentences_total": total, "hits": hits,
            "corpus_sentences": len(starts)}


# ------------------------------------------------------------------ translation (outside model)

MT_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"


class Translator:
    """IndicTrans2 Konkani-to-English model (outside model, used only for the Translate buttons)."""

    def __init__(self):
        import torch
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError:
            raise ImportError("English translation is not available on this install "
                              "(transformers not installed; pip install 'transformers<4.50')") from None
        try:
            try:
                from IndicTransToolkit.processor import IndicProcessor
            except ImportError:
                from IndicTransToolkit import IndicProcessor
        except ImportError:
            raise ImportError("English translation is not available on this install "
                              "(IndicTransToolkit not installed; not supported on Windows)") from None
        self.torch = torch
        try:
            self.tok = AutoTokenizer.from_pretrained(MT_MODEL, trust_remote_code=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL, trust_remote_code=True).eval()
        except OSError as e:
            if "gated" in str(e) or "401" in str(e):
                raise FileNotFoundError(
                    f"translation model {MT_MODEL} is gated: accept its terms on huggingface.co, "
                    "then run `.venv-phase2/bin/hf auth login` and restart the demo") from None
            raise
        self.ip = IndicProcessor(inference=True)
        # The Rust tokenizer and the IndicProcessor keep per-call state ("Already borrowed" errors under
        # concurrent use), and two beam searches at once only compete for the same CPU cores.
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


def api_translate(sentences):
    """English for each sentence, in the same positions as the input list."""
    if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
        raise ValueError("sentences must be a list of strings")
    # Positions are kept: the page matches translations to its sentences by index, so a blank
    # sentence gets "" instead of shifting every later translation up by one.
    sentences = sentences[:40]                                     # keep one request to a few seconds
    sents = [s.strip() for s in sentences if s.strip()]
    if not sents:
        return {"translations": [""] * len(sentences), "model": MT_MODEL}
    mt = cached("translator", Translator)
    out = []
    for i in range(0, len(sents), 8):
        chunk = tuple(sents[i:i + 8])          # fixed batches of 8, so a cached batch gives the same result
        out += _translation_cache.get(chunk, lambda: list(mt.translate(list(chunk))))
    it = iter(out)
    return {"translations": [next(it) if s.strip() else "" for s in sentences], "model": MT_MODEL}


# ------------------------------------------------------------------ server

API = {"langid": api_langid, "segment": api_segment, "tokenize": api_tokenize, "complete": api_complete,
       "similar": api_similar, "generate": api_generate, "ner": api_ner, "search": api_search,
       "translate": api_translate}


JSON_TYPE = "application/json; charset=utf-8"


class Handler(BaseHTTPRequestHandler):
    """Serves the built React page (GET) and the JSON API (POST /api/<tool>)."""

    server_version = "KonkaniDemo"
    sys_version = ""

    def _send(self, code, body, ctype, cache="no-store"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", cache)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass                                    # the browser closed the tab or gave up

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False), JSON_TYPE)

    def do_GET(self):
        """Serve index.html and the files in dist/assets; everything else is 404."""
        route = unquote(urlsplit(self.path).path)
        index = route in ("/", "/index.html")
        try:
            if index:
                path = DIST / "index.html"
            elif route.startswith("/assets/"):
                path = (DIST / route.lstrip("/")).resolve()
                if not path.is_relative_to((DIST / "assets").resolve()):
                    return self._send(404, "not found", "text/plain; charset=utf-8")
            else:
                return self._send(404, "not found", "text/plain; charset=utf-8")
            if not path.is_file():
                if index:
                    return self._send(503, "Demo not built. Run: cd scripts/demo && npm install && npm run build",
                                      "text/plain; charset=utf-8")
                return self._send(404, "not found", "text/plain; charset=utf-8")
            data = path.read_bytes()
        except (OSError, ValueError):               # e.g. a NUL byte or an over-long name in the URL
            return self._send(404, "not found", "text/plain; charset=utf-8")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json", "image/svg+xml"):
            ctype += "; charset=utf-8"
        # Vite puts a content hash in every asset name, so assets never change under the same URL.
        self._send(200, data, ctype, "no-cache" if index else "public, max-age=31536000, immutable")

    do_HEAD = do_GET

    def do_POST(self):
        t = time.perf_counter()
        name = urlsplit(self.path).path.removeprefix("/api/")
        code = self._post(name)
        log.info("POST /api/%s %d %.0f ms", name, code, (time.perf_counter() - t) * 1000)

    def _post(self, name):
        """Check the request, call the API function and send JSON; returns the HTTP status."""
        fn = API.get(name)
        if not fn:
            self._json(404, {"error": f"unknown endpoint {name}"})
            return 404
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            self.close_connection = True
            self._json(400, {"error": "invalid Content-Length"})
            return 400
        if length > MAX_BODY:
            self.close_connection = True            # the unread body must not be parsed as a next request
            self._json(413, {"error": f"request body over {MAX_BODY} bytes"})
            return 413
        body = self.rfile.read(length)
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if length and ctype != "application/json":
            # A plain HTML form or a text/plain fetch from another website cannot send this header
            # without a CORS preflight, which this server never answers.
            self._json(415, {"error": "send the request body as application/json"})
            return 415
        try:
            args = json.loads(body or b"{}")
            if not isinstance(args, dict):
                raise ValueError("request body must be a JSON object")
            inspect.signature(fn).bind(**args)  # unknown or missing fields are the caller's mistake
        except (UnicodeDecodeError, ValueError, TypeError) as e:
            self._json(400, {"error": str(e)})
            return 400
        try:
            res = fn(**args)
        except (FileNotFoundError, ImportError) as e:
            code, msg = 503, str(e)                 # a model or optional package is not installed
        except NotInVocab as e:
            code, msg = 422, str(e)                 # well-formed request, but the word has no vector
        except ValueError as e:
            code, msg = 400, str(e)
        except Exception:                           # full traceback goes to the log, not to the browser
            log.exception("demo API endpoint %s failed", name)
            code, msg = 500, "internal server error (details in the server log)"
        else:
            self._json(200, res)
            return 200
        self._json(code, {"error": msg})
        return code

    def log_message(self, fmt, *args):
        log.debug("%s " + fmt, self.address_string(), *args)


def main():
    """Parse options, optionally preload every model, then serve until Ctrl+C."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--warm", action="store_true", help="load every model at start instead of on first use")
    ap.add_argument("--verbose", action="store_true", help="log every request with its time")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        public = not ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        public = args.host != "localhost"
    if public:
        log.warning("listening on %s: anyone who can reach this address can use the demo "
                    "(there is no login)", args.host)
    if args.warm:
        api_tokenize("घर"), api_ner("गोंय"), _kv(), cached("trigram", Trigram), cached("corpus", _corpus)
        try:
            cached("lstm", Generator)
        except FileNotFoundError as e:
            print(f"Generate tab unavailable: {e}", flush=True)
        try:
            cached("translator", Translator)
        except (FileNotFoundError, ImportError) as e:
            print(f"Translation unavailable: {e}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"Konkani NLP demo on http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
