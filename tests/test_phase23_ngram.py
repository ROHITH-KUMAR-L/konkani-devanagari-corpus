"""N-gram LMs: distributions sum to 1, and modified KN matches an independent dict-based reference."""
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import ngram_lm as ng  # noqa: E402

BOS, EOS = ng.BOS, ng.EOS


def toy_stream(seed=0, V=9, n=300):
    rng = np.random.default_rng(seed)
    sents = [rng.integers(3, V, size=rng.integers(1, 7)) for _ in range(n)]
    sents += [np.array([3, 4, 5])] * 25
    tok = np.concatenate(sents).astype(np.int32)
    return ng.Stream(tok, np.array([len(s) for s in sents])), sents, V


def reference_mkn(sents, V, N):
    """Chen & Goodman interpolated modified KN written from the textbook definition."""
    grams = [None] + [Counter() for _ in range(N)]
    for s in sents:
        seq = [BOS] + list(map(int, s)) + [EOS]
        for k in range(1, N + 1):
            for i in range(len(seq) - k + 1):
                grams[k][tuple(seq[i:i + k])] += 1
    adj = [None] * (N + 1)
    for k in range(1, N + 1):
        if k == N:
            adj[k] = dict(grams[k])
        else:
            left = Counter(g[1:] for g in grams[k + 1])        # N1+(. g)
            adj[k] = {g: (left[g] if left[g] > 0 else c) for g, c in grams[k].items()}
    adj[1][(BOS,)] = 0
    disc = {}
    for k in range(1, N + 1):
        n = Counter(min(int(c), 5) for c in adj[k].values() if c > 0)
        if n[1] == 0 or n[2] == 0:
            disc[k] = (0.0, 0.0, 0.0, 0.0)
            continue
        n1, n2, n3, n4 = (max(n[i], 1) for i in (1, 2, 3, 4))
        Y = n1 / (n1 + 2 * n2)
        disc[k] = (0.0, max(0.0, min(1, 1 - 2 * Y * n2 / n1)), max(0.0, min(2, 2 - 3 * Y * n3 / n2)),
                   max(0.0, min(3, 3 - 4 * Y * n4 / n3)))

    def D(k, c):
        return disc[k][min(int(c), 3)] if c > 0 else 0.0

    total1 = sum(adj[1].values())
    d1 = sum(D(1, c) for c in adj[1].values())

    def p1(w):
        if w == BOS:
            return 0.0
        a = adj[1].get((w,), 0)
        return max(a - D(1, a), 0) / total1 + d1 / total1 / (V - 1)

    ctx_tot = [None] + [defaultdict(float) for _ in range(N)]
    ctx_d = [None] + [defaultdict(float) for _ in range(N)]
    for k in range(2, N + 1):
        for g, a in adj[k].items():
            ctx_tot[k][g[:-1]] += a
            ctx_d[k][g[:-1]] += D(k, a)

    def prob(hist, w):
        p = p1(w)
        for k in range(2, min(N, len(hist) + 1) + 1):
            h = tuple(hist[-(k - 1):])
            den = ctx_tot[k].get(h, 0.0)
            if den == 0:
                continue
            a = adj[k].get(h + (w,), 0)
            p = max(a - D(k, a), 0) / den + ctx_d[k][h] / den * p
        return p
    return prob


class KneserNeyTests(unittest.TestCase):
    def test_mkn_matches_reference_and_sums_to_one(self):
        st, sents, V = toy_stream()
        N = 3
        C = ng.Counts(st, V, N)
        model = ng.KneserNey(C, True)
        ref = reference_mkn(sents, V, N)
        rng = np.random.default_rng(1)
        hists = [[], [BOS], [BOS, 3], [3, 4], [8, 8], [BOS, 7]] + \
            [list(rng.integers(3, V, size=2)) for _ in range(10)]
        for h in hists:
            dist = ng.prob_all(model, C, h, N)
            self.assertAlmostEqual(dist.sum(), 1.0, places=6, msg=f"hist={h}")
            for w in range(V):
                if w == BOS:
                    continue
                self.assertAlmostEqual(dist[w], ref(h, w), places=5, msg=f"hist={h} w={w}")

    def test_every_model_sums_to_one(self):
        st, _, V = toy_stream(seed=3)
        for N in (2, 4):
            C = ng.Counts(st, V, N)
            for model in ng.make_models(C, [0.05]):
                for h in ([], [BOS], [BOS, 4, 5], [6, 7, 8]):
                    self.assertAlmostEqual(ng.prob_all(model, C, h[-(N - 1):] if N > 1 else [], N).sum(),
                                           1.0, places=6, msg=f"{model.name} N={N} hist={h}")

    def test_scorer_matches_distribution(self):
        st, _, V = toy_stream(seed=5)
        N = 3
        C = ng.Counts(st, V, N)
        model = ng.KneserNey(C, True)
        lp = ng.log2probs(model, C, st, N)
        pred = np.flatnonzero(st.tok != BOS)
        for i in range(0, len(pred), 37):
            p = pred[i]
            h = list(st.tok[max(p - st.pos[p], p - (N - 1)): p])
            self.assertAlmostEqual(lp[i], np.log2(ng.prob_all(model, C, h, N)[st.tok[p]]), places=9)


if __name__ == "__main__":
    unittest.main()
