# Phase 3 (part A): neural language models

This document covers requirement FR-P3-1 (neural LMs: feed-forward, LSTM, small Transformer, compared by perplexity with the Phase 2 n-gram LMs) from [PRD.md](../PRD.md) section 7. It reuses the units and the evaluation of [phase2_lm.md](phase2_lm.md), so the numbers are directly comparable.

> **Data.** All numbers come from the final corpus splits (`corpus-v1.0`, 22 Nov 2026): train 893,710 sentences / 8,461,056 word tokens, dev 106,823 / 1,008,663, test 109,907 / 1,036,051, the same splits as [phase2_lm.md](phase2_lm.md). The n-gram baselines were re-run on these splits (`results/phase3/ngram_baseline/`). An earlier draft used a 4.77M-token snapshot; the method is unchanged.

## 1. How to run

```bash
bash scripts/run_phase3_lm.sh                     # .venv-phase2/bin/python; override with PYTHON=...
SPLITS=/abs/path/to/splits bash scripts/run_phase3_lm.sh
bash scripts/run_phase3_lm.sh --models lstm transformer --budget lstm=25 transformer=25 \
    --eval-every 300 --out results/phase3/extended --models-dir data/models/extended   # the longer run of §3.2
```

PyTorch (CPU build) comes from `requirements.txt`; the script installs an unpinned CPU wheel only as a fallback if `torch` is missing. It then runs three steps:

| Step | Script | Outputs |
|---|---|---|
| SentencePiece Unigram-16k (only if missing) | `scripts/phase3/neural_lm.py --prepare-only` | `data/models/spm_unigram_16000.model` (git-ignored); same settings as `scripts/phase2/tokenizers.py` |
| n-gram baselines on the same splits | `scripts/phase2/ngram_lm.py --skip curve` | `results/phase3/ngram_baseline/{ngram,subword}_perplexity.csv`, `plots/ngram_perplexity.png` |
| Neural LMs | `scripts/phase3/neural_lm.py` | `results/phase3/neural_perplexity.csv`, `training_log.csv`, `comparison.csv`, `samples.md`, `plots/loss_curves.png`, `plots/comparison.png`; checkpoints `data/models/phase3_*.pt` (git-ignored) |

Neural LM checkpoints are written atomically with a format version, model name,
and vocabulary size. The loader accepts older plain state-dict checkpoints and
rejects versioned checkpoints with a mismatched model or vocabulary. Training
fails explicitly for empty train/dev splits and invalid positive settings.

**Runtime.** Default run 22 min end to end on the team laptop (AMD Ryzen 7 8845HS, 8 cores, no GPU). The neural step is time-boxed per model: FFNN 2.5 min, LSTM 7 min, Transformer 7 min, char LSTM 3.5 min of training, plus test scoring. The extended run (§3.2) was run on a Kaggle GPU in about 30 min, because the laptop ran out of memory. Other jobs (embedding training) shared the CPU during the default run, so a free machine trains further within the same budget. Seed: 2026 (`--seed`). All options: `--help`.

## 2. Method

### 2.1 Units and events (same as Phase 2)

* Text: every line of `data/splits/*.txt`, tokenised with `corpus_utils.tokenize` (punctuation removed, numbers become `<NUM>`) and loaded with `scripts/phase2/common.py`. Lines without a word token are skipped.
* Subword models use the Phase 2 **SentencePiece Unigram-16k** model (identity normalisation, `<NUM>` as one piece). The char model uses the 85 symbols of the train text (characters, the space, and `<NUM>` as one private-use symbol) plus `<unk>`, `<s>`, `</s>`: 88 units. No unknown character occurs in dev or test. Words are separated by one space, and `<NUM>` counts as one character.
* **Every sentence is modelled on its own**, exactly like the n-gram LMs: input `<s> u1 … um`, targets `u1 … um </s>`. No context crosses a sentence boundary, so the neural models do not get extra information the n-gram models lack.
* Metrics on the full test split:
  * **per-word perplexity** = 2^(−Σ log2 P / (word tokens + sentences)), the normalisation of the Phase 2 subword LM. This is the number to compare across units (pieces, characters, n-gram or neural).
  * **per-unit perplexity** (per piece, or per character for the char model). Only comparable between models with the same units.
  * **bits per character (bpc)** = −Σ log2 P / characters, where characters = word characters + one space between words + one end-of-sentence per sentence (6,734,582 on test). For the n-gram rows it is derived from their per-word perplexity with the same denominators.
  * **in-vocabulary** per-word perplexity: only tokens whose word has train count ≥ 2 (plus `</s>`), the events of the Phase 2 word LM, where OOV tokens become `<UNK>`. This lets the open-vocabulary models be compared with the word 4-gram on the same events. Each word token owns its pieces (and, in the char model, its leading space).

### 2.2 Models

| Model | Architecture | Parameters |
|---|---|---:|
| `ffnn` (Bengio et al. 2003) | embeddings (128) of the previous 3 pieces (like a 4-gram), concatenated → tanh 512 → 256 → softmax | 4.1M |
| `lstm` | embedding 256 → 1-layer LSTM 512, dropout 0.2 → softmax | 9.2M |
| `transformer` | 4 pre-LN decoder layers, d = 256, 4 heads, FF 1024 (GELU), learned positions, context 128 pieces, dropout 0.1 → softmax | 9.0M |
| `char_lstm` | the LSTM above over characters, plain softmax over 88 | 1.6M |

* **Output layer.** The subword models end in an **adaptive softmax** (Grave et al. 2017; `nn.AdaptiveLogSoftmaxWithLoss`): the 2,000 most frequent pieces (by train frequency) form the head, pieces 2,000-6,000 and 6,000-16,000 two tail clusters with 2× and 4× smaller projections. It is an exact, normalised distribution, so the perplexities are exact. On this CPU a full 16k softmax took about 0.9 s per 4,096-token batch, more than the rest of the network; the adaptive softmax makes it several times cheaper.
* **bfloat16.** The network body runs under bfloat16 autocast (2-4× faster on CPUs with AVX512-BF16); the output layer always runs in float32. `--no-bf16` turns it off.

### 2.3 Training and early stopping

* AdamW (weight decay 0.01), learning rate 2e-3 (Transformer 1e-3), linear warm-up over 200 steps, gradient clipping at 1.0.
* Sentences are bucketed by length into batches of about 4,096 target units. Sentences longer than 128 pieces (256 characters) are cut into chunks for training only. At test time the LSTMs read whole sentences, and the Transformer scores longer sentences with a sliding window (stride 64) so every piece has at least 64 pieces of context.
* **Early stopping on dev.** Every 200 steps (300 in the extended run) the model is scored on a fixed random sample of 3,000 dev sentences (seed 2026). If dev per-word perplexity did not improve by at least 0.1%, the learning rate is halved; after 3 such evaluations in a row training stops. Training also stops at the model's time budget or after 5 epochs. The best dev checkpoint is the one tested.
* All train sentences are used (`--max-train-sentences 0`); the time budget is what limits training.

## 3. Results (test split)

### 3.1 Default run (laptop CPU, about 22 min in total)

Rerun on 30 Nov 2026 after the scale-up (15.35M-token corpus, splits with cross-split dedup).

| Model | Unit | Training | Epochs | Per-word PPL | Per-unit PPL | bpc | In-vocab per-word PPL |
|---|---|---|---:|---:|---:|---:|---:|
| mKN 3-gram | Unigram-16k pieces | counts, about 1 min for all n | – | 1,056 | 201.3 | 1.698 | 581.0 |
| mKN 4-gram | Unigram-16k pieces | | – | 922 | 181.6 | 1.665 | 510.5 |
| **mKN 5-gram** | Unigram-16k pieces | | – | **894** | **177.4** | **1.657** | **495.4** |
| mKN 4-gram | words (count ≥ 2, OOV → `<UNK>`) | | – | (481.4, not comparable) | – | – | 537.3 |
| FFNN | Unigram-16k pieces | 2.5 min | 0.26 | 5,197 | 677.9 | 2.086 | 2,787 |
| LSTM | Unigram-16k pieces | 7 min | 0.38 | 2,583 | 398.0 | 1.916 | 1,414 |
| Transformer | Unigram-16k pieces | 7 min | 0.21 | 3,684 | 521.6 | 2.002 | 1,979 |
| char LSTM | characters | 3.5 min budget (see note) | 0.03 | 35,060 | 5.86 per char | 2.552 | 20,156 |

All four neural models stopped at their time budget, not by early stopping. The char LSTM result is not usable: the laptop ran out of memory during its run, its step 600 → 658 took 20 minutes (swap), so it trained on only 0.03 epochs. Earlier snapshot (10.51M tokens): mKN 5-gram 1,121, LSTM 2,620, char LSTM 10,223.

### 3.2 Extended run (Kaggle GPU, 25 min budget per model)

Run on 1 Dec 2026 on a Kaggle GPU notebook (same code and splits; `--models lstm transformer --budget lstm=25 transformer=25 --eval-every 300`), because the laptop ran out of memory. **A GPU trains far more steps per minute than the laptop CPU, so these numbers are not comparable with the earlier 25-minute CPU runs; compare them with the n-gram models instead.**

| Model | Training | Epochs | Steps | Stopped by | Per-word PPL | Per-piece PPL | bpc | In-vocab per-word PPL |
|---|---|---:|---:|---|---:|---:|---:|---:|
| mKN 4-gram (pieces) | – | – | – | – | 922 | 181.6 | 1.665 | 510.5 |
| mKN 5-gram (pieces) | – | – | – | – | 894 | 177.4 | 1.657 | 495.4 |
| LSTM | 7.2 min | 4.62 | 20,400 | early stopping | 981 | 190.3 | 1.680 | 544.2 |
| **Transformer** | 18.5 min | 4.21 | 18,600 | early stopping | **806** | **163.9** | **1.632** | **445.6** |

From `results/phase3/extended/` (n-gram rows: `results/phase3/ngram_baseline/`). Both models stopped early (3 dev evaluations without improvement) well inside the budget. Earlier CPU run (10.51M-token snapshot, not converged): LSTM 1,389, Transformer 1,587 against a 5-gram of 1,121.

Samples (temperature 0.8, top-k 40): `results/phase3/samples.md` and `results/phase3/extended/samples.md`.

## 4. Observations and inferences

1. **With the default CPU budget, every neural model is far worse than modified Kneser-Ney.** The best, the LSTM, reaches 2,583 per word (398 per piece) against 894 (177) for the mKN 5-gram, after seeing about 40% of the training pieces once. The mKN model is built from exact counts of all the data in about a minute. *Inference:* on a laptop CPU, the default run compares a fully trained n-gram model with neural models that have not finished one epoch; it shows the cost of neural training, not the limit of the architectures.

2. **Trained to convergence on a GPU, the Transformer beats the best n-gram model.** It scores 806 per word (1.632 bpc) against 894 (1.657 bpc) for the mKN 5-gram: 10% lower perplexity. The LSTM converges to 981, 10% worse than the 5-gram. Both stopped by early stopping after about 4.5 epochs. *Inference:* the earlier "neural loses to KN" result was a compute limit, not a data or architecture limit; given enough steps, attention over the whole sentence uses context an n-gram model cannot.

3. **The Transformer's gain is on known words.** On in-vocabulary tokens it scores 446 against 495 for the 5-gram and 544 for the LSTM. On words outside the n-gram vocabulary all models still pay about 30–31 bits per word. *Inference:* the neural models model frequent inflected forms better, but no model here spells unseen words cheaply; more data or a character-aware model is needed for that.

4. **The Transformer learns more per token, the LSTM more per second.** After the same 12.3M training pieces, dev per-word perplexity is 1,906 for the Transformer and 2,265 for the LSTM. One GPU step took about 0.060 s for the Transformer and 0.021 s for the LSTM, so the LSTM converged in 7 minutes and the Transformer in 18. *Inference:* when training time is cheap the Transformer is the better model; under a tight CPU time box the LSTM gets further.

5. **The feed-forward model is the weakest neural model.** With a 3-piece history (the context of a 4-gram) the FFNN reaches 5,197 per word after 0.26 epochs. A fixed window cannot use the rest of the sentence, while Konkani case markers and verb agreement often depend on words more than three pieces back (one word is 1.31 pieces on average). *Inference:* the FFNN reproduces the n-gram's Markov limit with a smoother estimate; recurrence or attention over the whole sentence is what the later models add.

6. **The character LSTM needs a rerun.** On the 10.51M-token snapshot it reached 2.27 bpc (10,223 per word) after 0.16 epochs; in the 30 Nov rerun the machine was swapping and it trained for only 0.03 epochs (2.55 bpc). A character model predicts about 4.4× more units than the piece model, so in the same time it sees much less text. *Inference:* character-level modelling suits spelling tasks, but at this compute subword units are the better trade-off for language modelling.

7. **Per-unit numbers alone mislead in the same way as in Phase 2.** The char LSTM's per-character perplexity and the word 4-gram's 481 both look far better than the subword 5-gram's 894, but they predict different events. Only per-word perplexity (or bpc) over the same text, and in-vocabulary perplexity over the same tokens, put all models on one scale.

8. **The samples show the news domain and the numbers.** Most samples are news phrases with dates, places, officials and `<NUM>` tokens, e.g. the extended LSTM's `हे विशीं उलयतना मुख्यमंत्री डॉ प्रमोद सावंत हांणी सांगलें` ("speaking about this, Chief Minister Dr Pramod Sawant said"). Most of the corpus is news and `<NUM>` is one of the most frequent tokens. *Inference:* generation in other domains needs the balanced splits (`data/splits/balanced/`).

## 5. Limitations and notes

* **Compute limits the CPU runs.** Only the GPU runs (§3.2) reached early stopping. No hyper-parameters were tuned (one setting per model, chosen for CPU speed). Learning rate, dropout, depth and the adaptive-softmax cut-offs are all untuned, so the neural numbers are lower bounds on what these architectures can do on this corpus.
* The timings were measured while other jobs shared the CPU, so the default budgets give somewhat different amounts of training on another machine. That changes the numbers (the budget is in minutes, not steps); use `--budget` or `--max-epochs` for exact reproduction of a given amount of training.
* bfloat16 autocast changes the network's arithmetic, but the output distribution is computed in float32 and is normalised, so the reported perplexities are exact for the model that was trained.
* Dev early stopping uses a 3,000-sentence dev sample to keep evaluation cheap; the full dev split is scored only with `--final-splits dev test`.
* The FFNN pads the history with `<s>` at the start of a sentence; the n-gram LMs use a shorter history instead. Both see only the current sentence.
