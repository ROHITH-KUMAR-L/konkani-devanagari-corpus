# Konkani corpus: data and models for the team

The data is shared as two zips in the team's Google Drive folder ("Konkani NLP project data"). It is not on GitHub: seven files are over GitHub's 100 MB limit, and the newspaper and book text is copyrighted. **Do not upload or share the zips outside the team.**

| Zip | Size | Contains | Who needs it |
|---|---|---|---|
| `konkani_corpus_processed.zip` | 417 MB | Clean corpus, sentences, train/dev/test splits, report, data dictionary, this guide | Everyone |
| `konkani_models.zip` | 789 MB | Trained models: SentencePiece tokenisers, word vectors (word2vec, FastText, GloVe), neural LMs (FFNN, LSTM, Transformer; GPU-trained LSTM and Transformer in `data/models/extended`) | Anyone who runs the demo or uses the models without retraining (about an hour) |

Snapshot: 30 Nov 2026 (scale-up rerun), **15.35M clean tokens**, 21,697 documents, 5 domains (news 58.9%, web/Wikipedia/Sangraha/FineWeb-2/IndicMonoDoc 38.5%, literature 1.5%, culture 1.0%, education 0.03%). Splits: train 12.39M, dev 1.41M, test 1.30M tokens. All text is UTF-8, Unicode NFC, LF line endings.

## 1. Set up

```bash
git clone https://github.com/ROHITH-KUMAR-L/konkani-devanagari-corpus.git
cd konkani-devanagari-corpus
unzip ~/Downloads/konkani_corpus_processed.zip      # answer "A" (all) if asked to overwrite
unzip ~/Downloads/konkani_models.zip                # optional
```

Unzip **inside the repo folder**. Afterwards these folders must exist: `data/processed/`, `data/splits/` and (with the models zip) `data/models/`.

* **Windows (Extract All):** set the destination to the `konkani-devanagari-corpus` folder itself. Do not let Windows create a new folder named after the zip.
* The corpus zip also contains `results/split_summary.json`, `metadata/data_dictionary.md` and `docs/report.md`, which are the same as in git; overwriting them is fine.
* Code changes: just `git pull`. The zips only need to be downloaded again when a new data version is announced.
* Delete any older copy of both zips and of `data/processed/`, `data/splits/` and `data/models/` before unzipping the 30 Nov / 1 Dec versions.

## 2. Which file to use

| You want to | Use |
|---|---|
| Train or evaluate any model (LMs, embeddings, tokenisers) | `data/splits/train.txt`, `dev.txt`, `test.txt`: one sentence per line, split by document (80/10/10, seed 2026), so no document is in two splits |
| Train on a less news-heavy mix | `data/splits/balanced/{train,dev,test}.txt` (no domain above 60% of tokens) |
| Know which document each split sentence came from | `data/splits/split_manifest.csv` |
| Read the whole clean corpus | `data/processed/combined/konkani_devanagari_clean.txt` (one paragraph per line) |
| Sentences with document id | `data/processed/combined/sentences.tsv` (`doc_id`, `sent_id`, `n_tokens`, `sentence`) |
| Whole documents | `data/processed/combined/documents.jsonl` (`{"doc_id", "category", "text"}`) |
| One domain only | `data/processed/by_category/<category>/corpus_clean.txt` or `sentences.tsv` (01, 02, 03, 04, 06) |

Every column and file is described in `metadata/data_dictionary.md`. The numbers and cleaning steps are in `docs/report.md`.

Always report test results on `test.txt`. Tune on `dev.txt` only.

## 3. Python environments

One environment for everything (Phase 1 pipeline, Phase 2/3, demo). `uv` (`pip install uv`) is fastest; plain `python3.12 -m venv` + `pip install -r requirements.txt` works too.

```bash
# Python 3.12 (gensim does not build on 3.14)
uv venv -p 3.12 .venv-phase2
uv pip install -p .venv-phase2 -r requirements.txt   # CPU torch, gensim, NER, translation
```

Windows: `py -3.12 -m venv .venv-phase2`, then `.venv-phase2\Scripts\pip install -r requirements.txt` (or the `uv` lines above). `IndicTransToolkit` has no Windows wheel and needs Microsoft C++ Build Tools to compile, so `requirements.txt` skips it on Windows; only the demo's translation buttons are affected. macOS is not supported. The `.sh` scripts need bash (Git Bash on Windows).

To run the Phase 1 pipeline with it: `PYTHON=.venv-phase2/bin/python bash scripts/run_phase1.sh`.

On Windows replace `.venv-phase2/bin/python` with `.venv-phase2\Scripts\python` in the commands below.

## 4. Run the live demo

Needs the models zip and `.venv-phase2`:

```bash
.venv-phase2/bin/python scripts/demo/app.py --warm      # then open http://127.0.0.1:8050
```

Tabs: Overview, Language check, Sentences, Corpus search, Tokenisers, Autocomplete, Similar words, Generate (LSTM), Names (NER), plus an on-screen Konkani keyboard. Use `--port 8060` if port 8050 is busy.

**English translation (optional).** The "Translate to English" buttons use AI4Bharat's IndicTrans2, an outside pretrained model:

1. `transformers` and `IndicTransToolkit` are already in `requirements.txt` (on Windows, `IndicTransToolkit` must be installed by hand with C++ Build Tools: `pip install IndicTransToolkit==1.1.1`).
2. Create a Hugging Face account and click **Agree** on https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M (the model is gated).
3. Create a Read token at https://huggingface.co/settings/tokens and run `.venv-phase2/bin/hf auth login`.

The first translation downloads about 1 GB. Every other tab works without this.

## 5. Re-train instead of using the models zip

```bash
bash scripts/run_phase2_lm.sh            # tokenisers + n-gram LMs      (~3 min)
bash scripts/run_phase2_embeddings.sh    # word2vec / FastText / GloVe   (~25 min)
bash scripts/run_phase3_lm.sh            # neural LMs, CPU torch          (~25 min)
```

Results go to `results/phase2/` and `results/phase3/`. Write-ups: `docs/phase2_lm.md`, `docs/phase2_embeddings.md`, `docs/phase3_neural_lm.md`, `docs/phase3_ner.md`.

## 6. What the team still has to check

These were labelled by Claude (an AI) and reviewed by a second AI pass, not yet by a person. Spot-check them before quoting their numbers:

- `data/eval/segmentation_gold.txt`, `segmentation_gold_heldout.txt`: sentence boundaries (review notes in `data/eval/review/`)
- `data/eval/language_audit_sample.tsv`: Konkani / not Konkani
- `data/eval/word_similarity.tsv`, `analogies.tsv`: embedding test sets
- `data/eval/ner/silver_spans.txt`: 300 NER sentences (rules in `docs/ner_guidelines.md`)
- `data/eval/ocr_gold/epaper/`: newspaper OCR reference text

## 7. Version

Final Phase 1 corpus: all 573 Bhaangarbhuin issues (2 Apr 2025 – 20 Nov 2026; later issues are behind a paywall). It matches git tag `corpus-v1.0`. To rebuild it from the committed OCR text: `bash scripts/run_phase1.sh`. Phase 2 and 3 results in `docs/` and `results/` were produced on these same splits.
