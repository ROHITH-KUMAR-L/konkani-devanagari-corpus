# Scale-up plan (drafted 2026-11-30)

**Status (1 Dec):** items 1 and 2 (Sangraha, FineWeb-2, IndicMonoDoc) done, including the extended neural LM run (Kaggle GPU: Transformer 806 vs KN 5-gram 894 per-word perplexity); tooling for 3 and 4 is in place. Waiting on people: IndicCorp v2 access request, gold annotation. Details: [progress_log.md](progress_log.md#scale-up-round-in-progress-30-nov-2026).

Four workstreams. Order: **1 → 2 → 3 ∥ 4** (3 and 4 can run in parallel once 1 is done). Numbers marked *est.* are estimates, not measurements.

## 1. Rerun the pipeline with the review fixes (≈2.5 h, one machine)

Why: dedup key fix, danda fix and Latin-quote fix change the corpus (≈10,505,770 → ≈10,521,681 tokens). Also 3,568 sentences appear in both train and test.

Cross-split dedup rule (measured on current splits), applied in `scripts/make_splits.py`, removing from dev/test only, never train:

| Rule | Dev removed | Test removed |
|---|---|---|
| A: any exact match with train | 5,393 sents, 1.3% tokens | 6,145 sents, 1.8% tokens |
| **B: exact match, ≥ 8 words** (chosen) | 334 sents, 0.4% | 608 sents, 0.7% |

Rule B removes boilerplate a model could memorise but keeps short natural repeats ("होय", headings). Record dropped counts in `split_summary.json` and `split_manifest.csv`.

Steps:
1. Backup (~3.5 GB, 28 GB free): `mkdir ../backup_nov22 && mv ../konkani_*.zip ../backup_nov22/ && cp -a results data/models data/splits docs/report.md ../backup_nov22/`; tag the current commit.
2. `bash scripts/run_phase1.sh` (~2 min; includes splits + report).
3. `bash scripts/run_phase2_lm.sh` (~3 min) then `bash scripts/run_phase2_embeddings.sh` (~23 min).
4. `bash scripts/run_phase3_lm.sh` (~22 min) on an idle machine (time-budgeted training is sensitive to CPU load); extended runs per `docs/phase3_neural_lm.md` §3.2 (~62 min).
5. `python scripts/phase3/ner_baselines.py`, delete demo caches (`data/models/demo_ngram.npz`, `demo_piece_counts.npy`), rebuild both zips (zip block of `rebuild_all.sh`).
6. Refresh numbers: README tracker, `docs/progress_log.md`, `phase2_lm.md`, `phase2_embeddings.md`, `phase3_neural_lm.md`, `phase3_ner.md`, `TEAM_README.md` (zip sizes), `metadata/data_dictionary.md`. Report old vs new in one table.

Risk: NER pool sentences reference old doc lines; re-check pool overlap with train afterwards.

## 2. More Konkani text (realistic gain ≈ 2–8M tokens, *est.*)

| Priority | Source | Notes |
|---|---|---|
| 1 | AI4Bharat Sangraha `verified/gom` | 14,491 docs, 32 MB parquet, CC-BY-4.0, not gated |
| 1 | AI4Bharat IndicCorp v2 `gom_Deva` | gated (request access); likely largest; news crawl, may overlap Bhaangarbhuin |
| 2 | IITB-IndicMonoDoc `gom`, FineWeb-2 `gom_Deva` | sizes unverified |
| 2 | dip.goa.gov.in Konkani press releases | crawl; check robots/terms first; mostly new text |
| 3 | MADLAD-400 `gom` (1.4M tokens), CulturaX `gom` (721 docs) | small, Common Crawl overlap; use for dedup checks |
| — | Rohan's 4 missing files (`origin/main_2` sources.csv) | ask Rohan |

Every new source goes through the same pipeline: language check (Marathi/Hindi filter), near-dup check against the existing corpus, then new documents get assigned to splits **without moving existing test documents**. 25–50M tokens is unlikely from public sources alone.

## 3. Gold NER annotation (≈ 1 week, 4 people)

- 800 sentences: 600 train / 100 dev / 100 test, drawn split-aware from `data/splits` (new `scripts/phase3/ner_gold_sample.py`). Freeze test first.
- Fix existing leakage: the current pool has 218 test-doc sentences; don't use them for training or pretraining.
- Tool: Label Studio (CoNLL import/export). Pre-annotate with silver + gazetteer + CRF tags; follow `docs/ner_guidelines.md`.
- Agreement: 100 shared sentences labelled by all 4 → Cohen's κ (target ≥ 0.7) and span F1 (`ner_agreement.py`); adjudicate; rest single-annotated. Part of the shared set without pre-annotation, to measure bias.
- Effort *est.*: ≈ 6–7 h per person + 1 h calibration.

## 4. Pretrained transformer for NER (free Colab/Kaggle GPU)

Tokenizers measured on 2,000 test sentences (21,137 words):

| Model | Pieces/word | Words > 4 pieces | UNK | Konkani in pretraining |
|---|---|---|---|---|
| **IndicBERTv2-MLM-only** | **1.69** | 0.61% | 0% | likely yes (IndicCorp v2), unverified |
| MuRIL | 2.03 | 1.82% | 0% | no (has Marathi, Hindi) |
| XLM-R base | 2.41 | 4.40% | 0% | no |

- Primary IndicBERTv2, fallback MuRIL, XLM-R as extra baseline. Seq len 128 covers > 99.7% of sentences.
- Fine-tune: token classification, first-subword labels, lr 3e-5–5e-5, 10–20 epochs, batch 16, seqeval micro F1; fixed 100-sentence test + 5-fold CV × 3 seeds. ≈ 5–10 GPU-min per run.
- Optional DAPT (continued MLM) on `train.txt` only: ≈ 110k × 128-token sequences, ≈ 1–1.5 h on a T4 *est.*; checkpoint every 1,000 steps. Expected +1–4 F1 *est.*
- Expected F1 0.60–0.75 *est.* vs CRF 0.38–0.49.
- Copyright: corpus and DAPT checkpoints stay private (Drive / private Kaggle dataset), never on the public HF Hub.
- Deliverables: `scripts/phase3/ner_transformer.py`, `scripts/phase3/dapt_mlm.py`, `notebooks/phase3_ner_colab.ipynb`, `results/phase3/ner_transformer_scores.csv`, `ner_kappa.csv`, update `docs/phase3_ner.md`.

## Who does what (suggested)

| Item | Owner | Needs |
|---|---|---|
| 1. Rerun | one person, one evening | quiet machine |
| 2. Sources | one person | HF account (IndicCorp access request) |
| 3. Annotation | all four | Label Studio, guidelines meeting |
| 4. Transformer | one person | Colab/Kaggle, gold data from 3 |
