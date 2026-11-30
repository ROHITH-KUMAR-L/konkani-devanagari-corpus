# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Course evaluators and researchers inspect the Konkani corpus, its methods, and the working NLP demos. Team members use the versioned data, pipeline, reports, and models to extend and verify the research.

## Product Purpose

Build and document a reproducible plain-text corpus of Konkani written in Devanagari, then use it for corpus analysis, tokenisers, language models, embeddings, and named-entity research. The local demo lets visitors explore the corpus and test the project's actual tools while seeing their limitations. Success is a traceable corpus, credible evaluation, and inspectable results rather than a production language service.

## Positioning

The tools are grounded in the project's collected and cleaned Konkani text, with source provenance, measured corpus quality, reproducible processing, and model caveats available alongside interactive examples. Devanagari alone cannot distinguish Konkani from Marathi or Hindi, so language filtering uses textual evidence rather than script identification alone.

## Operating Context

The research runs through collection, OCR, cleaning, language filtering, deduplication, document-level train/dev/test splits, analysis, training, and evaluation. Evaluators read the reports and can inspect or rerun scripts. The demo is served locally by a Python HTTP server, with a bundled React interface and JSON `/api/*` endpoints. Some models and source data must be available locally; optional English translation relies on an outside pretrained AI4Bharat model and additional access.

## Capabilities and Constraints

- The demo exposes eight tools: language check, sentence segmentation, corpus search, tokeniser comparison, autocomplete, similar words/analogies, text generation, and baseline named-entity recognition. English translation is an optional supporting feature.
- The corpus covers Devanagari-script Konkani, not Romi or other Konkani scripts. Its processed data and fixed splits are shared with the team outside the public repository; copyrighted source text is not for public redistribution.
- Preserve the existing API contracts and working tools when changing the interface. Language-check labels must not imply that a UI relabel fixes underlying classifier errors; show the diagnostic evidence and limitations.
- Keep claims about model quality, corpus statistics, and source coverage tied to current reports and results. The rule-based language filter, small generation model, and gazetteer/rules NER baseline are research tools, not production-grade services.

## Brand Commitments

The project name is “Konkani (Devanagari) Text Corpus.” Use accurate, measured, source-aware language. Avoid invented performance claims, testimonials, or implications that external translation models were trained by this project.

## Evidence on Hand

- `README.md`, `PRD.md`, and `docs/report.md` document the corpus, pipeline, status, requirements, and measured results.
- `docs/phase2_lm.md`, `docs/phase2_embeddings.md`, `docs/phase3_neural_lm.md`, and `docs/phase3_ner.md` cover the model experiments and their limits.
- `scripts/demo/app.py` and `scripts/demo/src/App.jsx` implement the local demo and its eight tools.
- The current README reports 10.51 million clean tokens, 613 documents across five domains, and 573 e-paper issues. Recheck generated reports before repeating numbers in new copy.

## Product Principles

1. Let visitors inspect real language data and working research tools, not a simulated product.
2. Show provenance, evaluation, and uncertainty wherever a result could be mistaken for a definitive judgment.
3. Preserve reproducibility and document-level traceability from sources through models.
4. Keep the local experience usable without a frontend CDN or separate runtime server.
