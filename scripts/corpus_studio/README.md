# Konkani Corpus Studio

The app for the final presentation. It takes Konkani text from a `.txt` file, a PDF or a scanned page and walks it through the project pipeline:

1. **Import**: paste text, or upload `.txt`, PDF, PNG, JPEG, TIFF or WEBP. PDF text layers are read directly; scans go through Tesseract (`mar+hin`).
2. **Review**: corpus cleaning rules, a marker-word language check (Konkani / Marathi / Hindi) and an OCR spelling proofreader with click-to-fix suggestions.
3. **Sentences**: sentence splitting, named entities (rules, CRF or BiLSTM-CRF pilot), Transformer fluency score, a comparison of the six subword tokenisers, and English translation (IndicTrans2, an outside model).
4. **Explore**: word frequency, nearest neighbours and a 2D map from FastText, Word2Vec or GloVe, analogies, corpus examples, and text generation with the Transformer or LSTM.
5. **Export**: `.txt`, `.tsv`, CoNLL and Label Studio `.json`.

It has an on-screen Konkani keyboard with next-word suggestions. Uploads are processed in memory and never written to disk.

The older demo in `scripts/demo/` is separate and unchanged; both share the same look.

## Commands

Run everything from the repository root. The Python environment is the one from the main README (`.venv-phase2`).

```bash
# 1. Install the front end and build it (Node.js 20.19 or newer)
npm --prefix scripts/corpus_studio ci
npm --prefix scripts/corpus_studio run build

# 2. Start the app, then open http://127.0.0.1:8060
./.venv-phase2/bin/python scripts/corpus_studio/server.py --port 8060

# Tests
npm --prefix scripts/corpus_studio test                    # front end (vitest)
./.venv-phase2/bin/python -m unittest tests.test_corpus_studio   # server

# Front-end development with live reload (keep the server from step 2 running)
npm --prefix scripts/corpus_studio run dev                 # http://127.0.0.1:5173, /api goes to port 8060

# Sample inputs for the presentation (already in final-demo/; this recreates them)
./.venv-phase2/bin/python final-demo/create_samples.py
```

Stop the server with `Ctrl+C`.

## What it needs

| Feature | Needs |
|---|---|
| Text, cleaning, language check, sentences, exports | nothing extra |
| OCR of scans and image PDFs | Tesseract 5 with `mar` and `hin` data (`sudo dnf install tesseract tesseract-langpack-mar tesseract-langpack-hin` on Fedora) |
| Frequencies, proofreader, corpus examples | `results/word_frequencies.csv` and the processed corpus |
| Tokenisers, embeddings, language models, NER models | `data/models/` (from `konkani_models.zip`, see the main README) |
| English translation | IndicTrans2 packages from `requirements.txt` and a Hugging Face login (`.venv-phase2/bin/hf auth login`) |

Anything missing is shown as unavailable under **Resources** in the side menu; the other steps still work.

Limits: 300,000 characters of text, 12 MB per file, 12 PDF pages, 30 megapixels per image or page.

## Hosting (optional)

The server has **no login**. Do not put it on the public internet. For a shared deployment, run it behind an authenticated HTTPS proxy.

```bash
docker build -f scripts/corpus_studio/Dockerfile -t konkani-corpus-studio .
docker run --rm -p 8080:8080 -v /secure/path/konkani-assets:/srv/konkani-data:ro konkani-corpus-studio
```

Mount the private assets (`results/word_frequencies.csv`, `data/models/...`) read-only; never copy the copyrighted corpus into the image.

To host only the front end on Vercel, set the project root to `scripts/corpus_studio` (`vercel.json` builds `dist/`), set `VITE_API_BASE_URL` to the backend's HTTPS origin, and set `CORPUS_STUDIO_ALLOWED_ORIGINS` on the backend to the Vercel site origin. CORS is not authentication; keep both behind access control.
