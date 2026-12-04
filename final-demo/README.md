# Corpus Studio Demo Inputs

These are multi-paragraph, original demonstration documents (not excerpts from the copyrighted corpus) designed to test every path in Konkani Corpus Studio:

- `konkani_sample.txt`: 8-paragraph Konkani text file including one Marathi comparison paragraph and one copyright/page-number line to exercise cleaning and language-flag review.
- `konkani_scan.png` and `konkani_photo.jpg`: full-page multi-paragraph Konkani scans for direct image OCR.
- `konkani_large_text.png`: dense multi-section Konkani document image (`2200×3200`).
- `konkani_scan.pdf`: 3-page image-only PDF for multi-page OCR.
- `konkani_large.pdf`: 6-page multi-section image-only PDF for larger OCR runs.
- `konkani_text_layer.pdf`: 4-page selectable-text PDF exercising the direct PDF text-layer path.

Run the generator if the scan files are missing or need to be recreated:

```bash
./.venv-phase2/bin/python final-demo/create_samples.py
```

On Linux, sample generation needs a Devanagari font. The generator checks common Noto and Lohit font locations, including `/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf`.

Build the app frontend once from the repository root:

```bash
npm --prefix scripts/corpus_studio install
npm --prefix scripts/corpus_studio run build
```

Then start the standalone app:

```bash
./.venv-phase2/bin/python scripts/corpus_studio/server.py --host 127.0.0.1 --port 8060
```

Open `http://127.0.0.1:8060`, then load each input file. Uploads are processed in memory and are not saved by the app.
