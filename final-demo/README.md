# Corpus Studio Demo Inputs

These are short, original demonstration inputs, not excerpts from the copyrighted corpus.

- `konkani_sample.txt`: paste or upload as text.
- `konkani_scan.png`, `konkani_photo.jpg`, and `konkani_large_text.png`: direct image OCR inputs, including large type.
- `konkani_scan.pdf` and `konkani_large.pdf`: one-page and two-page image-only PDFs for OCR.
- `konkani_text_layer.pdf`: selectable-text PDF for the text-layer path.

Run the generator if the scan files are missing or need to be recreated:

```bash
./.venv-phase2/bin/python final-demo/create_samples.py
```

Start the standalone app from the repository root:

```bash
./.venv-phase2/bin/python scripts/corpus_studio/server.py --host 127.0.0.1 --port 8060
```

Open `http://127.0.0.1:8060`, then load each input file. Uploads are processed in memory and are not saved by the app.