# Sample inputs for Konkani Corpus Studio

These are multi-paragraph, original demonstration documents (not excerpts from the copyrighted corpus) that exercise every input path of Konkani Corpus Studio:

- `konkani_sample.txt`: 8-paragraph Konkani text file including one Marathi comparison paragraph and one copyright/page-number line to exercise cleaning and language-flag review.
- `konkani_scan.png` and `konkani_photo.jpg`: full-page multi-paragraph Konkani scans for direct image OCR.
- `konkani_large_text.png`: dense multi-section Konkani document image (`2200×3200`).
- `konkani_scan.pdf`: 3-page image-only PDF for multi-page OCR.
- `konkani_large.pdf`: 6-page multi-section image-only PDF for larger OCR runs.
- `konkani_text_layer.pdf`: 4-page selectable-text PDF exercising the direct PDF text-layer path.

To recreate them:

```bash
./.venv-phase2/bin/python final-demo/create_samples.py
```

On Linux, the generator needs a Devanagari font. It checks common Noto and Lohit locations, including `/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf`.

To use them, start Konkani Corpus Studio (commands in [scripts/corpus_studio/README.md](../scripts/corpus_studio/README.md)), open `http://127.0.0.1:8060`, go to **Workspace → Import** and upload a file. A suggested order for the presentation: `konkani_sample.txt` (cleaning and the Marathi flag), `konkani_text_layer.pdf` (direct PDF text), then `konkani_scan.png` (OCR and the proofreader).
