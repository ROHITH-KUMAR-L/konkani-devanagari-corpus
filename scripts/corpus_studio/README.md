# Konkani Corpus Studio

A standalone, local-first app for importing Konkani `.txt`, PDF, PNG, JPEG, TIFF, and WEBP files; reviewing cleaning and language flags; splitting sentences; inspecting model resources; and exporting `.txt`/`.tsv`.

The original experiment demo under `scripts/demo/` is unchanged. This app reuses its design language and project processing code, but has its own frontend, API, and build.

## Run locally

From the repository root:

```bash
npm --prefix scripts/corpus_studio install
npm --prefix scripts/corpus_studio run build
./.venv-phase2/bin/python scripts/corpus_studio/server.py --host 127.0.0.1 --port 8060
```

Open `http://127.0.0.1:8060`. For frontend development, run the API in one terminal and `npm --prefix scripts/corpus_studio run dev` in another; Vite proxies `/api` to port 8060.

PDF/image OCR uses Tesseract 5 with `mar` and `hin` language data. Text-layer PDFs and `.txt` files work without OCR. Uploads are processed in memory and are not written to disk. Limits: 12 MB per file, 12 PDF pages, and 30 megapixels per image/page; OCR has a timeout.

## Hosting

Build the container from the repository root:

```bash
docker build -f scripts/corpus_studio/Dockerfile -t konkani-corpus-studio .
docker run --rm -p 8080:8080 \
  -v /secure/path/konkani-assets:/srv/konkani-data:ro \
  konkani-corpus-studio
```

The mounted private asset directory may contain `results/word_frequencies.csv` and `data/models/{ft25.kv,spm_bpe_32000.model,spm_unigram_16000.model}`. Without these files, text preparation and exports still work; word frequency, FastText neighbours, or tokenizer results show as unavailable. Do not copy copyrighted corpus text into the image.

The server has **no login**. For remote hosting, put it behind an authenticated private reverse proxy, enforce HTTPS, and set upload/request limits there too. Do not expose it directly to the public internet. Keep the mounted corpus/model assets private and read-only.

## Deploy the website on Vercel

Vercel should host the static React frontend only. OCR and corpus/model work belongs on the Docker backend because it needs native Tesseract and private runtime assets.

1. Deploy the Docker backend using the instructions above on a private container host. Give it HTTPS and mount the private asset directory read-only.
2. In Vercel, import the repository and set **Root Directory** to `scripts/corpus_studio`. The included `vercel.json` builds `dist` as a Vite static site.
3. Set Vercel environment variable `VITE_API_BASE_URL` to the backend’s HTTPS origin, for example `https://studio-api.example.com` (no trailing slash).
4. On the backend set `CORPUS_STUDIO_ALLOWED_ORIGINS` to the exact Vercel site origin, for example `https://konkani-studio.vercel.app`. Add the production custom domain too if one is used.
5. Protect both deployments with an authenticated access proxy or equivalent team access control. The app has no user accounts, and CORS is not authentication; do not expose the API directly to the public internet.

Vercel preview URLs are different origins. Add each preview origin to the backend allowlist before testing that preview, or test through the production deployment. Never commit the private asset directory or put it in the Vercel build context.

The app does not train models, persist uploads, or claim that rule-based language flags are definitive language identification.