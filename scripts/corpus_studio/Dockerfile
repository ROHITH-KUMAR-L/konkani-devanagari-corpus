FROM node:22-bookworm AS web-build
WORKDIR /workspace/scripts/corpus_studio
COPY scripts/corpus_studio/package.json scripts/corpus_studio/package-lock.json ./
RUN npm ci
COPY scripts/corpus_studio/index.html ./index.html
COPY scripts/corpus_studio/vite.config.js ./vite.config.js
COPY scripts/corpus_studio/src ./src
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080 \
    CORPUS_STUDIO_ASSET_ROOT=/srv/konkani-data
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-hin tesseract-ocr-mar \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY scripts/corpus_studio/requirements.txt ./scripts/corpus_studio/requirements.txt
RUN pip install --no-cache-dir -r scripts/corpus_studio/requirements.txt
COPY scripts/corpus_studio/server.py scripts/corpus_studio/nlp_features.py ./scripts/corpus_studio/
COPY scripts/corpus_utils.py scripts/clean_text.py scripts/validate_konkani.py \
     scripts/segment_sentences.py ./scripts/
COPY scripts/phase2 ./scripts/phase2
COPY scripts/phase3 ./scripts/phase3
COPY --from=web-build /workspace/scripts/corpus_studio/dist ./scripts/corpus_studio/dist
EXPOSE 8080
CMD ["python", "scripts/corpus_studio/server.py"]