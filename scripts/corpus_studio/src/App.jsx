import React, { useEffect, useState } from "react";

const SAMPLE = "हांव आयज घरा आसां आनी म्हाका बरें दिसता.\n\nएक दीस पावस पडलो, पूण मागीर दिस उजवाडलो.";
const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path, base = API_BASE) {
  return `${base.replace(/\/$/, "")}${path}`;
}

async function post(path, body) {
  const response = await fetch(apiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function saveFile(name, content, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.readAsDataURL(file);
  });
}

const CHECKS = [
  ["ocr", "OCR"],
  ["corpus_statistics", "Corpus frequencies"],
  ["tokenizers", "Subword models"],
  ["fasttext", "FastText"]
];

export default function App() {
  const [text, setText] = useState("");
  const [filename, setFilename] = useState("Pasted text");
  const [pdfBase64, setPdfBase64] = useState("");
  const [imageBase64, setImageBase64] = useState("");
  const [prepared, setPrepared] = useState(null);
  const [selected, setSelected] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [word, setWord] = useState("");
  const [wordResult, setWordResult] = useState(null);
  const [capabilities, setCapabilities] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(apiUrl("/api/status")).then(r => r.json()).then(setCapabilities).catch(() => setCapabilities({}));
  }, []);

  async function handleFile(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    setPrepared(null);
    setAnalysis(null);
    setWordResult(null);
    setFilename(file.name);
    if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
      try {
        setPdfBase64(await fileToBase64(file));
        setImageBase64("");
        setText("");
      } catch (e) {
        setError(e.message);
      }
    } else if (["image/png", "image/jpeg", "image/tiff", "image/webp"].includes(file.type) || /\.(png|jpe?g|tiff?|webp)$/i.test(file.name)) {
      try {
        setImageBase64(await fileToBase64(file));
        setPdfBase64("");
        setText("");
      } catch (e) {
        setError(e.message);
      }
    } else if (file.type === "text/plain" || file.name.toLowerCase().endsWith(".txt")) {
      setPdfBase64("");
      setImageBase64("");
      setText(await file.text());
    } else {
      setError("Choose a .txt, PDF, PNG, JPEG, TIFF, or WEBP file.");
      event.target.value = "";
    }
  }

  async function prepare() {
    setBusy("prepare");
    setError("");
    setAnalysis(null);
    setWordResult(null);
    try {
      const body = pdfBase64 ? { pdf_base64: pdfBase64, filename }
        : imageBase64 ? { image_base64: imageBase64, filename }
          : { text, filename };
      const result = await post("/api/prepare", body);
      setPrepared(result);
      setSelected(result.paragraphs.filter(p => p.include).map(p => p.id));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  function toggleParagraph(id) {
    setSelected(current => current.includes(id) ? current.filter(x => x !== id) : [...current, id]);
    setAnalysis(null);
  }

  async function splitSelected() {
    if (!prepared) return;
    const paragraphs = prepared.paragraphs.filter(p => selected.includes(p.id)).map(p => p.text);
    setBusy("analyze");
    setError("");
    try {
      setAnalysis(await post("/api/analyze", { paragraphs }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function inspectWord(event) {
    event.preventDefault();
    setBusy("lookup");
    setError("");
    try {
      setWordResult(await post("/api/lookup", { word }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  function downloadText() {
    if (!analysis) return;
    saveFile("konkani_sentences.txt", analysis.sentences.map(s => s.text).join("\n") + "\n", "text/plain;charset=utf-8");
  }

  function downloadTsv() {
    if (!analysis) return;
    const rows = ["doc_id\tsent_id\tn_tokens\tsentence", ...analysis.sentences.map(s =>
      ["studio_upload", s.sent_id, s.tokens, s.text.replace(/[\t\r\n]/g, " ")].join("\t"))];
    saveFile("konkani_sentences.tsv", rows.join("\n") + "\n", "text/tab-separated-values;charset=utf-8");
  }

  return <div className="studio-app">
    <header className="studio-header">
      <a className="studio-brand" href="#top" aria-label="Konkani Corpus Studio home">
        <span className="studio-mark" lang="kok">कों</span>
        <span><strong>Konkani Corpus Studio</strong><small>Prepare text · inspect language · export data</small></span>
      </a>
      <span className="privacy-note"><span className="privacy-dot" /> Files are processed in memory, not saved</span>
    </header>

    <main id="top" className="studio-main">
      <div className="studio-title-row">
        <div>
          <p className="eyebrow">Text preparation</p>
          <h1>From source text to usable Konkani</h1>
          <p className="studio-lead">Extract, review, split, and export Devanagari text in one place. Suggestions stay visible until you choose what to keep.</p>
        </div>
        <span className="local-badge">Local-first tool</span>
      </div>

      <nav className="workflow" aria-label="Preparation workflow">
        {["Import", "Review", "Sentences", "Export"].map((step, i) => <div className={`workflow-step ${i === 0 || (i === 1 && prepared) || (i === 2 && analysis) || (i === 3 && analysis) ? "active" : ""}`} key={step}>
          <span>{String(i + 1).padStart(2, "0")}</span>{step}
        </div>)}
      </nav>

      <section className="studio-section source-section" aria-labelledby="source-title">
        <div className="section-heading">
          <div><p className="section-index">01 / Import</p><h2 id="source-title">Bring in a text source</h2></div>
            <button type="button" className="text-action" onClick={() => { setText(SAMPLE); setFilename("Sample Konkani text"); setPdfBase64(""); setImageBase64(""); setPrepared(null); setAnalysis(null); }}>Load sample</button>
        </div>
        <div className="source-grid">
          <label className="upload-zone">
            <span className="upload-glyph" aria-hidden="true">↑</span>
            <strong>Choose .txt, PDF, or image</strong>
            <span>PDF text layers are extracted; scanned pages and images use Tesseract mar+hin OCR.</span>
            <input type="file" accept=".txt,.pdf,.png,.jpg,.jpeg,.tif,.tiff,.webp,text/plain,application/pdf,image/png,image/jpeg,image/tiff,image/webp" onChange={handleFile} />
          </label>
          <label className="studio-field">
            <span>{filename === "Pasted text" ? "Or paste text" : `Text from ${filename}`}</span>
            <textarea className="studio-textarea deva" value={text} onChange={e => { setText(e.target.value); setPdfBase64(""); setImageBase64(""); setFilename("Pasted text"); }} placeholder="पेस्ट करा वा फायल निवडात…" spellCheck="false" />
          </label>
        </div>
        <div className="section-actions">
          <span className="limit-note">Text limit 300,000 characters · PDFs up to 12 pages / 12 MB · images up to 12 MB</span>
          <button className="primary-button" type="button" onClick={prepare} disabled={busy === "prepare" || (!text.trim() && !pdfBase64 && !imageBase64)}>
            {busy === "prepare" ? "Preparing…" : "Prepare text"}
          </button>
        </div>
        {prepared && <div className="source-summary" role="status">
          <strong>{prepared.source}</strong>
          <span>{prepared.summary.paragraphs_ready} paragraphs ready</span>
          <span>{prepared.summary.junk_lines_removed} junk lines and {prepared.summary.short_paragraphs_removed} short paragraphs removed by the cleaning rules</span>
          {prepared.pages?.length > 0 && <span>{prepared.pages.filter(p => p.method.includes("OCR")).length} pages OCR’d · {prepared.pages.filter(p => p.method.includes("text layer")).length} text layers</span>}
        </div>}
        {prepared?.original_text && <details className="original-preview">
          <summary>Inspect original extracted text before cleaning</summary>
          <pre className="deva">{prepared.original_text}</pre>
          <button type="button" className="text-action" onClick={() => saveFile("konkani_original_extraction.txt", prepared.original_text, "text/plain;charset=utf-8")}>Download original extraction</button>
        </details>}
      </section>

      {prepared && <section className="studio-section review-section" aria-labelledby="review-title">
        <div className="section-heading">
          <div><p className="section-index">02 / Review</p><h2 id="review-title">Choose the paragraphs to keep</h2></div>
          <span className="selection-count">{selected.length} of {prepared.paragraphs.length} selected</span>
        </div>
        <p className="section-intro">Language checks use marker-word rules, not a trained classifier. “Uncertain” means no clear marker was found. Review every flag; nothing is removed from this list without your choice.</p>
        <div className="review-list">
          {prepared.paragraphs.map(p => <article className={`review-row ${p.include ? "is-included" : ""}`} key={p.id}>
            <label className="review-check"><input type="checkbox" checked={selected.includes(p.id)} onChange={() => toggleParagraph(p.id)} aria-label={`Include paragraph ${p.id}`} /><span /></label>
            <div className="review-content">
              <div className="review-meta"><strong>{p.label}</strong><span>{p.tokens} tokens</span><span>{p.invalid_words} malformed words</span></div>
              <p className="deva review-text">{p.text}</p>
              <p className="review-markers">Konkani {p.markers.konkani} · Marathi {p.markers.marathi} · Hindi {p.markers.hindi}{p.reason ? ` · Flag: ${p.reason}` : ""}</p>
            </div>
          </article>)}
        </div>
        <div className="section-actions">
          <span className="limit-note">Only checked paragraphs continue to sentence splitting.</span>
          <button className="primary-button" type="button" onClick={splitSelected} disabled={!selected.length || busy === "analyze"}>
            {busy === "analyze" ? "Splitting…" : "Split selected text"}
          </button>
        </div>
      </section>}

      {analysis && <section className="studio-section sentence-section" aria-labelledby="sentences-title">
        <div className="section-heading">
          <div><p className="section-index">03 / Sentences</p><h2 id="sentences-title">Review sentence boundaries</h2></div>
          <div className="sentence-stats"><strong>{analysis.sentence_count}</strong><span>sentences</span><strong>{analysis.token_count.toLocaleString()}</strong><span>tokens</span></div>
        </div>
        <div className="sentence-list">
          {analysis.sentences.map(s => <article className="sentence-row" key={s.sent_id}>
            <span className="sentence-number">{String(s.sent_id).padStart(3, "0")}</span>
            <div><p className="deva sentence-text">{s.text}</p><div className="sentence-pieces" aria-label="First words split into aksharas">
              {s.aksharas.map(item => <span className="akshara-word" key={`${s.sent_id}-${item.word}`}><b className="deva">{item.word}</b><small className="deva">{item.parts.join(" · ")}</small></span>)}
            </div></div>
            <span className="token-count">{s.tokens} tok</span>
          </article>)}
        </div>
      </section>}

      {analysis && <section className="studio-section explore-section" aria-labelledby="explore-title">
        <div className="section-heading"><div><p className="section-index">04 / Explore</p><h2 id="explore-title">Inspect one word</h2></div></div>
        <form className="lookup-form" onSubmit={inspectWord}>
          <label className="studio-field"><span>Word from the text</span><input className="studio-input deva" value={word} onChange={e => setWord(e.target.value)} placeholder="उदा. आनी" /></label>
          <button className="secondary-button" type="submit" disabled={!word.trim() || busy === "lookup"}>{busy === "lookup" ? "Looking up…" : "Inspect word"}</button>
        </form>
        {wordResult && <div className="word-result">
          <div className="word-result-title"><strong className="deva">{wordResult.word}</strong>{wordResult.frequency && <span>Rank {wordResult.frequency.rank.toLocaleString()} · {wordResult.frequency.count.toLocaleString()} corpus occurrences</span>}</div>
          <div className="lookup-columns">
            {Object.entries(wordResult.pieces).map(([name, pieces]) => <div key={name}><h3>{name.replace("spm_", "").replaceAll("_", " ")}</h3><div className="piece-list deva">{pieces.map((piece, i) => <span key={`${piece}-${i}`}>{piece}</span>)}</div></div>)}
            <div><h3>FastText neighbours</h3><div className="neighbour-list">{wordResult.neighbours.length ? wordResult.neighbours.map(n => <span key={n.word}><b className="deva">{n.word}</b><small>{n.similarity}</small></span>) : <p className="limit-note">No vector neighbours available for this spelling.</p>}</div></div>
          </div>
        </div>}
      </section>}

      {analysis && <section className="studio-section export-section" aria-labelledby="export-title">
        <div className="section-heading"><div><p className="section-index">05 / Export</p><h2 id="export-title">Take the prepared text with you</h2></div></div>
        <div className="export-actions">
          <button className="secondary-button" type="button" onClick={downloadText}>Download sentences .txt</button>
          <button className="secondary-button" type="button" onClick={downloadTsv}>Download sentence table .tsv</button>
        </div>
      </section>}

      {error && <p className="studio-error" role="alert">{error}</p>}

      <footer className="studio-footer">
        <div className="capabilities" aria-label="Available local resources">{CHECKS.map(([key, label]) => <span className={capabilities?.[key] ? "available" : "unavailable"} key={key}><i />{label}</span>)}</div>
        <p>OCR and language flags are suggestions. Verify the text before using it as a final corpus.</p>
      </footer>
    </main>
  </div>;
}