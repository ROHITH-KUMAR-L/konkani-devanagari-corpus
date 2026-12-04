import React, { useEffect, useRef, useState } from "react";

const MAX_CLIENT_FILE_BYTES = 12 * 1024 * 1024;
const SAMPLE = [
  "गोंय हो भारताच्या अस्तंत दर्यादेगेर वसिल्लो एक सोबीत आनी हरयाळो प्रदेश आसा. हांव आयज घरा आसां आनी म्हाका गोंयच्या पावसाळ्याचो अणभव खूब बरें दिसता. जून म्हयन्यांत पावसाच्यो पयल्यो सरी पडटात तेन्ना सगळे दोंगर आनी शेतां पाचव्या रंगाची शाल पांघरतात.",
  "कोंकणी ही गोंयची राजभास आसा आनी देवनागरी लिपींत ती मुखेलपणान बरयतात. मडगांवांत 15 ऑगस्ट 2025 दिसा डॉ. प्रमोद सावंत हांणी गोंय कोंकणी अकादमीच्या कार्यावळींत भाशण केलें.",
  "आयच्या डिजिटल काळांत भारतीय भाशां खातीर भाशा तंत्रज्ञान विकसित करप खूब गरजेचें जालां. कोंकणी भाशेंत निवळ मजकूर संग्रह तयार केल्यार शब्दकोश, वाक्य विभाजन आनी यांत्रिक अणकार साधनां तयार करूं येतात.",
  "मी आज घरी आहे आणि मला मराठी व कोकणी या दोन्ही भाषांमधील फरक समजून घ्यायचा आहे. देवनागरी लिपी सारखी असल्यामुळे स्क्रिप्ट तपासणीवरून ही वाक्ये वेगळी ओळखता येत नाहीत.",
  "Copyright (c) 2026 Sample Demo Press - Page 4",
].join("\n\n");

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path, base = API_BASE) {
  return `${base.replace(/\/$/, "")}${path}`;
}

async function post(path, body) {
  const response = await fetch(apiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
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

function entitySpans(tokens) {
  const spans = [];
  for (const t of tokens) {
    const type = t.tag.replace(/^[BI]-/, "");
    const prev = spans[spans.length - 1];
    if (t.tag.startsWith("I-") && prev && prev.type === type) prev.words.push(t.t);
    else spans.push({ type: t.tag === "O" ? null : type, words: [t.t] });
  }
  return spans;
}

const DEVA = "\\u0900-\\u097F\\u200C\\u200D";
const escapeRegExp = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function highlightWord(text, word) {
  if (!word) return text;
  const re = new RegExp(`(?<![${DEVA}])${escapeRegExp(word)}(?![${DEVA}])`, "g");
  const parts = [];
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    parts.push(<mark key={m.index}>{m[0]}</mark>);
    last = m.index + m[0].length;
  }
  if (!parts.length) return text;
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function replaceWholeWord(paragraph, target, replacement) {
  const re = new RegExp(`(?<![${DEVA}])${escapeRegExp(target)}(?![${DEVA}])`, "g");
  return paragraph.replace(re, replacement);
}

const KEYBOARD_ROWS = [
  ["Vowels", "अ आ इ ई उ ऊ ऋ ए ऐ ओ औ ॲ ऑ"],
  ["Vowel signs", "ा ि ी ु ू ृ े ै ो ौ ॅ ॉ ं ँ ः ् ़"],
  ["Consonants", "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल ळ व श ष स ह क्ष ज्ञ त्र श्र ऱ्"],
  ["Numbers and punctuation", "० १ २ ३ ४ ५ ६ ७ ८ ९ । ॥ , . ? ! : “ ”"],
];

const CHECKS = [
  ["ocr", "OCR"],
  ["corpus_statistics", "Corpus frequencies"],
  ["tokenizers", "Subword models"],
  ["fasttext", "FastText"],
  ["neural_lm", "Transformer LM"],
  ["ner", "NER"],
  ["corpus_search", "Corpus search"],
];

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "how-it-works", label: "How it works" },
  { id: "workspace", label: "Workspace" },
];

// Workspace steps shown in the side menu; each one scrolls to its section.
const STEPS = [
  { id: "step-import", label: "Import" },
  { id: "step-review", label: "Review" },
  { id: "step-sentences", label: "Sentences" },
  { id: "step-explore", label: "Explore" },
  { id: "step-export", label: "Export" },
];

// Input boxes the on-screen keyboard can type into that hold a single word.
const SINGLE_WORD_FIELDS = ["word", "a", "b", "c"];

const EMBED_LABELS = {
  ft25: "FastText (2–5 chars)",
  ft: "FastText (3–6 chars)",
  sg: "Word2Vec Skip-gram",
  cbow: "Word2Vec CBOW",
  glove: "GloVe (top 30k)",
};

function initialTab() {
  const hash = (typeof window !== "undefined" ? window.location.hash : "").replace(/^#/, "");
  return TABS.some(t => t.id === hash) ? hash : "overview";
}

function SemanticMap({ points, onSelect }) {
  if (!points || points.length < 2) return null;
  const W = 520;
  const H = 330;
  const PAD = 38;
  const scaleX = x => PAD + ((x + 1) / 2) * (W - 2 * PAD);
  const scaleY = y => PAD + ((1 - y) / 2) * (H - 2 * PAD);

  return (
    <div className="semantic-map-wrap">
      <h3>2D semantic neighbourhood (PCA)</h3>
      <svg className="semantic-map" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="2D semantic map of neighbouring words">
        <line x1={PAD} y1={H / 2} x2={W - PAD} y2={H / 2} stroke="#e3e4da" strokeWidth="1" />
        <line x1={W / 2} y1={PAD} x2={W / 2} y2={H - PAD} stroke="#e3e4da" strokeWidth="1" />
        {points.map((pt, i) => {
          const cx = scaleX(pt.x);
          const cy = scaleY(pt.y);
          return (
            <g
              key={`${pt.word}-${i}`}
              className={`map-node ${pt.is_query ? "is-query" : ""}`}
              onClick={() => !pt.is_query && onSelect(pt.word)}
            >
              <circle cx={cx} cy={cy} r={pt.is_query ? 6 : 4.5} />
              <text x={cx} y={cy - 9} textAnchor="middle" className="deva">
                {pt.word}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState(initialTab);
  const [text, setText] = useState("");
  const [filename, setFilename] = useState("Pasted text");
  const [pdfBase64, setPdfBase64] = useState("");
  const [imageBase64, setImageBase64] = useState("");
  const [prepared, setPrepared] = useState(null);
  const [selected, setSelected] = useState([]);
  const [proofread, setProofread] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [nerMethod, setNerMethod] = useState("rules");
  const [showNer, setShowNer] = useState(true);
  const [nerNote, setNerNote] = useState("");
  const [translations, setTranslations] = useState(null);
  const [translationModel, setTranslationModel] = useState("");
  const [tokCompare, setTokCompare] = useState(null);
  const [word, setWord] = useState("");
  const [embedModel, setEmbedModel] = useState("ft25");
  const [wordResult, setWordResult] = useState(null);
  const [analogy, setAnalogy] = useState({ a: "भाव", b: "भयण", c: "पूत" });
  const [analogyResult, setAnalogyResult] = useState(null);
  const [genPrompt, setGenPrompt] = useState("पणजी: राज्य सरकारान");
  const [genModel, setGenModel] = useState("transformer");
  const [genTemp, setGenTemp] = useState("0.8");
  const [genResult, setGenResult] = useState(null);
  const [capabilities, setCapabilities] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [keyboardOpen, setKeyboardOpen] = useState(false);
  const [keyboardSuggestions, setKeyboardSuggestions] = useState([]);
  const [showAksharas, setShowAksharas] = useState(false);
  const [scrollTarget, setScrollTarget] = useState("");
  const fileInputRef = useRef(null);
  const activeInput = useRef(null);

  function goTab(nextTab, target = "") {
    setTab(nextTab);
    if (nextTab !== "workspace") setKeyboardOpen(false);
    if (target) {
      setScrollTarget(target);
    } else if (typeof window !== "undefined") {
      try { window.scrollTo(0, 0); } catch {}
    }
    try { window.history.replaceState(null, "", `#${nextTab}`); } catch {}
  }

  function loadSampleAndOpenWorkspace(openWorkspace = false) {
    setText(SAMPLE);
    setFilename("Sample Konkani text");
    setPdfBase64("");
    setImageBase64("");
    setPrepared(null);
    setProofread(null);
    setAnalysis(null);
    setTranslations(null);
    setTokCompare(null);
    setWordResult(null);
    setAnalogyResult(null);
    setGenResult(null);
    setError("");
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (openWorkspace) goTab("workspace");
  }

  // Scroll to a workspace section once it has rendered.
  useEffect(() => {
    if (!scrollTarget) return;
    const el = document.getElementById(scrollTarget);
    if (el) {
      el.scrollIntoView?.({ behavior: "smooth", block: "start" });
      setScrollTarget("");
    }
  }, [scrollTarget, tab, prepared, analysis]);

  useEffect(() => {
    fetch(apiUrl("/api/status")).then(r => r.json()).then(setCapabilities).catch(() => setCapabilities({}));
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      const hash = window.location.hash.replace(/^#/, "");
      if (TABS.some(t => t.id === hash)) setTab(hash);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    if (tab !== "workspace" || !keyboardOpen || !activeInput.current) return;
    const input = activeInput.current;
    const timer = setTimeout(() => {
      const prefixText = input.value.slice(0, input.selectionStart ?? input.value.length);
      post("/api/complete", { text: prefixText })
        .then(r => setKeyboardSuggestions((r.suggestions || []).slice(0, 8).filter(s => s.word !== "<NUM>")))
        .catch(() => setKeyboardSuggestions([]));
    }, 250);
    return () => clearTimeout(timer);
  }, [text, word, genPrompt, analogy, tab, keyboardOpen]);

  function insertKey(insertion, backspace = false, replaceWord = false) {
    const input = activeInput.current;
    if (!input) return;
    const key = input.dataset.field || "text";
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? start;
    let from = backspace && start === end ? Math.max(0, start - 1) : start;
    if (replaceWord) {
      const partial = input.value.slice(0, start).match(/\S+$/);
      if (partial) from = start - partial[0].length;
    }
    const inserted = insertion + (replaceWord && !SINGLE_WORD_FIELDS.includes(key) ? " " : "");
    const next = input.value.slice(0, from) + inserted + input.value.slice(end);
    if (key === "word") {
      setWord(next);
    } else if (["a", "b", "c"].includes(key)) {
      setAnalogy(v => ({ ...v, [key]: next }));
    } else if (key === "genPrompt") {
      setGenPrompt(next);
    } else {
      setText(next);
      setPdfBase64("");
      setImageBase64("");
      setFilename("Pasted text");
      setError("");
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
    requestAnimationFrame(() => {
      input.focus();
      input.setSelectionRange?.(from + inserted.length, from + inserted.length);
    });
  }

  async function handleFile(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    setPrepared(null);
    setProofread(null);
    setAnalysis(null);
    setTranslations(null);
    setTokCompare(null);
    setWordResult(null);
    if (file.size > MAX_CLIENT_FILE_BYTES) {
      setError("File must be smaller than 12 MB.");
      event.target.value = "";
      return;
    }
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
      try {
        setPdfBase64("");
        setImageBase64("");
        setText(await file.text());
      } catch {
        setError("Could not read the selected text file.");
      }
    } else {
      setError("Choose a .txt, PDF, PNG, JPEG, TIFF, or WEBP file.");
      event.target.value = "";
    }
  }

  async function prepare() {
    setBusy("prepare");
    setError("");
    setProofread(null);
    setAnalysis(null);
    setTranslations(null);
    setTokCompare(null);
    setWordResult(null);
    try {
      const body = pdfBase64 ? { pdf_base64: pdfBase64, filename }
        : imageBase64 ? { image_base64: imageBase64, filename }
          : { text, filename };
      const result = await post("/api/prepare", body);
      setPrepared(result);
      setSelected(result.paragraphs.filter(p => p.include).map(p => p.id));
      setScrollTarget("step-review");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function runProofread() {
    if (!prepared?.paragraphs?.length) return;
    setBusy("proofread");
    setError("");
    try {
      const res = await post("/api/proofread", { paragraphs: prepared.paragraphs.map(p => p.text) });
      const byId = {};
      for (const item of res.paragraphs || []) byId[item.paragraph_id] = item.issues;
      setProofread({ total_issues: res.total_issues, byId });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  function applyCorrection(paraId, wrong, fix) {
    setPrepared(prev => {
      if (!prev) return prev;
      return {
        ...prev,
        paragraphs: prev.paragraphs.map(p =>
          p.id === paraId ? { ...p, text: replaceWholeWord(p.text, wrong, fix) } : p
        ),
      };
    });
    setProofread(prev => {
      if (!prev) return prev;
      const nextIssues = (prev.byId[paraId] || []).filter(iss => iss.word !== wrong);
      const nextMap = { ...prev.byId, [paraId]: nextIssues };
      return {
        total_issues: Object.values(nextMap).reduce((sum, list) => sum + list.length, 0),
        byId: nextMap,
      };
    });
    setAnalysis(null);
  }

  function toggleParagraph(id) {
    setSelected(current => current.includes(id) ? current.filter(x => x !== id) : [...current, id]);
    setAnalysis(null);
    setTranslations(null);
    setTokCompare(null);
  }

  async function splitSelected() {
    if (!prepared) return;
    const paragraphs = prepared.paragraphs.filter(p => selected.includes(p.id)).map(p => p.text);
    setBusy("analyze");
    setError("");
    setTranslations(null);
    setTokCompare(null);
    try {
      const res = await post("/api/analyze", { paragraphs });
      setAnalysis(res);
      setNerMethod("rules");
      setNerNote("Gazetteer + Konkani rules.");
      if (res.sentences?.[0]?.text) setGenPrompt(res.sentences[0].text.split(/\s+/).slice(0, 4).join(" "));
      setScrollTarget("step-sentences");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function changeNerMethod(method) {
    if (!analysis?.sentences?.length) return;
    setNerMethod(method);
    setBusy("ner");
    setError("");
    try {
      const res = await post("/api/ner", { sentences: analysis.sentences.map(s => s.text), method });
      setNerNote(res.note || "");
      setAnalysis(prev => prev ? {
        ...prev,
        sentences: prev.sentences.map((s, idx) => ({
          ...s,
          ner_tokens: res.sentences[idx]?.tokens || [],
          ner_spans: res.sentences[idx]?.spans || [],
        })),
      } : prev);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function runTranslate() {
    if (!analysis?.sentences?.length) return;
    setBusy("translate");
    setError("");
    try {
      const res = await post("/api/translate", { sentences: analysis.sentences.slice(0, 40).map(s => s.text) });
      setTranslations(res.translations || []);
      setTranslationModel(res.model || "");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function compareSentenceTokenizers(sentence) {
    setBusy("tokenize");
    setError("");
    try {
      const res = await post("/api/tokenize_sentence", { text: sentence.text });
      setTokCompare({ ...res, sent_id: sentence.sent_id });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function runWordLookup(targetWord, modelName = embedModel) {
    if (!targetWord?.trim()) return;
    setWord(targetWord);
    setBusy("lookup");
    setScrollTarget("step-explore");
    setError("");
    try {
      setWordResult(await post("/api/lookup", { word: targetWord.trim(), model: modelName }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function inspectWord(event) {
    event.preventDefault();
    await runWordLookup(word, embedModel);
  }

  async function solveAnalogy(event) {
    event.preventDefault();
    setBusy("analogy");
    setError("");
    try {
      setAnalogyResult(await post("/api/analogy", { ...analogy, model: embedModel }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  async function runGenerate(event) {
    event.preventDefault();
    setBusy("generate");
    setError("");
    try {
      setGenResult(await post("/api/generate", { prompt: genPrompt, model: genModel, temperature: genTemp }));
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

  function downloadConll() {
    if (!analysis) return;
    const blocks = analysis.sentences.map(s => {
      const toks = s.ner_tokens?.length ? s.ner_tokens : s.text.split(/\s+/).filter(Boolean).map(t => ({ t, tag: "O" }));
      return `# sent_id = studio_${String(s.sent_id).padStart(4, "0")}\n# text = ${s.text}\n`
        + toks.map(tk => `${tk.t}\t${tk.tag}`).join("\n");
    });
    saveFile("konkani_ner.conll", blocks.join("\n\n") + "\n", "text/plain;charset=utf-8");
  }

  function downloadLabelStudio() {
    if (!analysis) return;
    const tasks = analysis.sentences.map(s => {
      const toks = s.ner_tokens?.length ? s.ner_tokens : s.text.split(/\s+/).filter(Boolean).map(t => ({ t, tag: "O" }));
      const rawTokens = toks.map(tk => tk.t);
      const textLine = rawTokens.join(" ");
      const starts = [];
      let pos = 0;
      for (const t of rawTokens) {
        starts.push(pos);
        pos += t.length + 1;
      }
      const result = [];
      let idx = 0;
      let spanId = 0;
      while (idx < toks.length) {
        if (toks[idx].tag.startsWith("B-")) {
          const typ = toks[idx].tag.slice(2);
          let endIdx = idx + 1;
          while (endIdx < toks.length && toks[endIdx].tag === `I-${typ}`) endIdx += 1;
          const st = starts[idx];
          const en = starts[endIdx - 1] + rawTokens[endIdx - 1].length;
          result.push({
            id: `studio_${s.sent_id}_${spanId++}`,
            from_name: "label",
            to_name: "text",
            type: "labels",
            value: { start: st, end: en, text: textLine.slice(st, en), labels: [typ] },
          });
          idx = endIdx;
        } else {
          idx += 1;
        }
      }
      return {
        data: { text: textLine, tokens: rawTokens, sent_id: `studio_${String(s.sent_id).padStart(4, "0")}` },
        predictions: [{ model_version: `corpus-studio-${nerMethod}`, result }],
      };
    });
    saveFile("konkani_labelstudio.json", JSON.stringify(tasks, null, 2) + "\n", "application/json;charset=utf-8");
  }


  const reached = { "step-import": true, "step-review": !!prepared, "step-sentences": !!analysis, "step-explore": !!analysis, "step-export": !!analysis };
  const capabilityClass = key => capabilities === null ? "checking" : capabilities[key] ? "available" : "unavailable";

  return <div className="studio-app">
    <header className="masthead">
      <button type="button" className="brand" onClick={() => goTab("overview")} aria-label="Konkani Corpus Studio home">
        <span className="monogram" lang="kok">कों</span>
        <span><strong>Konkani Corpus Studio</strong><small>Prepare text · inspect language · export data</small></span>
      </button>
      <span className="local-note">Runs locally <span aria-hidden="true">·</span> files are processed in memory, not saved</span>
    </header>

    <div className="layout">
      <nav className="site-nav" aria-label="Studio sections">
        <div className="nav-group">
          <p>Studio</p>
          {TABS.filter(t => t.id !== "workspace").map(t => <button type="button" key={t.id} className={tab === t.id ? "selected" : ""} aria-current={tab === t.id ? "page" : undefined} onClick={() => goTab(t.id)}>{t.label}</button>)}
        </div>
        <div className="nav-group">
          <p>Workspace</p>
          {STEPS.map((step, i) => <button
            type="button"
            key={step.id}
            className={`step-link ${tab === "workspace" && reached[step.id] ? "reached" : ""}`}
            disabled={!reached[step.id]}
            onClick={() => goTab("workspace", step.id)}
          >
            <span className="step-no">{String(i + 1).padStart(2, "0")}</span> {step.label}
          </button>)}
        </div>
        <div className="nav-group nav-status">
          <p>Resources</p>
          <ul className="capabilities" aria-label="Available local resources">
            {CHECKS.map(([key, label]) => <li className={capabilityClass(key)} key={key}><i aria-hidden="true" />{label}<span className="visually-hidden">{capabilityClass(key) === "available" ? " ready" : capabilityClass(key) === "checking" ? " checking" : " unavailable"}</span></li>)}
          </ul>
        </div>
      </nav>

      <main id="top">
        {error && <div className="studio-error" role="alert">
          <span>{error}</span>
          <button type="button" className="text-action" onClick={() => setError("")}>Dismiss</button>
        </div>}

        {tab === "overview" && <section className="landing-hero" aria-labelledby="landing-title">
          <p className="eyebrow">Konkani in Devanagari · final presentation</p>
          <h1 id="landing-title">From raw scans and text to clean Konkani</h1>
          <p className="standfirst">Konkani shares its script with Marathi and Hindi, and printed books and newspapers carry OCR noise, boilerplate and broken lines. The studio puts our corpus pipeline in one guided workspace: OCR, cleaning, a Konkani language check, OCR spelling repair, sentence splitting, named entities, and the language models we trained on 15.35 million words.</p>

          <div className="corpus-figures" aria-label="Corpus and model figures">
            <div><strong>15.35M words</strong><span>clean corpus behind every lookup</span></div>
            <div><strong>PDF · image · text</strong><span>text layers read directly, scans through Tesseract</span></div>
            <div><strong>Perplexity 806</strong><span>Transformer used for fluency and generation</span></div>
            <div><strong>6 tokenisers · 5 embeddings</strong><span>BPE, Unigram, FastText, Word2Vec, GloVe</span></div>
          </div>

          <div className="landing-actions">
            <button type="button" className="primary-button" onClick={() => loadSampleAndOpenWorkspace(true)}>Load sample &amp; try it</button>
            <button type="button" className="secondary-button" onClick={() => goTab("workspace")}>Open Workspace</button>
            <button type="button" className="text-action" onClick={() => goTab("how-it-works")}>See how it works</button>
          </div>

          <div className="story">
            {[
              ["Import", "Paste text or upload a .txt, PDF or scanned page. PDFs with a text layer are read directly; scans and photos go through OCR."],
              ["Review", "Every paragraph gets a Konkani, Marathi or Hindi marker count. Pick what to keep and fix OCR spellings with one click."],
              ["Sentences", "Split into sentences, highlight people, places and dates, score fluency, compare tokenisers and translate to English."],
              ["Explore & export", "Look up any word's neighbours, analogies and corpus examples, continue a sentence, then download .txt, .tsv, CoNLL or Label Studio files."],
            ].map(([title, body], i) => <section key={title}>
              <p className="chapter">{String(i + 1).padStart(2, "0")}</p>
              <h2>{title}</h2>
              <p>{body}</p>
            </section>)}
          </div>
        </section>}

        {tab === "how-it-works" && <section className="landing-story" aria-labelledby="story-title">
          <p className="eyebrow">About the studio</p>
          <h1 id="story-title">What happens to your text</h1>
          <p className="standfirst">Each stage shows what changed and why, so you can check the text before you export it. Nothing is written to disk.</p>
          <div className="story-grid">
            <article>
              <p className="story-step">01 / Extract &amp; OCR</p>
              <h3>Read text, PDFs and scanned pages</h3>
              <p>Upload <code>.txt</code>, digital PDFs, or scans and photos (<code>PNG</code>, <code>JPEG</code>, <code>TIFF</code>, <code>WEBP</code>). Devanagari text layers are read directly; image pages run through Tesseract <code>mar+hin</code> OCR.</p>
            </article>
            <article>
              <p className="story-step">02 / Clean &amp; proofread</p>
              <h3>Fix OCR errors and check the language</h3>
              <p>The same cleaning rules as the corpus: Unicode NFC, boilerplate and non-Devanagari lines removed. Marker words flag Marathi or Hindi paragraphs. The proofreader suggests fixes for dropped anusvaras, viramas and vowel swaps, checked against FastText and corpus counts.</p>
            </article>
            <article>
              <p className="story-step">03 / Sentences, NER &amp; fluency</p>
              <h3>Split sentences, tag names, score fluency</h3>
              <p>The splitter protects initials, decimals and Goan datelines. Entities (<code>PER/LOC/ORG/MISC/DATE</code>) come from rules, a CRF or a BiLSTM-CRF pilot. The Transformer LM flags unusual lines. English translation uses IndicTrans2, an outside model.</p>
            </article>
            <article>
              <p className="story-step">04 / Explore &amp; export</p>
              <h3>Inspect words, then take the data with you</h3>
              <p>Word frequency, six subword tokenisers, a 2D map of FastText, Word2Vec or GloVe neighbours, analogies, real corpus sentences and neural text generation. Export <code>.txt</code>, <code>.tsv</code>, <code>.conll</code> or Label Studio <code>.json</code>.</p>
            </article>
          </div>
          <div className="landing-actions">
            <button type="button" className="primary-button" onClick={() => loadSampleAndOpenWorkspace(true)}>Load sample &amp; try it</button>
            <button type="button" className="secondary-button" onClick={() => goTab("workspace")}>Open Workspace</button>
          </div>
        </section>}

        {tab === "workspace" && <>
          <section id="step-import" className="studio-section" aria-labelledby="source-title">
            <div className="section-heading">
              <div><p className="section-index">01 / Import</p><h2 id="source-title">Bring in a text source</h2></div>
              <button type="button" className="text-action" onClick={() => loadSampleAndOpenWorkspace(false)}>Load sample</button>
            </div>
            <div className="source-grid">
              <label className="upload-zone">
                <span className="upload-glyph" aria-hidden="true">↑</span>
                <strong>Choose .txt, PDF, or image</strong>
                <span>PDF text layers are read directly; scanned pages and images use Tesseract mar+hin OCR.</span>
                <input ref={fileInputRef} type="file" accept=".txt,.pdf,.png,.jpg,.jpeg,.tif,.tiff,.webp,text/plain,application/pdf,image/png,image/jpeg,image/tiff,image/webp" onChange={handleFile} />
              </label>
              <label className="studio-field">
                <span>{filename === "Pasted text" ? "Or paste text" : pdfBase64 || imageBase64 ? `Selected file: ${filename} (ready to prepare)` : `Text from ${filename}`}</span>
                <textarea
                  className="studio-textarea deva"
                  value={text}
                  onFocus={e => { activeInput.current = e.target; }}
                  ref={el => {
                    if (el) {
                      el.dataset.field = "text";
                      if (!activeInput.current || !document.contains(activeInput.current)) activeInput.current = el;
                    }
                  }}
                  onChange={e => { setText(e.target.value); setPdfBase64(""); setImageBase64(""); setFilename("Pasted text"); setError(""); if (fileInputRef.current) fileInputRef.current.value = ""; }}
                  placeholder="पेस्ट करा वा फायल निवडात…"
                  spellCheck="false"
                />
              </label>
            </div>
            <div className="section-actions">
              <span className="limit-note">Up to 300,000 characters · PDFs up to 12 pages / 12 MB · images up to 12 MB</span>
              <button className="primary-button" type="button" onClick={prepare} disabled={busy === "prepare" || (!text.trim() && !pdfBase64 && !imageBase64)}>
                {busy === "prepare" ? "Preparing…" : "Prepare text"}
              </button>
            </div>
            {prepared && <div className="source-summary" role="status">
              <strong>{prepared.source}</strong>
              <span>{prepared.summary.paragraphs_ready} paragraphs ready</span>
              <span>{prepared.summary.junk_lines_removed} junk lines and {prepared.summary.short_paragraphs_removed} short paragraphs removed</span>
              {prepared.pages?.length > 0 && <span>{prepared.pages.filter(p => p.method.includes("OCR")).length} pages OCR’d · {prepared.pages.filter(p => p.method.includes("text layer")).length} text layers</span>}
            </div>}
            {prepared?.original_text && <details className="original-preview">
              <summary>Inspect original extracted text before cleaning</summary>
              <pre className="deva">{prepared.original_text}</pre>
              <button type="button" className="text-action" onClick={() => saveFile("konkani_original_extraction.txt", prepared.original_text, "text/plain;charset=utf-8")}>Download original extraction</button>
            </details>}
          </section>

          {prepared && <section id="step-review" className="studio-section" aria-labelledby="review-title">
            <div className="section-heading">
              <div><p className="section-index">02 / Review &amp; proofread</p><h2 id="review-title">Choose paragraphs &amp; fix OCR spelling</h2></div>
              <div className="review-header-actions">
                <span className="selection-count">{selected.length} of {prepared.paragraphs.length} selected</span>
                {prepared.paragraphs.length > 0 && <button type="button" className="secondary-button" onClick={runProofread} disabled={busy === "proofread"}>
                  {busy === "proofread" ? "Checking…" : "Check OCR & spelling"}
                </button>}
              </div>
            </div>
            <p className="section-intro">The language check counts marker words; it is not a trained classifier. “Uncertain” means no clear marker was found. <b>Check OCR &amp; spelling</b> finds dropped anusvaras (ं), viramas (्) and rare OCR typos, with click-to-fix suggestions.</p>
            {proofread && <p className="proofread-banner" role="status">
              {proofread.total_issues === 0 ? "No malformed or very rare words found." : `Found ${proofread.total_issues} possible OCR or rare-word issues. Click a suggestion to fix it.`}
            </p>}
            <div className="review-list">
              {prepared.paragraphs.length === 0 && <p className="section-intro">No paragraphs remained after cleaning (lines with fewer than 3 tokens, boilerplate, or under 70% Devanagari were removed). Inspect the original extracted text above.</p>}
              {prepared.paragraphs.map(p => {
                const issues = proofread?.byId?.[p.id] || [];
                const isSelected = selected.includes(p.id);
                return <article className={`review-row ${isSelected ? "is-included" : ""}`} key={p.id}>
                  <label className="review-check"><input type="checkbox" checked={isSelected} onChange={() => toggleParagraph(p.id)} aria-label={`Include paragraph ${p.id}`} /></label>
                  <div className="review-content">
                    <div className="review-meta"><strong className={`lang-label ${p.reason ? "flagged" : p.uncertain ? "uncertain" : "ok"}`}>{p.label}</strong><span>{p.tokens} tokens</span><span>{p.invalid_words} malformed words</span></div>
                    <p className="deva review-text">{p.text}</p>
                    <p className="review-markers">Marker words: Konkani {p.markers.konkani} · Marathi {p.markers.marathi} · Hindi {p.markers.hindi}</p>
                    {issues.length > 0 && <div className="proofread-box">
                      {issues.map((iss, idx) => <div className="proofread-issue" key={`${p.id}-${iss.word}-${idx}`}>
                        <span className="issue-word deva">{iss.word}</span>
                        <small className="issue-kind">{iss.kind === "orthography" ? "Malformed" : `Rare (${iss.count}×)`}</small>
                        <div className="issue-fixes">
                          {iss.suggestions.length > 0 ? iss.suggestions.map(s => (
                            <button type="button" className="fix-chip deva" key={s.word} title={`${s.reason} · similarity ${s.similarity} · count ${s.count}`} onClick={() => applyCorrection(p.id, iss.word, s.word)}>
                              {s.word} <small>{s.reason}</small>
                            </button>
                          )) : <small className="limit-note">No close corpus match</small>}
                        </div>
                      </div>)}
                    </div>}
                  </div>
                </article>;
              })}
            </div>
            <div className="section-actions">
              <span className="limit-note">Only checked paragraphs go on to sentence splitting.</span>
              <button className="primary-button" type="button" onClick={splitSelected} disabled={!selected.length || busy === "analyze"}>
                {busy === "analyze" ? "Splitting…" : "Split selected text"}
              </button>
            </div>
          </section>}

          {analysis && <section id="step-sentences" className="studio-section" aria-labelledby="sentences-title">
            <div className="section-heading">
              <div><p className="section-index">03 / Sentences, NER &amp; fluency</p><h2 id="sentences-title">Review sentence boundaries</h2></div>
              <div className="sentence-stats"><strong>{analysis.sentence_count}</strong><span>sentences</span><strong>{analysis.token_count.toLocaleString()}</strong><span>tokens</span></div>
            </div>

            <div className="toolbar-row">
              <label className="toolbar-control">
                <input type="checkbox" checked={showNer} onChange={e => setShowNer(e.target.checked)} />
                <span>Highlight named entities</span>
              </label>
              <label className="toolbar-control">
                <span>NER model</span>
                <select value={nerMethod} onChange={e => changeNerMethod(e.target.value)} disabled={busy === "ner"}>
                  <option value="rules">Rules + gazetteer</option>
                  <option value="crf">CRF (silver baseline)</option>
                  {capabilities?.ner_bilstm !== false && <option value="bilstm_crf">BiLSTM-CRF (pilot)</option>}
                </select>
              </label>
              <label className="toolbar-control">
                <input type="checkbox" checked={showAksharas} onChange={e => setShowAksharas(e.target.checked)} />
                <span>Show aksharas</span>
              </label>
              {capabilities?.translation && <button type="button" className="secondary-button" onClick={runTranslate} disabled={busy === "translate"}>
                {busy === "translate" ? "Translating…" : "Translate to English"}
              </button>}
            </div>
            {showNer && nerNote && <p className="limit-note">{nerNote} Labels: person (PER), place (LOC), organisation (ORG), other (MISC), date (DATE).</p>}

            {tokCompare && <div className="tok-compare-panel">
              <div className="tok-compare-head">
                <strong>Tokenisers on sentence {String(tokCompare.sent_id).padStart(3, "0")} ({tokCompare.word_count} words)</strong>
                <button type="button" className="text-action" onClick={() => setTokCompare(null)}>Hide</button>
              </div>
              <div className="tok-compare-rows">
                {tokCompare.rows.map(r => <div className="tok-compare-row" key={r.id}>
                  <div className="tok-compare-meta"><strong>{r.name}</strong><span>{r.fertility} pieces per word ({r.piece_count})</span></div>
                  <div className="piece-list deva">{r.pieces.map((p, i) => <span key={`${r.id}-${i}`}>{p}</span>)}</div>
                </div>)}
              </div>
            </div>}

            <div className="sentence-list">
              {analysis.sentences.map((s, idx) => <article className="sentence-row" key={s.sent_id}>
                <span className="sentence-number">{String(s.sent_id).padStart(3, "0")}</span>
                <div>
                  <p className="deva sentence-text">
                    {showNer && s.ner_tokens?.length ? entitySpans(s.ner_tokens).map((span, j) => (
                      span.type
                        ? <React.Fragment key={j}><span className={`entity entity-${span.type.toLowerCase()}`}>{span.words.join(" ")}<sup>{span.type}</sup></span>{" "}</React.Fragment>
                        : <React.Fragment key={j}>{span.words[0]} </React.Fragment>
                    )) : s.text}
                  </p>
                  {showAksharas && <div className="sentence-pieces" aria-label="Words split into aksharas">
                    {s.aksharas.map((item, wIdx) => <button type="button" className="akshara-word" key={`${s.sent_id}-${wIdx}-${item.word}`} title={`Look up "${item.word}"`} onClick={() => runWordLookup(item.word, embedModel)}><b className="deva">{item.word}</b><small className="deva">{item.parts.join(" · ")}</small></button>)}
                  </div>}
                  {translations?.[idx] && <p className="translation" lang="en">{translations[idx]}</p>}
                </div>
                <div className="sentence-side">
                  <span className="token-count">{s.tokens} tokens</span>
                  {s.fluency && <span className={`fluency-badge ${s.fluency.label === "Natural" ? "good" : s.fluency.label === "Check" ? "warn" : "bad"}`} title={`Per-word perplexity from the ${s.fluency.model}`}>
                    {s.fluency.label} · {Math.round(s.fluency.ppl)}
                  </span>}
                  <button type="button" className="text-action small" onClick={() => compareSentenceTokenizers(s)} disabled={busy === "tokenize"} aria-label={`Compare tokenisers for sentence ${s.sent_id}`}>Tokenisers</button>
                </div>
              </article>)}
            </div>
            {translations?.length > 0 && translationModel && <p className="limit-note">English by {translationModel} (AI4Bharat IndicTrans2, an outside pretrained model; machine translation may be wrong).</p>}
          </section>}

          {analysis && <section id="step-explore" className="studio-section" aria-labelledby="explore-title">
            <div className="section-heading"><div><p className="section-index">04 / Explore &amp; generate</p><h2 id="explore-title">Inspect words, analogies &amp; continuation</h2></div></div>
            <p className="section-intro">Type a word, or turn on “Show aksharas” above and click any word in a sentence.</p>

            <form className="lookup-form" onSubmit={inspectWord}>
              <label className="studio-field">
                <span>Word to inspect</span>
                <input
                  className="studio-input deva"
                  value={word}
                  onFocus={e => { activeInput.current = e.target; }}
                  ref={el => { if (el) el.dataset.field = "word"; }}
                  onChange={e => setWord(e.target.value)}
                  placeholder="उदा. आनी"
                />
              </label>
              <label className="studio-field">
                <span>Embedding model</span>
                <select className="studio-select" value={embedModel} onChange={e => { setEmbedModel(e.target.value); if (word.trim()) runWordLookup(word, e.target.value); }}>
                  {(capabilities?.embeddings || ["ft25", "ft", "sg", "cbow", "glove"]).map(m => (
                    <option key={m} value={m}>{EMBED_LABELS[m] || m}</option>
                  ))}
                </select>
              </label>
              <button className="primary-button" type="submit" disabled={!word.trim() || busy === "lookup"}>{busy === "lookup" ? "Looking up…" : "Inspect word"}</button>
            </form>

            {wordResult && <div className="word-result">
              <div className="word-result-title">
                <strong className="deva">{wordResult.word}</strong>
                {wordResult.frequency ? <span>Rank {wordResult.frequency.rank.toLocaleString()} · {wordResult.frequency.count.toLocaleString()} times in the corpus</span> : <span>Not in the corpus frequency table</span>}
                <span className="vocab-pill">{wordResult.in_vocab ? `In ${EMBED_LABELS[wordResult.model] || wordResult.model} vocabulary` : `Built from subwords (${EMBED_LABELS[wordResult.model] || wordResult.model})`}</span>
              </div>

              <div className="lookup-columns">
                <div className="lookup-pieces-col">
                  {Object.entries(wordResult.pieces).map(([name, pieces]) => <div className="piece-group" key={name}>
                    <h3>{name.replace("spm_", "").replaceAll("_", " ")}</h3>
                    <div className="piece-list deva">{pieces.map((piece, i) => <span key={`${piece}-${i}`}>{piece}</span>)}</div>
                  </div>)}
                </div>
                <div>
                  <h3>Nearest neighbours</h3>
                  <div className="neighbour-list">
                    {wordResult.neighbours.length ? wordResult.neighbours.map(n => <button type="button" className="neighbour-btn" key={n.word} onClick={() => runWordLookup(n.word, embedModel)}>
                      <b className="deva">{n.word}</b><small>{n.similarity}</small>
                    </button>) : <p className="limit-note">No neighbours for this spelling in {wordResult.model}.</p>}
                  </div>
                </div>
                <SemanticMap points={wordResult.map_points} onSelect={w => runWordLookup(w, embedModel)} />
              </div>

              {wordResult.concordance?.available && <div className="concordance-box">
                <h3>Corpus examples ({wordResult.concordance.sentences_total.toLocaleString()} of {wordResult.concordance.corpus_sentences.toLocaleString()} sentences)</h3>
                {wordResult.concordance.hits.length > 0 ? wordResult.concordance.hits.map((h, i) => (
                  <div className="concordance-hit" key={i}>
                    <p className="deva">{highlightWord(h.text, wordResult.word)}</p>
                    <small>{h.doc}</small>
                  </div>
                )) : <p className="limit-note">No whole-word sentence matches in the corpus.</p>}
              </div>}
            </div>}

            <div className="subtool-grid">
              <form className="subtool-card" onSubmit={solveAnalogy}>
                <h3>Word analogy (A : B :: C : ?)</h3>
                <div className="analogy-inputs">
                  {["a", "b", "c"].map(k => <label className="studio-field" key={k}><span>{k.toUpperCase()}</span><input
                    className="studio-input deva"
                    value={analogy[k]}
                    onFocus={e => { activeInput.current = e.target; }}
                    ref={el => { if (el) el.dataset.field = k; }}
                    onChange={e => setAnalogy(v => ({ ...v, [k]: e.target.value }))}
                  /></label>)}
                </div>
                <button type="submit" className="secondary-button" disabled={busy === "analogy"}>{busy === "analogy" ? "Solving…" : "Solve analogy"}</button>
                {analogyResult && <div className="analogy-results">
                  {analogyResult.results.map(r => <button type="button" className="piece-btn deva" key={r.word} onClick={() => runWordLookup(r.word, embedModel)}>{r.word} <small>{r.similarity}</small></button>)}
                </div>}
              </form>

              <form className="subtool-card" onSubmit={runGenerate}>
                <h3>Continue a sentence (neural LM)</h3>
                <label className="studio-field">
                  <span>Opening Konkani words</span>
                  <input
                    className="studio-input deva"
                    value={genPrompt}
                    onFocus={e => { activeInput.current = e.target; }}
                    ref={el => { if (el) el.dataset.field = "genPrompt"; }}
                    onChange={e => setGenPrompt(e.target.value)}
                  />
                </label>
                <div className="gen-controls">
                  <label className="toolbar-control">
                    <span>Model</span>
                    <select value={genModel} onChange={e => setGenModel(e.target.value)}>
                      <option value="transformer">Transformer (PPL 806)</option>
                      <option value="lstm">LSTM (PPL 981)</option>
                    </select>
                  </label>
                  <label className="toolbar-control">
                    <span>Temperature {genTemp}</span>
                    <input type="range" min="0.3" max="1.5" step="0.1" value={genTemp} onChange={e => setGenTemp(e.target.value)} />
                  </label>
                  <button type="submit" className="secondary-button" disabled={busy === "generate" || !genPrompt.trim()}>{busy === "generate" ? "Generating…" : "Generate 3"}</button>
                </div>
                {genResult && <div className="gen-outputs">
                  {genResult.continuations.map((c, i) => <p className="deva gen-line" key={i}><b>{genResult.prompt}</b> {c}</p>)}
                  <small className="limit-note">Checkpoint: {genResult.checkpoint} · &lt;NUM&gt; stands for any number.</small>
                </div>}
              </form>
            </div>
          </section>}

          {analysis && <section id="step-export" className="studio-section" aria-labelledby="export-title">
            <div className="section-heading"><div><p className="section-index">05 / Export</p><h2 id="export-title">Take the prepared text with you</h2></div></div>
            <div className="export-actions">
              <button className="secondary-button" type="button" onClick={downloadText}>Download sentences .txt</button>
              <button className="secondary-button" type="button" onClick={downloadTsv}>Download sentence table .tsv</button>
              <button className="secondary-button" type="button" onClick={downloadConll}>Download NER .conll</button>
              <button className="secondary-button" type="button" onClick={downloadLabelStudio}>Download Label Studio .json</button>
            </div>
          </section>}
        </>}

        <footer className="studio-footer">
          <p>OCR, language flags and NER suggestions are research baselines. Check the text before using it in a final corpus.</p>
          <p>Konkani NLP course project · Rohith S Panchamukhi, Rohith Kumar L, Rahul A S, Rohan S</p>
        </footer>
      </main>
    </div>

    {tab === "workspace" && <button type="button" className="keyboard-toggle" aria-expanded={keyboardOpen} aria-controls="keyboard" onClick={() => setKeyboardOpen(!keyboardOpen)}>
      {keyboardOpen ? "Close keyboard" : "Konkani keyboard"}
    </button>}
    {tab === "workspace" && keyboardOpen && <div className="keyboard" id="keyboard" role="group" aria-label="Konkani on-screen keyboard" onMouseDown={e => { if (e.target.closest("button")) e.preventDefault(); }}>
      <div className="keyboard-suggestions" aria-label="Word suggestions">
        <span>Suggestions</span>
        {keyboardSuggestions.length === 0 && <small>Type in a box above; likely next words appear here.</small>}
        {keyboardSuggestions.map((s, i) => <button type="button" key={`${s.word}-${i}`} onClick={() => insertKey(s.word, false, true)} className="deva">{s.word}</button>)}
      </div>
      {KEYBOARD_ROWS.map(([label, chars]) => <div className="key-row" key={label}>
        <span>{label}</span>
        <div>{chars.split(" ").map((c, i) => <button type="button" className="deva" key={`${label}-${i}`} onClick={() => insertKey(c)}>{/^[ािीुूृेैोौॅॉंँः़्]$/.test(c) ? "◌" + c : c}</button>)}</div>
      </div>)}
      <div className="key-row">
        <div>
          <button type="button" onClick={() => insertKey("", true)}>Delete</button>
          <button type="button" className="space-key" onClick={() => insertKey(" ")}>Space</button>
          <button type="button" onClick={() => insertKey(activeInput.current?.tagName === "TEXTAREA" ? "\n" : " ")}>Enter</button>
        </div>
      </div>
    </div>}
  </div>;
}
