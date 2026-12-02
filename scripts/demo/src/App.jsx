// The whole demo page in one component file.
// - TOOLS lists the tools; the side menu, headings and help text all come from it.
// - Each tool has a short id ("lang", "seg", ...). values[id] is its input, outputs[id] the last
//   server reply, errors[id] / busy[id] its error and loading state.
// - Pressing a button calls run(), which POSTs JSON to /api/<endpoint> on app.py;
//   <Result> then draws the reply for the active tool.
// - Extras: Translate buttons (Sentences, Corpus search) and an on-screen Konkani keyboard.
import React, { useEffect, useRef, useState } from "react";
import Report from "./Report";
import Architecture from "./Architecture";

// One entry per tool: menu name, menu group, page title, intro and the "About this tool" note.
const TOOLS = [
  { name: "Language check", group: "Read the corpus", title: "Is this Konkani?", intro: "Check paragraphs against common Konkani, Marathi and Hindi words, and inspect the evidence behind the result.", detail: "This is a rule-based corpus filter, not a trained language detector. Shared Devanagari letters are not enough to identify a language; short or mixed passages can be uncertain." },
  { name: "Sentences", group: "Read the corpus", title: "Where does a sentence end?", intro: "Split Konkani text into sentences and see each word broken into written syllables.", detail: "The splitter protects abbreviations, initials, decimals and newspaper datelines. Its held-out sentence-boundary F1 is 0.990." },
  { name: "Corpus search", group: "Read the corpus", title: "Find a word in the corpus", intro: "Search the collected text for a word and read it in its original sentence.", detail: "Results include frequency, rank and source document. The source label identifies the newspaper issue, book or web article." },
  { name: "Tokenisers", group: "Explore the models", title: "How a model reads a word", intro: "Compare whole words with the BPE and Unigram pieces learned from Konkani text.", detail: "The ▁ character marks a word boundary. Pieces per word shows how much each tokeniser splits your input." },
  { name: "Autocomplete", group: "Explore the models", title: "What word comes next?", intro: "Type a Konkani phrase and see next-word suggestions from a trigram model.", detail: "The model counts three-word sequences in the training corpus, then falls back to shorter contexts when needed." },
  { name: "Similar words", group: "Explore the models", title: "Words in context", intro: "Find neighbouring words and try an analogy using vectors learned from the corpus.", detail: "FastText builds word vectors from character pieces, so it can also work with unseen word forms." },
  { name: "Generate", group: "Explore the models", title: "Continue a sentence", intro: "Start a Konkani sentence and let the small LSTM model continue it.", detail: "Trained largely on newspapers, this research model may be repetitive or inaccurate. Lower temperature gives more predictable results." },
  { name: "Names (NER)", group: "Explore the models", title: "Find names in text", intro: "Identify people, places, organisations and dates in a passage.", detail: "This is a gazetteer-and-rules baseline, not a finished named-entity model. Its F1 is about 0.49 on the current evaluation set." }
];

// Example text already in each box, so every tool can be tried with one click.
const INITIAL = {
  lang: "हांव आयज घरा आसां आनी म्हाका बरें दिसता.\nमी आज घरी आहे आणि मला बरे वाटते.\nमैं आज घर पर हूँ और मुझे अच्छा लग रहा है।\nएक दीस नवी दिल्लींत म्हाका एका पायलट इश्टान भोव रंजक माहिती दिली.",
  seg: "तांतूंत डॉ. अंतोनियो कुलासो आनी डॉ. पुंडलिक डी. गायतोंडे हांची संसदेचेर नेमणूक जाली. पावस 3.5 सेंमी पडलो! मडगांव: सरकारी नोकरी सांबाळून सुटयेच्या दिसांनी पर्यटकां मेरेन पावोवपाचें काम तो करता.",
  cs: "मोगाचो", tok: "घरांतल्यान भायर सरतना ताणें आवयबापायक उलो मारलो",
  ac: "गोंय सरकारान ", sim: "आवय", a: "भाव", b: "भयण", c: "पूत",
  gen: "पणजी: राज्य सरकारान", temperature: "0.8",
  ner: "तांतूंत डॉ. अंतोनियो कुलासो आनी डॉ. पुंडलिक डी. गायतोंडे हांची संसदेचेर नेमणूक जाली.\nमडगांवांत 15 ऑगस्ट 2025 दिसा मुख्यमंत्री प्रमोद सावंत हांणी भाशण केलें.\nपणजेंतल्या कला अकादमींत गोंय कोंकणी अकादमीचो कार्यक्रम जालो."
};

// Menu name -> short id used as the key in values / outputs / errors / busy.
const toolId = { "Language check": "lang", Sentences: "seg", "Corpus search": "cs", Tokenisers: "tok", Autocomplete: "ac", "Similar words": "sim", Generate: "gen", "Names (NER)": "ner" };

// POST a JSON body to /api/<name> and return the JSON reply; every failure becomes an Error
// with a message the page can show.
async function request(name, body) {
  let response;
  try {
    response = await fetch(`/api/${name}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
  } catch {
    throw new Error("Cannot reach the demo server. Is scripts/demo/app.py still running?");
  }
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`The server sent an unexpected reply (HTTP ${response.status}).`); }
  if (!response.ok || data?.error) throw new Error(data?.error || `Request failed (HTTP ${response.status})`);
  return data;
}

// Devanagari letters plus ZWNJ / ZWJ: the same "letter" set the server uses for whole-word search.
const DEVA = "\\u0900-\\u097F\\u200C\\u200D";
const escapeRegExp = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// Mark whole-word occurrences of `word` the way the server matched them (no Devanagari letter on either side).
export function highlight(text, word) {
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

// Join B-/I- tags into one labelled span per entity (B- starts a name, I- continues it).
export function entitySpans(tokens) {
  const spans = [];
  for (const t of tokens) {
    const type = t.tag.replace(/^[BI]-/, "");
    const prev = spans[spans.length - 1];
    if (t.tag.startsWith("I-") && prev && prev.type === type) prev.words.push(t.t);
    else spans.push({ type: t.tag === "O" ? null : type, words: [t.t] });
  }
  return spans;
}

// A labelled text box or textarea. Enter in a one-line box runs the tool (but not while an
// input method is still composing a character).
function Field({ label, value, onChange, multiline = false, inputRef, onFocus, onSubmit }) {
  const onKeyDown = !multiline && onSubmit ? e => { if (e.key === "Enter" && !e.nativeEvent.isComposing) { e.preventDefault(); onSubmit(); } } : undefined;
  const props = { value, onChange: e => onChange(e.target.value), onKeyDown, ref: inputRef, onFocus, className: "deva-input", "aria-label": label, spellCheck: false };
  return <label className="field"><span>{label}</span>{multiline ? <textarea rows={5} {...props} /> : <input type="text" {...props} />}</label>;
}

function TranslationNote({ model }) {
  return model ? <p className="detail">English by {model} (AI4Bharat IndicTrans2, a pretrained model from outside this project; machine translation, may be wrong).</p> : null;
}

// Draws the server reply for the active tool; one branch per tool id.
function Result({ id, data, onSelect, translations, translationModel }) {
  if (!data) return null;
  if (id === "lang") return <div className="results" aria-live="polite">{data.paragraphs.map((p, i) => {
    const verdict = !p.kept ? "Non-Konkani" : p.konkani ? "Konkani" : "Uncertain";
    return <article className="result" key={i}>
      <div className="result-head"><strong className={`verdict ${p.kept && p.konkani ? "positive" : p.kept ? "uncertain" : "negative"}`}>{verdict}</strong><span>{p.kept ? p.konkani ? "Passed the corpus filter" : "Passed the filter without language evidence" : `Rejected by the corpus filter (${p.label})`}</span></div>
      <p className="deva result-text">{p.text}</p>
      {p.removed?.length > 0 && <p className="detail">Removed before checking (not Devanagari): {p.removed.join(" ")}</p>}
      <p className="detail">{p.konkani || p.marathi || p.hindi ? `Konkani markers: ${p.konkani}` : "No language markers found"} · Marathi markers: {p.marathi} · Hindi markers: {p.hindi} · Devanagari: {p.deva}% · {p.invalid} malformed words</p>
    </article>;
  })}</div>;
  if (id === "seg") return <div className="results" aria-live="polite">{data.sentences.map((s, i) =>
    <article className="result" key={i}><p className="detail">Sentence {i + 1} · {s.tokens} words</p><p className="deva result-text">{s.text}</p><div className="pieces">{s.aksharas.map((w, j) => <span className="piece" key={j}>{w.a.join(" · ")}</span>)}</div>{translations?.[i] && <p className="translation" lang="en">{translations[i]}</p>}</article>)}{translations?.length > 0 && <TranslationNote model={translationModel} />}</div>;
  if (id === "tok") return <div className="results" aria-live="polite">{data.rows.map((r, i) =>
    <article className="result" key={i}><div className="result-head"><strong>{r.name}</strong><span>{r.fertility} pieces per word</span></div><div className="pieces deva">{r.pieces.map((p, j) => <span className="piece" key={j}>{p}</span>)}</div></article>)}</div>;
  if (id === "ac") return <div className="results" aria-live="polite"><p className="detail">Using: {data.backoff.join(" → ")} {data.prefix && `· Completing ${data.prefix}`}</p><div className="suggestions">{data.suggestions.map((s, i) => <button type="button" key={i} onClick={() => onSelect(s.word)} className="suggestion deva">{s.word}<small>{s.score}</small></button>)}</div></div>;
  if (id === "sim") return <div className="results" aria-live="polite"><p className="detail">{data.analogy ? "Analogy suggestions" : data.known ? "Word found in vocabulary" : "Vector built from character pieces"}</p><div className="word-list">{(data.neighbours || data.analogy || []).map((n, i) => <div key={i}><span className="deva">{n.word}</span><span>{n.sim}</span></div>)}</div></div>;
  if (id === "gen") return <div className="results" aria-live="polite">{data.continuations.map((c, i) => <article className="result deva" key={i}><b>{data.prompt}</b> {c}</article>)}<p className="detail">Model: {data.checkpoint}. &lt;NUM&gt; stands for any number.</p></div>;
  if (id === "ner") return <div className="results" aria-live="polite">{data.sentences.map((sentence, i) => <article className="result deva" key={i}>{entitySpans(sentence).map((span, j) => span.type ? <React.Fragment key={j}><span className="entity">{span.words.join(" ")}<sup>{span.type}</sup></span>{" "}</React.Fragment> : <React.Fragment key={j}>{span.words[0]} </React.Fragment>)}</article>)}<p className="detail">Gazetteer entries: {data.gazetteer_entries}{data.note && <> · {data.note}</>}</p></div>;
  if (id === "cs") return <div className="results" aria-live="polite"><p className="search-summary">{data.rank ? `Rank ${data.rank.toLocaleString()} · ${data.count.toLocaleString()} occurrences` : "Not in the frequency list"} · Found in {data.sentences_total.toLocaleString()} of {data.corpus_sentences.toLocaleString()} sentences</p>{data.hits.map((h, i) => <article className="result" key={i}><p className="deva result-text">{highlight(h.text, data.word)}</p><p className="detail">{h.doc}</p>{translations?.[i] && <p className="translation" lang="en">{translations[i]}</p>}</article>)}{translations?.length > 0 && <TranslationNote model={translationModel} />}</div>;
}

// The landing page: what the corpus is and how it was made.
function Overview({ go }) {
  return <div className="overview">
    <p className="eyebrow">Konkani in Devanagari · An open research project</p>
    <h1>A living record of Konkani</h1>
    <p className="standfirst">A corpus built from Goan newspapers, books, educational text and the web. Explore the language as it is written, then try the tools trained on it.</p>
    <div className="corpus-figures" aria-label="Corpus at a glance">
      <div><strong>15.35 million words</strong><span>after cleaning</span></div>
      <div><strong>1.52 million sentences</strong><span>ready to search</span></div>
      <div><strong>14,735 documents</strong><span>across five domains</span></div>
    </div>
    <div className="story">
      <section><p className="chapter">01 / Collection</p><h2>From pages to text</h2><p>Much of the source material was never available as searchable Konkani text. The collection includes 573 issues of <i>भांगरभूंय</i>, literature, a textbook, Konkani Wikipedia and Konkani web text from Sangraha, FineWeb-2 and IndicMonoDoc. Newspaper pages and books were read with OCR before they could be cleaned or counted.</p></section>
      <section><p className="chapter">02 / Careful cleaning</p><h2>Keeping the language in focus</h2><p>Duplicate passages, OCR noise and text in other languages were removed in several passes. The final collection is split by document for training and evaluation, so the same source does not appear on both sides of a test.</p></section>
      <section><p className="chapter">03 / What comes next</p><h2>Tools you can try</h2><p>Search the corpus, split sentences and examine language checks. Then compare tokenisers, word neighbours, autocomplete, text generation and a baseline name finder. These are working research demos with their limitations shown alongside them.</p><button className="text-link" onClick={() => go("Corpus search")}>Start with corpus search <span aria-hidden="true">→</span></button></section>
    </div>
    <p className="credit">English translation, where available, uses AI4Bharat IndicTrans2, a pretrained model outside this project. Machine translations may be wrong.</p>
  </div>;
}

export default function App() {
  const [active, setActive] = useState(() => {
    try { const saved = localStorage.getItem("demo-tool"); return TOOLS.some(t => t.name === saved) || ["Project report", "Architecture"].includes(saved) ? saved : "Overview"; }
    catch { return "Overview"; }
  });
  const [values, setValues] = useState(INITIAL);
  const [outputs, setOutputs] = useState({});
  const [errors, setErrors] = useState({});
  const [busy, setBusy] = useState({});
  const [translations, setTranslations] = useState({});
  const [translationModel, setTranslationModel] = useState("");
  const [keyboardOpen, setKeyboardOpen] = useState(false);
  const [keyboardSuggestions, setKeyboardSuggestions] = useState([]);
  const activeInput = useRef(null);
  // Request counter per tool: a slow older reply must not overwrite a newer one.
  const latestRequest = useRef({});
  const current = TOOLS.find(t => t.name === active);
  const id = toolId[active];

  function go(name) {
    setActive(name);
    setKeyboardOpen(false);
    try { localStorage.setItem("demo-tool", name); } catch {}
    window.scrollTo?.(0, 0);
  }
  function change(key, value) { setValues(v => ({ ...v, [key]: value })); }
  // Call one API endpoint for tool `key` and store the reply, error and busy flag under that key.
  async function run(key, endpoint, body) {
    const ticket = (latestRequest.current[key] || 0) + 1;
    latestRequest.current[key] = ticket;
    setBusy(v => ({ ...v, [key]: true }));
    setErrors(v => ({ ...v, [key]: "" }));
    try {
      const result = await request(endpoint, body);
      if (latestRequest.current[key] === ticket) {
        setOutputs(v => ({ ...v, [key]: result }));
        setTranslations(v => ({ ...v, [key]: [] }));
      }
    } catch (error) {
      if (latestRequest.current[key] === ticket) setErrors(v => ({ ...v, [key]: error.message }));
    } finally {
      if (latestRequest.current[key] === ticket) setBusy(v => ({ ...v, [key]: false }));
    }
  }
  // Translate the sentences currently shown for Sentences ("seg") or Corpus search ("cs").
  // The server limits one request to 40 sentences.
  async function translate(key) {
    const nodes = key === "seg" ? outputs.seg?.sentences.map(s => s.text) : outputs.cs?.hits.map(h => h.text);
    if (!nodes?.length) { setErrors(v => ({ ...v, [key]: "Run this tool before translating." })); return; }
    const ticket = latestRequest.current[key];          // a new run replaces the sentences being translated
    setBusy(v => ({ ...v, [`${key}-translate`]: true }));
    setErrors(v => ({ ...v, [key]: "" }));
    try {
      const result = await request("translate", { sentences: nodes.slice(0, 40) });
      if (latestRequest.current[key] === ticket) {
        setTranslations(v => ({ ...v, [key]: result.translations }));
        setTranslationModel(result.model || "");
      }
    } catch (error) { if (latestRequest.current[key] === ticket) setErrors(v => ({ ...v, [key]: error.message })); }
    finally { setBusy(v => ({ ...v, [`${key}-translate`]: false })); }
  }
  // Autocomplete asks the server 300 ms after the user stops typing, not on every key.
  useEffect(() => {
    if (active !== "Autocomplete") return;
    const timer = setTimeout(() => run("ac", "complete", { text: values.ac }), 300);
    return () => clearTimeout(timer);
  }, [values.ac, active]);
  // While the keyboard is open, show next-word suggestions for the text left of the cursor.
  useEffect(() => {
    if (!keyboardOpen || !activeInput.current) return;
    const input = activeInput.current;
    const timer = setTimeout(() => request("complete", { text: input.value.slice(0, input.selectionStart ?? input.value.length) })
      .then(r => setKeyboardSuggestions(r.suggestions.slice(0, 8).filter(s => s.word !== "<NUM>")))
      .catch(() => setKeyboardSuggestions([])), 250);
    return () => clearTimeout(timer);
  }, [values, keyboardOpen, active]);
  // Type a keyboard key into the focused box at the cursor (or delete one character).
  function insertKey(text, backspace = false, replaceWord = false) {
    const input = activeInput.current;
    if (!input) return;
    const key = input.dataset.field;
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? start;
    let from = backspace && start === end ? Math.max(0, start - 1) : start;
    if (replaceWord) {                                // a suggestion completes the word being typed
      const partial = input.value.slice(0, start).match(/\S+$/);
      if (partial) from = start - partial[0].length;
    }
    const next = input.value.slice(0, from) + text + input.value.slice(end);
    change(key, next);
    requestAnimationFrame(() => { input.focus(); input.setSelectionRange(from + text.length, from + text.length); });
  }
  // A Field bound to values[key]; it also remembers which box the keyboard should type into.
  function field(key, label, multiline = false, onSubmit) {
    return <Field label={label} multiline={multiline} onSubmit={onSubmit} value={values[key]} onChange={v => change(key, v)} onFocus={e => { activeInput.current = e.target; }}
      inputRef={el => { if (el) { el.dataset.field = key; if (!activeInput.current || !document.contains(activeInput.current)) activeInput.current = el; } }} />;
  }
  // The inputs and buttons for the active tool; go.<id> sends that tool's request.
  function controls() {
    const running = busy[id];
    const translating = busy[`${id}-translate`];
    const go = {
      lang: () => run(id, "langid", { text: values.lang }),
      seg: () => run(id, "segment", { text: values.seg }),
      cs: () => run(id, "search", { word: values.cs }),
      tok: () => run(id, "tokenize", { text: values.tok }),
      sim: () => run(id, "similar", { word: values.sim }),
      ana: () => run(id, "similar", { word: "", a: values.a, b: values.b, c: values.c }),
      gen: () => run(id, "generate", { prompt: values.gen, temperature: values.temperature }),
      ner: () => run(id, "ner", { text: values.ner })
    };
    const translateButton = <button className="secondary" disabled={translating || running} onClick={() => translate(id)}>{translating ? "Translating…" : "Translate to English"}</button>;
    switch (id) {
      case "lang": return <>{field("lang", "Text to check, one paragraph per line", true)}<button className="primary" disabled={running} onClick={go.lang}>Check</button></>;
      case "seg": return <>{field("seg", "Text to split", true)}<div className="actions"><button className="primary" disabled={running} onClick={go.seg}>Split</button>{translateButton}</div></>;
      case "cs": return <>{field("cs", "Word to search", false, go.cs)}<div className="actions"><button className="primary" disabled={running} onClick={go.cs}>Search</button>{translateButton}</div></>;
      case "tok": return <>{field("tok", "Konkani sentence", false, go.tok)}<button className="primary" disabled={running} onClick={go.tok}>Tokenise</button></>;
      case "ac": return <>{field("ac", "Start typing in Konkani")}</>;
      case "sim": return <>{field("sim", "Find neighbours of", false, go.sim)}<button className="primary" disabled={running} onClick={go.sim}>Find neighbours</button><div className="analogy"><p className="detail">Or try an analogy: A is to B as C is to…</p>{field("a", "A", false, go.ana)}{field("b", "B", false, go.ana)}{field("c", "C", false, go.ana)}<button className="secondary" disabled={running} onClick={go.ana}>Solve analogy</button></div></>;
      case "gen": return <>{field("gen", "Opening words", false, go.gen)}<div className="actions"><label className="slider">Temperature <input type="range" min=".3" max="1.5" step=".1" value={values.temperature} onChange={e => change("temperature", e.target.value)} /><output>{values.temperature}</output></label><button className="primary" disabled={running} onClick={go.gen}>Generate 3</button></div></>;
      case "ner": return <>{field("ner", "Text to analyse", true)}<p className="detail">Labels: person (PER), place (LOC), organisation (ORG), other (MISC), date (DATE).</p><button className="primary" disabled={running} onClick={go.ner}>Find names</button></>;
    }
  }
  // Clicking an autocomplete suggestion replaces the half-typed word and adds a space.
  function pickWord(word) {
    // `change` stores a value, not an updater function, so compute the new text here.
    const v = values.ac;
    change("ac", (/\s$/.test(v) || !v ? v : v.replace(/\S+$/, "")) + word + " ");
    requestAnimationFrame(() => { const input = activeInput.current; if (input?.dataset.field === "ac") { input.focus(); input.setSelectionRange(input.value.length, input.value.length); } });
  }
  // Page layout: header, side menu, then the Overview or the active tool page, then the keyboard.
  return <div className="app">
    <header className="masthead"><button className="brand" onClick={() => go("Overview")} aria-label="Konkani NLP overview"><span className="monogram" lang="kok">कों</span><span><strong>Konkani NLP</strong><small>Corpus & language tools</small></span></button><span className="local-note">Local demo <span aria-hidden="true">·</span> your text stays on this computer</span></header>
    <div className="layout"><nav className="site-nav" aria-label="Explore the project"><div className="nav-group"><p>Project</p><button className={active === "Overview" ? "selected" : ""} aria-current={active === "Overview" ? "page" : undefined} onClick={() => go("Overview")}>Overview</button><button className={active === "Project report" ? "selected" : ""} aria-current={active === "Project report" ? "page" : undefined} onClick={() => go("Project report")}>Project report</button><button className={active === "Architecture" ? "selected" : ""} aria-current={active === "Architecture" ? "page" : undefined} onClick={() => go("Architecture")}>Architecture</button></div>{["Read the corpus", "Explore the models"].map(group => <div className="nav-group" key={group}><p>{group}</p>{TOOLS.filter(t => t.group === group).map(t => <button key={t.name} className={active === t.name ? "selected" : ""} aria-current={active === t.name ? "page" : undefined} onClick={() => go(t.name)}>{t.name}</button>)}</div>)}</nav>
      <main id="main">{active === "Overview" ? <Overview go={go} /> : active === "Project report" ? <Report /> : active === "Architecture" ? <Architecture /> : <div className="tool-page" key={active}>
        <p className="eyebrow">{current.group}</p><h1>{current.title}</h1><p className="standfirst">{current.intro}</p>
        <div className="tool-layout"><div className="tool-work"><div className="workspace">{controls()}</div>{busy[id] && <p role="status" className="detail">Working… the first run may load a model.</p>}{errors[id] && <p role="alert" className="error">{errors[id]}</p>}<Result id={id} data={outputs[id]} translations={translations[id]} translationModel={translationModel} onSelect={pickWord} /></div><aside className="tool-note"><h2>About this tool</h2><p>{current.detail}</p>{id === "lang" && <p>“Konkani” means this paragraph passed the corpus filter with Konkani markers. “Uncertain” means it passed without language markers. A passed result is not proof that every word is Konkani.</p>}</aside></div>
      </div>}</main></div>
    {current && <button className="keyboard-toggle" aria-expanded={keyboardOpen} aria-controls="keyboard" onClick={() => setKeyboardOpen(!keyboardOpen)}>{keyboardOpen ? "Close keyboard" : "Konkani keyboard"}</button>}
    {current && keyboardOpen && <div className="keyboard" id="keyboard" role="group" aria-label="Konkani on-screen keyboard" onMouseDown={e => { if (e.target.closest("button")) e.preventDefault(); }}><div className="keyboard-suggestions" aria-label="Word suggestions"><span>Suggestions</span>{keyboardSuggestions.length === 0 && <small>Type in a box above; likely next words appear here.</small>}{keyboardSuggestions.map((s, i) => <button type="button" key={i} onClick={() => insertKey(s.word + " ", false, true)} className="deva">{s.word}</button>)}</div>{[
      ["Vowels", "अ आ इ ई उ ऊ ऋ ए ऐ ओ औ ॲ ऑ"],
      ["Vowel signs", "ा ि ी ु ू ृ े ै ो ौ ॅ ॉ ं ँ ः ् ़"],
      ["Consonants", "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल ळ व श ष स ह क्ष ज्ञ त्र श्र ऱ्"],
      ["Numbers and punctuation", "० १ २ ३ ४ ५ ६ ७ ८ ९ । ॥ , . ? ! : “ ”"]
    ].map(([label, chars]) => <div className="key-row" key={label}><span>{label}</span><div>{chars.split(" ").map((c, i) => <button type="button" className="deva" key={i} onClick={() => insertKey(c)}>{/^[ािीुूृेैोौॅॉंँः़्]$/.test(c) ? "◌" + c : c}</button>)}</div></div>)}<div className="key-row"><div><button onClick={() => insertKey("", true)}>Delete</button><button onClick={() => insertKey(" ")}>Space</button><button onClick={() => insertKey(activeInput.current?.tagName === "TEXTAREA" ? "\n" : " ")}>Enter</button></div></div></div>}
  </div>;
}
