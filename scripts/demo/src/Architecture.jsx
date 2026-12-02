import React from "react";

const pipeline = [
  {
    number: "01",
    title: "Collect source text",
    detail: "Newspaper issues, books, LDC-IL samples, a textbook, Wikipedia and Konkani web collections.",
    output: "Original files stay in data/raw/"
  },
  {
    number: "02",
    title: "Extract text",
    detail: "OCR reads scanned pages; parsers extract digital sources. Text is brought into a common UTF-8 format.",
    output: "data/interim/iter0"
  },
  {
    number: "03",
    title: "Clean and repair",
    detail: "Normalise Unicode, remove page junk and boilerplate, fix OCR spacing, and rebuild paragraphs across wrapped lines.",
    output: "Iteration 1"
  },
  {
    number: "04",
    title: "Check language and text quality",
    detail: "Marker words help filter Marathi and Hindi; rules also remove malformed OCR and number-heavy tables.",
    output: "Iteration 2"
  },
  {
    number: "05",
    title: "Remove duplicates",
    detail: "Exact repeated paragraphs and near-duplicate documents are removed to prevent repeated content dominating counts.",
    output: "Iteration 3: 15.35M tokens"
  },
  {
    number: "06",
    title: "Analyse and split sentences",
    detail: "Measure vocabulary and lengths, then split paragraphs while protecting abbreviations, initials and decimals.",
    output: "657K types · 1.52M sentences"
  },
  {
    number: "07",
    title: "Make model data splits",
    detail: "Assign whole documents to train, development and test sets; remove long exact sentence repeats across splits.",
    output: "data/splits/{train,dev,test}.txt"
  }
];

function PipelineStep({ number, title, detail, output }) {
  return <li className="architecture-step">
    <span className="architecture-step-number" aria-hidden="true">{number}</span>
    <div className="architecture-node">
      <div className="architecture-node-heading"><h3>{title}</h3><span>{output}</span></div>
      <p>{detail}</p>
    </div>
  </li>;
}

export default function Architecture() {
  return <div className="architecture-page">
    <p className="eyebrow">Project map</p>
    <h1>From source text to language tools</h1>
    <p className="standfirst">Follow the work in order: first build a dependable Konkani corpus, then train and evaluate models, then make selected tools usable in the local demo.</p>

    <section className="architecture-section" aria-labelledby="corpus-pipeline-title">
      <div className="architecture-section-heading">
        <div><p className="chapter">Stage 1 · Corpus</p><h2 id="corpus-pipeline-title">Build the data foundation</h2></div>
        <span className="architecture-status">Complete</span>
      </div>
      <ol className="architecture-pipeline">
        {pipeline.map(step => <PipelineStep key={step.number} {...step} />)}
      </ol>
      <p className="architecture-note">The text moves through <code>scripts/run_phase1.sh</code>. Each iteration is kept separately so the team can inspect what each cleaning pass changed.</p>
    </section>

    <section className="architecture-section" aria-labelledby="model-stages-title">
      <div className="architecture-section-heading">
        <div><p className="chapter">Stages 2–3 · Models</p><h2 id="model-stages-title">Two research branches use the same splits</h2></div>
        <span className="architecture-status">Experiments run</span>
      </div>
      <div className="architecture-branches">
        <article className="architecture-branch phase-two">
          <p className="architecture-branch-label">Phase 2</p>
          <h3>Represent words and predict sequences</h3>
          <ul>
            <li><b>Tokenisers:</b> compare whole words with BPE and Unigram subword pieces.</li>
            <li><b>Language models:</b> compare n-gram context and smoothing methods.</li>
            <li><b>Embeddings:</b> learn word vectors with Word2Vec, FastText and GloVe.</li>
          </ul>
          <p className="architecture-result">Current highlights: FastText similarity 0.469; modified Kneser–Ney 4-gram PPL 481.</p>
        </article>
        <article className="architecture-branch phase-three">
          <p className="architecture-branch-label">Phase 3</p>
          <h3>Try neural models and find names</h3>
          <ul>
            <li><b>Neural language models:</b> compare FFNN, LSTM and Transformer against n-gram baselines.</li>
            <li><b>NER:</b> build guidelines, a small silver set, and gazetteer/rule and CRF baselines.</li>
          </ul>
          <p className="architecture-result">Current highlights: Transformer PPL 806; NER baseline F1 about 0.49 on unverified silver labels.</p>
        </article>
      </div>
      <p className="architecture-note">Perplexity values depend on what the model predicts. In particular, the word n-gram score maps unknown words to <code>&lt;UNK&gt;</code>, so do not compare it directly with open-vocabulary subword scores.</p>
    </section>

    <section className="architecture-section" aria-labelledby="demo-layer-title">
      <div className="architecture-section-heading">
        <div><p className="chapter">Stage 4 · Demo</p><h2 id="demo-layer-title">Connect the research to something you can use</h2></div>
        <span className="architecture-status">Local app</span>
      </div>
      <div className="architecture-demo-flow" aria-label="Demo architecture">
        <div><span>01</span><h3>React website</h3><p>Inputs, report, results and the Konkani keyboard.</p></div>
        <div><span>02</span><h3>Python API</h3><p>Runs the selected corpus or model operation on request.</p></div>
        <div><span>03</span><h3>Project data and models</h3><p>Processed sentences, frequency lists, tokenisers, vectors and checkpoints.</p></div>
      </div>
      <p className="architecture-note">English translation is the exception: it uses the outside pretrained IndicTrans2 model. NER labels and several evaluation sets still need human verification.</p>
    </section>
  </div>;
}