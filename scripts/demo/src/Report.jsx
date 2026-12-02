// The "Project report" page: the Phase 1 brief point by point, the work done beyond it,
// and what is still left. Every number is copied from a results file named next to it;
// update both together after a rerun.
import React from "react";
import zipfPlot from "../../../results/plots/zipf.png";
import heapsPlot from "../../../results/plots/heaps.png";
import coveragePlot from "../../../results/plots/coverage.png";
import sentencePlot from "../../../results/plots/sentence_length.png";
import wordPlot from "../../../results/plots/word_length.png";

// A small table: rows of cells, first row is the header.
function Table({ rows, caption }) {
  const [head, ...body] = rows;
  return <div className="table-wrap"><table>{caption && <caption>{caption}</caption>}<thead><tr>{head.map((c, i) => <th key={i}>{c}</th>)}</tr></thead><tbody>{body.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody></table></div>;
}

function Figure({ src, alt, summary, meaning }) {
  return <figure className="report-figure"><img src={src} alt={alt} loading="lazy" /><figcaption><span>{summary}</span><span>{meaning}</span></figcaption></figure>;
}

// One point of the Phase 1 brief: what was asked, what we did, and the evidence.
function Point({ n, title, asked, children }) {
  return <section className="brief-point" id={`point-${n}`}>
    <p className="chapter">Point {n}</p>
    <div><h3>{title}</h3><p className="asked"><b>Asked:</b> {asked}</p><div className="done">{children}</div></div>
  </section>;
}

export default function Report() {
  return <div className="report">
    <p className="eyebrow">Project report</p>
    <h1>Phase 1, point by point</h1>
    <p className="standfirst">What the Phase 1 brief asked for, what we did for each point, the extra work done beyond it, and what is left.</p>

    {/* results/corpus_statistics.txt, results/length_analysis.txt */}
    <div className="corpus-figures report-figures" aria-label="Final corpus">
      <div><strong>15,350,444</strong><span>tokens (corpus size)</span></div>
      <div><strong>657,466</strong><span>types (unique words)</span></div>
      <div><strong>1,522,873</strong><span>sentences, one per line</span></div>
      <div><strong>14,735</strong><span>documents with text after cleaning (21,697 collected)</span></div>
    </div>

    <h2 className="report-heading">The Phase 1 brief</h2>

    <Point n="1" title="Language" asked="Choose an Indian language, preferably a mother tongue; avoid English.">
      <p>Konkani written in Devanagari, the official script of Konkani in Goa.</p>
    </Point>

    <Point n="2" title="Team" asked="Teams of four, working on the chosen language throughout.">
      <p>Four members: Rohith S Panchamukhi, Rohith Kumar L, Rahul A S and Rohan S.</p>
    </Point>

    <Point n="3" title="Collect a large corpus and convert it to plain text" asked="Remove tags and headers, extract text from PDF or Word, check with file, convert to UTF-8 (iconv) and to LF line ends (dos2unix).">
      {/* docs/data_cleaning_log.md, results/document_audit.csv (tokens after cleaning) */}
      <Table caption="Sources (tokens after all cleaning)" rows={[
        ["Source", "How we got it", "Documents collected", "Tokens"],
        ["Bhaangarbhuin daily e-paper, 573 issues", "Page PDFs downloaded and read with Tesseract OCR", "573", "9,042,690"],
        ["Sangraha (AI4Bharat) web text", "Konkani subset downloaded", "14,491", "2,311,026"],
        ["FineWeb-2 web text", "Konkani subset downloaded", "5,820", "2,333,833"],
        ["Konkani Wikipedia", "Dump parsed, wiki markup removed (2,779 articles)", "20 shards", "1,078,045"],
        ["IndicMonoDoc web text", "Konkani subset downloaded", "773", "189,603"],
        ["Literature, culture and history books", "OCR of 15 books + 4 LDC-IL files", "19", "390,075"],
        ["NCERT Konkani textbook", "OCR at 300 dpi", "1", "5,172"]
      ]} />
      <p><code>scripts/extract_text.py</code> strips Wikipedia markup, removes the BOM and turns CRLF into LF. <code>scripts/clean_text.py</code> unescapes HTML entities and applies Unicode NFC. This is the job of <code>iconv</code> and <code>dos2unix</code>, done in Python so it runs the same on Linux and Windows. Raw files are never changed.</p>
      <p>Check: <code>file data/processed/combined/konkani_devanagari_clean.txt</code> prints <code>Unicode text, UTF-8 text</code>.</p>
    </Point>

    <Point n="4" title="Type-token analysis" asked="Count tokens (corpus size) and types, count each type and sort by frequency.">
      {/* results/corpus_statistics.txt */}
      <Table rows={[
        ["Measure", "Value"],
        ["Tokens (corpus size)", "15,350,444"],
        ["Types", "657,466"],
        ["Type-token ratio", "0.0428"],
        ["Hapax legomena (words seen once)", "342,830 (52.1% of types)"],
        ["Most frequent words", "<NUM> 459,954 · आनी 346,263 · ह्या 122,791 · आसा 103,428 · खातीर 97,079"]
      ]} />
      <p>The full frequency-sorted list is in <code>results/word_frequencies.csv</code>.</p>
      <Figure src={zipfPlot} alt="Zipf plot: word frequency against rank on log scales" summary="Word frequency by rank (fitted slope −1.023)." meaning="A few words dominate; most occur rarely." />
    </Point>

    <Point n="5" title="Coverage analysis" asked="How many types are needed for 10%, 25%, 50%, 90%, 95% coverage.">
      {/* results/coverage_analysis.csv */}
      <Table rows={[
        ["Coverage of tokens", "Types needed", "Share of vocabulary"],
        ["10%", "13", "0.002%"], ["25%", "132", "0.02%"], ["50%", "1,095", "0.17%"],
        ["75%", "8,014", "1.2%"], ["90%", "49,114", "7.5%"], ["95%", "143,459", "21.8%"], ["99%", "503,962", "76.7%"]
      ]} />
      <Figure src={coveragePlot} alt="Coverage curve: share of tokens covered against number of types" summary="Token share covered by the most frequent word types." meaning="The flat tail shows that many rare types add only small coverage gains." />
    </Point>

    <Point n="6" title="Observations and inferences" asked="Make critical observations yourself and draw inferences.">
      <ul>
        <li>Just 13 words cover 10% of all text, but 95% coverage needs 143,459 words. A few function words dominate and the tail is very long.</li>
        <li>52% of types appear only once. Cleaning barely changed this, so most are real inflected forms, not noise: Konkani adds case endings to words.</li>
        <li>The vocabulary keeps growing with corpus size (Heaps' law, β = 0.705), so more text will still bring new words.</li>
        <li>Numbers are the most frequent "word"; we keep them as <code>&lt;NUM&gt;</code> so dates and amounts stay in sentences.</li>
        <li>The most common OCR error is a dropped anusvara (ं). We measured OCR errors against reference text instead of guessing (see below).</li>
      </ul>
      <p>All observations, per iteration, are written up in <code>docs/report.md</code> and <code>docs/data_cleaning_log.md</code>.</p>
      <Figure src={heapsPlot} alt="Heaps plot: vocabulary size against corpus size" summary="Distinct word types discovered as corpus tokens accumulate." meaning="The rising curve shows that more text still adds vocabulary." />
    </Point>

    <Point n="7" title="Clean and repeat" asked="Deal with punctuation, special characters, other languages, spelling errors and numbers, then repeat the analysis.">
      {/* docs/data_cleaning_log.md, results/iter0..2 and results/ */}
      <Table caption="The analysis repeated after every cleaning pass" rows={[
        ["Pass", "Tokens", "Types", "Devanagari", "Latin and other"],
        ["0 raw (encoding fixed only)", "20,540,127", "952,698", "81.36%", "14.32%"],
        ["1 normalised, junk removed", "16,904,857", "686,881", "96.04%", "0.00%"],
        ["2 Konkani only", "16,471,984", "657,564", "96.92%", "0.00%"],
        ["3 duplicates removed (final)", "15,350,444", "657,466", "97.00%", "0.00%"]
      ]} />
      <p>Pass 1 removes OCR junk lines, page numbers, publisher boilerplate, repeated headers, and English or other-script words. When counting, punctuation is not a token and every number counts as <code>&lt;NUM&gt;</code>. Pass 2 drops Marathi and Hindi paragraphs using common marker words of each language. Pass 3 removes exact and near-duplicate paragraphs.</p>
    </Point>

    <Point n="8" title="Sentence segmentation" asked="Split paragraphs into sentences, one per line, keeping in mind that . and । have other uses.">
      {/* results/segmentation_eval.txt, results/segmentation_eval_heldout.txt */}
      <p>Rules in <code>scripts/segment_sentences.py</code> split on । . ? ! but protect abbreviations (डॉ.), initials, decimals (3.5), list numbers and newspaper datelines (मडगांव:). Output: <code>sentences.txt</code>, one sentence per line, 1,522,873 lines.</p>
      <Table caption="Checked against hand-marked sentence boundaries" rows={[
        ["Test set", "Boundaries", "Precision", "Recall", "F1"],
        ["Development", "100", "0.990", "0.980", "0.985"],
        ["Held-out", "310", "0.984", "0.997", "0.990"]
      ]} />
    </Point>

    <Point n="9" title="Sentence and word length analysis" asked="Analyse sentence and word lengths and plot graphs.">
      {/* results/length_analysis.txt */}
      <p>Sentences: mean 10.08 words, median 8, 95% are 24 words or shorter. Web text has the longest sentences (mean 11.55), literature the shortest (6.91).</p>
      <p>Words: mean 5.68 characters, or 3.04 written syllables (aksharas), counted over running text.</p>
      <div className="figure-pair">
        <Figure src={sentencePlot} alt="Histogram of sentence lengths in words" summary="Sentence token counts compared across source domains." meaning="The curves compare distribution shapes, not corpus sizes." />
        <Figure src={wordPlot} alt="Histogram of word lengths in characters and aksharas" summary="Word lengths measured in code points and written aksharas." meaning="Token-weighted bars count occurrences; type-weighted bars count each spelling once." />
      </div>
    </Point>

    <Point n="10" title="Detailed report" asked="A detailed report of all the steps.">
      <p><code>docs/report.md</code> is generated from the results files by <code>scripts/build_report.py</code>, so its numbers always match the latest run. <code>docs/data_cleaning_log.md</code> explains every cleaning rule. A separate explainer PDF covers each component: the idea, how we used it, and the code.</p>
    </Point>

    <h2 className="report-heading">Done beyond the Phase 1 brief</h2>
    <div className="extra-grid">
      <section><h3>On the corpus</h3><ul>
        {/* results/ocr_quality/summary.txt, epaper_summary.txt */}
        <li>OCR quality measured. On a book, against the LDC-IL typed text: 4.77% of characters and 17.86% of words wrong. On stored e-paper text, against an AI-made reference still to be team-checked: 1.06% and 4.43%.</li>
        <li>Automatic Konkani check against Marathi and Hindi.</li>
        <li>Near-duplicate removal (MinHash) as well as exact duplicates.</li>
        <li>Zipf and Heaps law fits; statistics per domain.</li>
        <li>Survival of every document through every pass recorded (<code>document_audit.csv</code>).</li>
      </ul></section>
      <section><h3>Ready for the next phase</h3><ul>
        {/* results/split_summary.json, results/phase2/tokenizer_eval.csv */}
        <li>Train / dev / test split by document: 12.39M / 1.41M / 1.30M tokens. Sentences of 8+ words that also appear in training were removed from dev and test.</li>
        <li>Subword tokenisers (BPE and Unigram, 8k–32k pieces). Unigram 16k uses 1.34 pieces per word.</li>
      </ul></section>
      <section><h3>Language models</h3><ul>
        {/* results/phase2/ngram_perplexity.csv, results/phase3/extended/comparison.csv */}
        <li>Word n-gram models with five smoothing methods (Laplace, add-k, Katz, Kneser-Ney, modified Kneser-Ney). Best: modified Kneser-Ney 4-gram, test perplexity 481.</li>
        <li>Neural models on the same subword units, trained on a GPU. Test perplexity per word: Transformer 806, LSTM 981, n-gram 5-gram 894. The Transformer beats the n-gram.</li>
      </ul><p className="detail">The 481 counts unknown words as one symbol, so it is not directly comparable with 806.</p></section>
      <section><h3>Word embeddings and names</h3><ul>
        {/* results/phase2/embedding_eval.csv, results/phase3/ner_scores.csv */}
        <li>word2vec (CBOW, skip-gram), FastText and GloVe. Best is FastText: similarity correlation 0.469, 39.8% of analogies right.</li>
        <li>Named-entity recognition started: annotation guidelines, a 300-sentence silver set, and a gazetteer baseline with F1 0.49.</li>
      </ul></section>
      <section><h3>Engineering</h3><ul>
        <li>This website: every tool runs on our own corpus and models (only the English translation uses an outside model, IndicTrans2).</li>
        <li>One script reruns the whole pipeline; tests for the website and the scripts.</li>
        <li>Everything on GitHub; the copyrighted text itself is kept out.</li>
      </ul></section>
    </div>

    <h2 className="report-heading">Evidence behind key decisions</h2>
    <p className="detail">These figures come from the latest scale-up results. They show what the experiments support, plus the limits to keep in mind.</p>
    <Table caption="Test results translated into project decisions" rows={[
      ["Test and result", "What it supports", "Caveat"],
      ["OCR: book CER 4.77%, WER 17.86%; selected e-paper sample CER 1.06%, WER 4.43%.", "OCR text is usable for corpus work, but needs quality checks and cleaning.", "The book uses LDC-IL typed reference; the e-paper reference was AI-transcribed and covers 902 words, so these rates are not directly comparable."],
      ["Corpus audit: 1.0% non-Konkani in a 200-paragraph sample. Segmentation: held-out F1 0.990 on 310 boundaries.", "The language filter and sentence rules are promising enough to build the model splits.", "Both audit and segmentation labels were AI-drafted; team verification is still needed."],
      ["Word vocabulary misses 3.18% of test tokens. BPE-32k has 1.24 pieces per word and zero unknown pieces on test.", "Subword units handle unseen forms better than whole-word vocabularies; BPE-32k is the least-splitting tested option.", "Fertility measures sequence length, not downstream model quality. The neural LMs use Unigram-16k."],
      ["Word test PPL: mKN 4-gram 481; KN 485; Katz 566; add-k 31,988; Laplace 116,997.", "Modified Kneser-Ney is the strongest tested word n-gram baseline; additive smoothing performs poorly here.", "Word models map OOV words to one <UNK> token, making their PPL optimistic for unseen spellings."],
      ["With vocabulary fixed, trigram PPL falls from 1,373 at 10% of train data to 509 at 100%.", "More training text still improves the n-gram model; the curve has not flattened.", "The subsets follow document order and are not domain-balanced."],
      ["FastText: similarity Spearman ρ 0.469 and analogy accuracy 39.8%; skip-gram ρ 0.430 and 36.4%.", "FastText is the best overall embedding choice in these evaluations, especially for inflected and noisy forms.", "The test sets contain 213 similarity pairs and 118 analogies; they were AI-drafted and need human review."],
      ["Extended neural LM per-word PPL: Transformer 806; subword mKN 5-gram 894; LSTM 981.", "The trained Transformer is the strongest tested language model on the shared subword setup.", "This is the GPU-trained run. Do not compare directly with the word mKN 4-gram PPL of 481, which predicts a different unknown-word event."],
      ["NER gazetteer baseline: F1 0.494, precision 0.786, recall 0.361.", "The baseline can help pre-annotate names, but improving recall needs more labelled examples.", "Scores use an AI-generated silver test set, not human-verified gold labels; treat them as provisional."]
    ]} />

    <h2 className="report-heading">Remaining work</h2>
    <ul className="remaining">
      <li><b>Gold NER data.</b> Hand-label about 2,000 sentences across the four of us and measure agreement (Cohen's κ).</li>
      <li><b>Better NER models.</b> CRF and BiLSTM-CRF with our FastText vectors, then fine-tune MuRIL or IndicBERT.</li>
      <li><b>Character-level LSTM.</b> Retrain it; the CPU run stopped too early to be useful.</li>
      <li><b>More data.</b> IndicCorp v2 Konkani, once access is granted.</li>
      <li><b>Team checks.</b> The AI-drafted gold sets (segmentation, OCR reference, word similarity) still need a team review.</li>
    </ul>
  </div>;
}
