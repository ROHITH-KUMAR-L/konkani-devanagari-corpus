// @vitest-environment jsdom
// Page tests: render <App /> in a fake browser (jsdom) with fetch stubbed, click like a user,
// and check what the page shows. Run: cd scripts/demo && npm test
import React from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App, { entitySpans, highlight } from "./App";

// jsdom has no real localStorage or scrolling, so replace them with no-ops.
beforeEach(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} });
  vi.stubGlobal("scrollTo", () => {});
  window.scrollTo = () => {};
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

test("opens with the corpus story and offers every live tool without phase navigation", () => {
  render(<App />);
  expect(screen.getByRole("heading", { name: /a living record of konkani/i })).toBeTruthy();
  expect(screen.getByText(/15.35 million words/i)).toBeTruthy();
  for (const name of ["Language check", "Sentences", "Corpus search", "Tokenisers", "Autocomplete", "Similar words", "Generate", "Names (NER)"]) {
    expect(screen.getByRole("button", { name })).toBeTruthy();
  }
  expect(screen.queryByText(/phase [123]/i)).toBeNull();
  expect(screen.queryByRole("button", { name: "Konkani keyboard" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Language check" }));
  expect(screen.getByRole("button", { name: "Konkani keyboard" })).toBeTruthy();
});

test("project report lists every Phase 1 point, the extra work and what is left", () => {
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Project report" }));
  expect(screen.getByRole("heading", { name: /phase 1, point by point/i })).toBeTruthy();
  for (let n = 1; n <= 10; n++) expect(screen.getByText(`Point ${n}`)).toBeTruthy();
  expect(screen.getByRole("heading", { name: /done beyond the phase 1 brief/i })).toBeTruthy();
  expect(screen.getByRole("heading", { name: /remaining work/i })).toBeTruthy();
  expect(screen.getAllByText("15,350,444").length).toBeGreaterThan(0);
  expect(screen.getByText("A few words dominate; most occur rarely.")).toBeTruthy();
  expect(screen.getByText("The rising curve shows that more text still adds vocabulary.")).toBeTruthy();
  expect(screen.getByText("The curves compare distribution shapes, not corpus sizes.")).toBeTruthy();
  expect(screen.getByText("Token-weighted bars count occurrences; type-weighted bars count each spelling once.")).toBeTruthy();
});

test("architecture tab explains the corpus pipeline, model branches and demo flow", () => {
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Architecture" }));
  expect(screen.getByRole("heading", { name: /from source text to language tools/i })).toBeTruthy();
  expect(screen.getByRole("heading", { name: /build the data foundation/i })).toBeTruthy();
  expect(screen.getByText("Remove duplicates")).toBeTruthy();
  expect(screen.getByRole("heading", { name: /two research branches use the same splits/i })).toBeTruthy();
  expect(screen.getByRole("heading", { name: /connect the research to something you can use/i })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Architecture" }).getAttribute("aria-current")).toBe("page");
});

test("project report connects current test results to decisions and caveats", () => {
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Project report" }));
  expect(screen.getByRole("heading", { name: /evidence behind key decisions/i })).toBeTruthy();
  expect(screen.getByText(/BPE-32k has 1.24 pieces per word/)).toBeTruthy();
  expect(screen.getByText(/FastText: similarity Spearman/)).toBeTruthy();
  expect(screen.getByText(/AI-generated silver test set/)).toBeTruthy();
});

test("labels a rejected Marathi result Non-Konkani without losing its diagnostic", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ paragraphs: [{ text: "मी आज घरी आहे", label: "Marathi", kept: false, konkani: 0, marathi: 2, hindi: 0, tokens: 4, invalid: 0, deva: 100 }] })
  }));
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Language check" }));
  fireEvent.click(screen.getByRole("button", { name: "Check" }));
  await waitFor(() => expect(screen.getByText("Non-Konkani")).toBeTruthy());
  expect(screen.getByText(/Marathi markers: 2/)).toBeTruthy();
});

test("does not claim that an accepted paragraph with no markers was verified", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ paragraphs: [{ text: "unknown", label: "Konkani (no markers)", kept: true, konkani: 0, marathi: 0, hindi: 0, tokens: 1, invalid: 0, deva: 0 }] })
  }));
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Language check" }));
  fireEvent.click(screen.getByRole("button", { name: "Check" }));
  await waitFor(() => expect(screen.getByText("Uncertain")).toBeTruthy());
  expect(screen.getByText(/No language markers found/)).toBeTruthy();
});

test("shows analogy answers without describing a missing word vector", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: true, json: async () => ({ analogy: [{ word: "धूव", sim: 0.43 }] })
  }));
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Similar words" }));
  fireEvent.click(screen.getByRole("button", { name: "Solve analogy" }));
  await waitFor(() => expect(screen.getByText("धूव")).toBeTruthy());
  expect(screen.queryByText("Vector built from character pieces")).toBeNull();
});

const json = body => ({ ok: true, status: 200, json: async () => body });

test("picking an autocomplete suggestion replaces the word being typed", async () => {
  const fetch = vi.fn().mockResolvedValue(json({ suggestions: [{ word: "सरकारान", score: 0.5 }], prefix: "सर", backoff: ["bigram"] }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Autocomplete" }));
  const input = screen.getByLabelText("Start typing in Konkani");
  fireEvent.change(input, { target: { value: "गोंय सर" } });
  fireEvent.click(await screen.findByRole("button", { name: /सरकारान/ }));
  expect(input.value).toBe("गोंय सरकारान ");
});

test("Enter in a single-line field runs the tool", async () => {
  const fetch = vi.fn().mockResolvedValue(json({ word: "गोंय", rank: 5, count: 9, sentences_total: 1, corpus_sentences: 10, hits: [{ doc: "d1", text: "गोंयांत गोंय आसा" }] }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Corpus search" }));
  fireEvent.keyDown(screen.getByLabelText("Word to search"), { key: "Enter" });
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/search", expect.anything()));
  const mark = await screen.findByText("गोंय", { selector: "mark" });
  expect(mark.parentElement.textContent).toBe("गोंयांत गोंय आसा");
});

test("translations show their source model and the button reports progress", async () => {
  let finish;
  const fetch = vi.fn((url) => url === "/api/translate"
    ? new Promise(resolve => { finish = () => resolve(json({ translations: ["It rained."], model: "ai4bharat/x" })); })
    : Promise.resolve(json({ sentences: [{ text: "पावस पडलो.", tokens: 2, aksharas: [] }] })));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Sentences" }));
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  await screen.findByText("पावस पडलो.");
  fireEvent.click(screen.getByRole("button", { name: "Translate to English" }));
  const busy = await screen.findByRole("button", { name: "Translating…" });
  expect(busy.disabled).toBe(true);
  finish();
  expect(await screen.findByText("It rained.")).toBeTruthy();
  expect(screen.getByText(/English by ai4bharat\/x/)).toBeTruthy();
});

test("a server reply that is not JSON becomes a readable error", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 502, json: async () => { throw new SyntaxError("bad"); } }));
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Tokenisers" }));
  fireEvent.click(screen.getByRole("button", { name: "Tokenise" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/unexpected reply \(HTTP 502\)/);
});

test("keyboard suggestions complete the partial word instead of appending", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json({ suggestions: [{ word: "भाशण", score: 1 }], prefix: "भा", backoff: [] })));
  vi.stubGlobal("requestAnimationFrame", cb => cb());
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Tokenisers" }));
  const input = screen.getByLabelText("Konkani sentence");
  fireEvent.change(input, { target: { value: "ताणें भा" } });
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
  fireEvent.click(screen.getByRole("button", { name: "Konkani keyboard" }));
  fireEvent.click(await screen.findByRole("button", { name: "भाशण" }));
  expect(input.value).toBe("ताणें भाशण ");
});

test("entity tags are grouped into spans and search matches whole words only", () => {
  const spans = entitySpans([{ t: "प्रमोद", tag: "B-PER" }, { t: "सावंत", tag: "I-PER" }, { t: "आनी", tag: "O" }, { t: "गोंय", tag: "B-LOC" }]);
  expect(spans).toEqual([{ type: "PER", words: ["प्रमोद", "सावंत"] }, { type: null, words: ["आनी"] }, { type: "LOC", words: ["गोंय"] }]);
  expect(highlight("गोंयांत", "गोंय")).toBe("गोंयांत");
  expect(highlight("a (b) c", "(b)")).toHaveLength(3);
});

test("an unavailable translator shows the server's explanation", async () => {
  const message = "English translation is not available on this install (IndicTransToolkit not installed; not supported on Windows)";
  vi.stubGlobal("fetch", vi.fn(url => Promise.resolve(url === "/api/translate"
    ? { ok: false, status: 503, json: async () => ({ error: message }) }
    : json({ sentences: [{ text: "पावस पडलो.", tokens: 2, aksharas: [] }] }))));
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Sentences" }));
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  await screen.findByText("पावस पडलो.");
  fireEvent.click(screen.getByRole("button", { name: "Translate to English" }));
  expect((await screen.findByRole("alert")).textContent).toBe(message);
});
