// @vitest-environment jsdom
import React from "react";
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App, { apiUrl } from "./App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "#overview");
});

function openWorkspace() {
  fireEvent.click(screen.getByRole("button", { name: /Import/ }));
}

test("prepares, reviews, splits, and exposes sentence exports", async () => {
  const fetch = vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status"
      ? { ocr: true, corpus_statistics: true, fasttext: true, tokenizers: true }
      : url === "/api/prepare"
        ? { source: "Pasted text", summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 }, paragraphs: [{ id: 1, text: "हांव घरा वता.", label: "Likely Konkani", tokens: 3, invalid_words: 0, include: true, uncertain: false, markers: { konkani: 1, marathi: 0, hindi: 0 } }] }
        : { sentence_count: 1, token_count: 3, sentences: [{ sent_id: 1, text: "हांव घरा वता.", tokens: 3, aksharas: [] }] }
  }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  openWorkspace();

  fireEvent.change(screen.getByLabelText("Or paste text"), { target: { value: "हांव घरा वता." } });
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  expect(await screen.findByText("Likely Konkani")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Split selected text" }));
  expect(await screen.findByText("Review sentence boundaries")).toBeTruthy();
  expect(screen.getByText("Download sentences .txt")).toBeTruthy();
  expect(screen.getByText("Download sentence table .tsv")).toBeTruthy();
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/analyze", expect.anything()));
});

test("uncertain paragraphs remain unchecked by default", async () => {
  vi.stubGlobal("fetch", vi.fn().mockImplementation(url => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status" ? {} : {
      source: "Pasted text",
      summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 },
      paragraphs: [{ id: 1, text: "धातु अव्यय विशेषण", label: "Uncertain", tokens: 3, invalid_words: 0, include: false, uncertain: true, markers: { konkani: 0, marathi: 0, hindi: 0 } }]
    }
  })));
  render(<App />);
  openWorkspace();
  fireEvent.change(screen.getByLabelText("Or paste text"), { target: { value: "धातु अव्यय विशेषण" } });
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  await screen.findByText("Uncertain");
  expect(screen.getByRole("checkbox", { name: "Include paragraph 1" }).checked).toBe(false);
  expect(screen.getByRole("button", { name: "Split selected text" }).disabled).toBe(true);
});

test("image uploads use the image OCR endpoint payload", async () => {
  const fetch = vi.fn().mockImplementation(url => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status" ? {} : {
      source: "scan.png",
      summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 },
      paragraphs: [{ id: 1, text: "हांव घरा वता.", label: "Likely Konkani", tokens: 3, invalid_words: 0, include: true, uncertain: false, markers: { konkani: 1, marathi: 0, hindi: 0 } }]
    }
  }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  openWorkspace();
  const input = screen.getByLabelText(/Choose \.txt, PDF, or image/);
  fireEvent.change(input, { target: { files: [new File(["sample"], "scan.png", { type: "image/png" })] } });
  const prepareButton = screen.getByRole("button", { name: "Prepare text" });
  await waitFor(() => expect(prepareButton.disabled).toBe(false));
  fireEvent.click(prepareButton);
  await screen.findByText("Likely Konkani");
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/prepare", expect.objectContaining({
    body: expect.stringContaining('"image_base64"')
  })));
});

test("builds same-origin and hosted API URLs", () => {
  expect(apiUrl("/api/status", "https://studio-api.example.test/")).toBe("https://studio-api.example.test/api/status");
  expect(apiUrl("/api/status", "")).toBe("/api/status");
});

test("renders repeated words in aksharas without duplicate key warnings and shows empty-cleaning note", async () => {
  const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
  const fetch = vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status"
      ? {}
      : url === "/api/prepare"
        ? { source: "Empty", summary: { paragraphs_ready: 0, junk_lines_removed: 2, short_paragraphs_removed: 0 }, paragraphs: [] }
        : { sentence_count: 1, token_count: 2, sentences: [{ sent_id: 1, text: "आनी आनी", tokens: 2, aksharas: [{ word: "आनी", parts: ["आ", "नी"] }, { word: "आनी", parts: ["आ", "नी"] }] }] }
  }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  openWorkspace();
  fireEvent.change(screen.getByLabelText("Or paste text"), { target: { value: "only english lines" } });
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  expect(await screen.findByText(/No paragraphs remained after cleaning/)).toBeTruthy();

  fetch.mockImplementation((url) => Promise.resolve({
    ok: true,
    json: async () => url === "/api/prepare"
      ? { source: "Pasted text", summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 }, paragraphs: [{ id: 1, text: "आनी आनी", label: "Likely Konkani", tokens: 2, invalid_words: 0, include: true, uncertain: false, markers: { konkani: 2, marathi: 0, hindi: 0 } }] }
      : { sentence_count: 1, token_count: 2, sentences: [{ sent_id: 1, text: "आनी आनी", tokens: 2, aksharas: [{ word: "आनी", parts: ["आ", "नी"] }, { word: "आनी", parts: ["आ", "नी"] }] }] }
  }));
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  await screen.findByText("Likely Konkani");
  fireEvent.click(screen.getByRole("button", { name: "Split selected text" }));
  await screen.findByText("Review sentence boundaries");
  fireEvent.click(screen.getByLabelText("Show aksharas"));
  expect(screen.getAllByText("आ · नी")).toHaveLength(2);
  expect(errSpy).not.toHaveBeenCalled();
  errSpy.mockRestore();
});

test("switches cleanly between Overview, How it works, and Workspace tabs", async () => {
  vi.stubGlobal("fetch", vi.fn(() => Promise.resolve({ ok: true, json: async () => ({}) })));
  render(<App />);
  expect(screen.getByText("From raw scans and text to clean Konkani")).toBeTruthy();
  expect(screen.getByText("15.35M words")).toBeTruthy();
  expect(screen.queryByLabelText("Or paste text")).toBeNull();

  fireEvent.click(screen.getByRole("button", { name: "How it works" }));
  expect(screen.getByText("What happens to your text")).toBeTruthy();
  expect(screen.queryByText("From raw scans and text to clean Konkani")).toBeNull();

  fireEvent.click(screen.getByRole("button", { name: "Load sample & try it" }));
  const box = screen.getByLabelText("Text from Sample Konkani text");
  expect(box.value).toContain("गोंय हो भारताच्या");
});

test("on-screen Konkani keyboard types characters and completes partial words", async () => {
  const fetch = vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status"
      ? {}
      : { suggestions: [{ word: "आसा", score: 0.9 }, { word: "आनी", score: 0.5 }], prefix: "आ", backoff: ["trigram"] }
  }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  openWorkspace();

  const textarea = screen.getByLabelText("Or paste text");
  fireEvent.focus(textarea);
  fireEvent.click(screen.getByRole("button", { name: "Konkani keyboard" }));
  expect(screen.getByRole("group", { name: "Konkani on-screen keyboard" })).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "आ" }));
  await waitFor(() => expect(textarea.value).toBe("आ"));
  expect(await screen.findByRole("button", { name: "आसा" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "आसा" }));
  await waitFor(() => expect(textarea.value).toBe("आसा "));

  fireEvent.click(screen.getByRole("button", { name: "Close keyboard" }));
  expect(screen.queryByRole("group", { name: "Konkani on-screen keyboard" })).toBeNull();
});

test("supports OCR proofreading, inline NER + fluency badges, analogies, and CoNLL export", async () => {
  const fetch = vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => {
      if (url === "/api/status") return { ocr: true, fasttext: true, neural_lm: true, ner: true, corpus_search: true };
      if (url === "/api/prepare") {
        return {
          source: "Pasted text",
          summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 },
          paragraphs: [{ id: 1, text: "ताचे शाराचे आसा.", label: "Likely Konkani", tokens: 3, invalid_words: 0, include: true, uncertain: false, markers: { konkani: 1, marathi: 0, hindi: 0 } }]
        };
      }
      if (url === "/api/proofread") {
        return {
          total_issues: 1,
          paragraphs: [{ paragraph_id: 1, issues: [{ word: "शाराचे", kind: "rare_oov", count: 1, suggestions: [{ word: "शारांचें", count: 40, similarity: 0.85, reason: "restore final anusvara (ं)" }] }] }]
        };
      }
      if (url === "/api/analyze") {
        return {
          sentence_count: 1,
          token_count: 3,
          sentences: [{
            sent_id: 1,
            text: "गोंयांत शारांचें आसा.",
            tokens: 3,
            aksharas: [{ word: "गोंयांत", parts: ["गों", "यांत"] }],
            fluency: { ppl: 420.5, label: "Natural", model: "Transformer (extended)" },
            ner_tokens: [{ t: "गोंयांत", tag: "B-LOC" }, { t: "शारांचें", tag: "O" }, { t: "आसा", tag: "O" }],
            ner_spans: [{ type: "LOC", start: 0, end: 1, text: "गोंयांत" }]
          }]
        };
      }
      if (url === "/api/analogy") {
        return { model: "ft25", results: [{ word: "धुव", similarity: 0.72 }] };
      }
      return {};
    }
  }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  openWorkspace();

  fireEvent.change(screen.getByLabelText("Or paste text"), { target: { value: "ताचे शाराचे आसा." } });
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  await screen.findByText("Likely Konkani");

  fireEvent.click(screen.getByRole("button", { name: "Check OCR & spelling" }));
  const fixBtn = await screen.findByRole("button", { name: /शारांचें/ });
  fireEvent.click(fixBtn);
  expect(screen.getByText(/ताचे शारांचें आसा/)).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Split selected text" }));
  expect(await screen.findByText("Natural · 421")).toBeTruthy();
  expect(screen.getByText("LOC")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Download NER .conll" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Download Label Studio .json" })).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Solve analogy" }));
  expect(await screen.findByRole("button", { name: /धुव/ })).toBeTruthy();
});

test("hides translation when the server has no translation model and lists resources in the side menu", async () => {
  vi.stubGlobal("fetch", vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => url === "/api/status"
      ? { ocr: true, translation: false }
      : url === "/api/prepare"
        ? { source: "Pasted text", summary: { paragraphs_ready: 1, junk_lines_removed: 0, short_paragraphs_removed: 0 }, paragraphs: [{ id: 1, text: "हांव घरा वता.", label: "Likely Konkani", tokens: 3, invalid_words: 0, include: true, uncertain: false, markers: { konkani: 1, marathi: 0, hindi: 0 } }] }
        : { sentence_count: 1, token_count: 3, sentences: [{ sent_id: 1, text: "हांव घरा वता.", tokens: 3, aksharas: [] }] },
  })));
  render(<App />);
  const resources = screen.getByLabelText("Available local resources");
  await waitFor(() => expect(resources.textContent).toContain("OCR ready"));
  expect(resources.textContent).toContain("FastText unavailable");
  openWorkspace();
  expect(screen.getByRole("button", { name: /Sentences/ }).disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("Or paste text"), { target: { value: "हांव घरा वता." } });
  fireEvent.click(screen.getByRole("button", { name: "Prepare text" }));
  await screen.findByText("Likely Konkani");
  fireEvent.click(screen.getByRole("button", { name: "Split selected text" }));
  await screen.findByText("Review sentence boundaries");
  expect(screen.getByRole("button", { name: /Sentences/ }).disabled).toBe(false);
  expect(screen.queryByRole("button", { name: "Translate to English" })).toBeNull();
});
