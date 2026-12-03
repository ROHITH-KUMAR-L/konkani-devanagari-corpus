// @vitest-environment jsdom
import React from "react";
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App, { apiUrl } from "./App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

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