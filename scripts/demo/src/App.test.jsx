// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";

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
  expect(screen.getByText(/10.51 million words/i)).toBeTruthy();
  for (const name of ["Language check", "Sentences", "Corpus search", "Tokenisers", "Autocomplete", "Similar words", "Generate", "Names (NER)"]) {
    expect(screen.getByRole("button", { name })).toBeTruthy();
  }
  expect(screen.queryByText(/phase [123]/i)).toBeNull();
  expect(screen.queryByRole("button", { name: "Konkani keyboard" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Language check" }));
  expect(screen.getByRole("button", { name: "Konkani keyboard" })).toBeTruthy();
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
