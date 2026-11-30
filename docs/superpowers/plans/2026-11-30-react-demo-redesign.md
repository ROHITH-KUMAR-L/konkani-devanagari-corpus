# React Demo Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Replace the local demo's phase-led static page with a bundled React JSX research interface.

**Architecture:** Vite builds React assets into `scripts/demo/dist`; Python serves that build and retains the existing API. React owns navigation, inputs, output rendering and keyboard state.

**Tech Stack:** React, Vite, Vitest, CSS, Python HTTP server.

**Spec:** `docs/superpowers/specs/2026-11-30-react-demo-redesign-design.md`

## Global Constraints
- Keep eight demos and existing `/api/*` payloads.
- No phase labels in website copy or navigation.
- UI verdicts are Konkani / Non-Konkani; backend classifications remain unchanged.
- Local runtime must not require a CDN or separate frontend server.

## Review Focus
- Direct URL and refresh loads built assets from Python.
- API errors remain visible and retryable.
- Hindi and Marathi verdicts display as Non-Konkani while retaining underlying diagnostic detail.
- A backend false positive is not concealed by a frontend-only heuristic.
- Narrow screens and keyboard navigation retain access to all tools.

---

### Task 1: React shell and local asset serving

**Files:** Create `scripts/demo/package.json`, `scripts/demo/src/App.jsx`, `scripts/demo/src/main.jsx`, `scripts/demo/src/style.css`, `scripts/demo/index.html`, `scripts/demo/src/App.test.jsx`; modify `scripts/demo/app.py`.

**Interfaces:** `App` renders the overview, tools, navigation and API requests; `Handler.do_GET` serves the built index and assets.

- [x] Write React tests for overview-first navigation, all eight tools, and language-check labels; add Python route tests for index and bundled assets.
- [x] Run tests, verify failure due to missing React app/build handling.
- [x] Implement React components and CSS; preserve existing demos, translations, and on-screen keyboard.
- [x] Implement bounded static asset serving and build instructions.
- [x] Run tests and build; verify built app through Python server.

### Task 2: Final verification

**Files:** Modify implementation and tests only for findings.

- [x] Run frontend tests, production build and Python tests.
- [x] Check no phase labels or forbidden ornament remains in website source.
- [x] Check responsive CSS and keyboard interaction in tests; record the separate backend classifier limitation.
