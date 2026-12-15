# Eye of Veracity: front end (React + Vite + Chart.js)

The React website for the misinformation detector. It sends text or article links to the trained Assignment 2
model through the FastAPI back end and shows the result with charts and explanations.

## How the pieces connect

```text
Browser (React, Vite, http://localhost:5173)
   | /api/*  (Vite proxy)
   v
Node API, server.mjs (http://localhost:8000)   link allow-list, AI-assistant prompts, result shaping
   | HTTP JSON
   v
FastAPI back end, backend/main.py (http://127.0.0.1:8001)   the trained model, history, evidence check
```

Signing in is optional. Without a token every tool works, but `POST /api/check` does not save the scan. With a
valid token (`Authorization: Bearer <token>`) the scan is saved with the username and the sign-in session.
`/api/history` always needs a token and only ever reads or deletes the signed-in user's own scans. A token that is
sent but expired or invalid gets `401` on every route.

| Front-end route (Node) | FastAPI route used | Purpose |
|---|---|---|
| `POST /api/register` | `POST /users` | Create an account and sign in: returns a token (valid 8 hours) and a new `session_id` |
| `POST /api/login` | `POST /users/login` | Sign in: returns a token (valid 8 hours) and a new `session_id` |
| `POST /api/check` | `POST /extract/url` (links), `POST /predict`, `GET /model-info` | Classify a text or an article link with the chosen model |
| `POST /api/explain` | (none; Ollama or OpenAI-compatible LLM, optional) | Explain a result in plain words |
| `POST /api/extract/image` | `POST /extract/image` | Read the text in an image (OCR) into the text box |
| `POST /api/verify` | `POST /verify` | Evidence check against trusted documents (RAG) |
| `GET /api/models` | `GET /models` | Model types, modes and areas for the model picker |
| `GET /api/model-info` | `GET /model-info` | Held-out test scores |
| `GET /api/history?limit=` | `GET /history` | Recent scans (1 to 50) |
| `DELETE /api/history/{id}`, `DELETE /api/history?session_id=`, `DELETE /api/history` | same | Delete one scan, one session, or all |

## Run

Activate the `misinfo` conda environment from the root README first (the Node launcher starts the FastAPI back end
with the active `python`), then:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. `npm run dev` starts three things: the FastAPI back end on port 8001, the Node API
on port 8000 and Vite on port 5173. Wait for `Application startup complete` before the first scan.

- If the FastAPI back end already runs (for example started by hand on port 8001), set
  `MODEL_API_URL=http://127.0.0.1:8001` before `npm run dev`; no second model process is started.
- Do not run the back end on port 8000 at the same time: the Node API uses that port.
- Demo mode (no Python needed, a keyword heuristic instead of the AI model): copy `.env.example` to `.env` and set
  `VITE_USE_MOCK=true`. Do not use demo mode for the demonstration video.

## Features

- **Input validation before sending**: 5+ words, at most 5,000 characters, English letters only (same rules as
  `backend/validation.py`); HTTPS links from supported publishers only. Submit is blocked and the reason is shown.
- **Image upload**: "Read text from image" sends a PNG, JPEG or WebP (up to 5 MB) to OCR and puts the text in the
  text box, so it can be checked before scanning.
- **Model picker**: DistilBERT or a classic model, auto mode (the router picks the area) or manual mode (choose the area).
- **Charts** (Chart.js): doughnut (class probabilities), horizontal bars (model score, held-out test scores per
  dataset), radar (area match vs each expert's score; click a legend entry to show or hide a series), plus the
  dataset charts on the About page.
- **Evidence check**: "Check evidence" on a result calls the RAG system and lists the closest trusted passages, with a
  verdict when the back end has a GPU for the LLM.
- **Search history** (signed in): the last 50 saved scans with their time, grouped by sign-in session ("This
  session", earlier sessions, and "Earlier scans" saved before sessions existed); refreshes every 15 seconds;
  delete one scan, one session or all; export as CSV (with username and session id).
- **Export**: download a result as JSON.
- **AI assistant**: follow-up questions about a result (optional Ollama or OpenAI-compatible LLM; without one, a
  model-guided explanation is used).

### Sign in

Anyone can create an account: "Sign in", then "Create one" (username 3-32 characters of letters, digits, `.`, `-`,
`_`; password at least 8 characters, typed twice). The FastAPI back end keeps the accounts in `history.db`, with
passwords stored only as salted scrypt hashes; the Node API checks passwords through it and then issues a signed
token. Each user sees and deletes only their own saved scans.

| Variable | Default | Meaning |
|---|---|---|
| `AUTH_SECRET` | random at each start | Key that signs tokens (in the terminal or in `.env`); set it to keep users signed in across restarts |

"Sign in" in the header (or in the history panel) opens the sign-in dialog. Guests can scan, read images, check
evidence and ask the assistant; their scans are not saved, and the result card says so. Each sign-in starts a new
session: the scans made until "Sign out" are saved together and shown as one group in the history. The token is
kept in the browser tab (`sessionStorage`) and ends after 8 hours, when the tab closes, or on "Sign out". Demo mode
has no sign-in. The FastAPI back end itself (port 8001) has no sign-in: it only listens on this computer.

### Optional AI assistant provider

- Ollama: install Ollama and run `ollama pull llama3.2`; optionally set `OLLAMA_URL` and `LLM_MODEL`.
- OpenAI-compatible: set `OPENAI_API_KEY`; optionally set `OPENAI_MODEL` and `OPENAI_BASE_URL`.

### Article links

Link analysis accepts HTTPS article pages from Reuters, AP News, BBC, NPR, Snopes, PolitiFact, FactCheck.org and
Full Fact, plus `.org`, `.edu`, `.gov` and academic `.ac.xx`, `.edu.xx`, `.gov.xx` domains. The page must contain an
article or main section with enough readable text. These rules do not verify a site's credibility.

## Tests

```bash
npm test
```

Runs the Node test runner on `tests/` (link checks, text validation, CSV export, sign-in tokens, session grouping).

## Deployment note

The Cloudflare Pages Functions in `functions/` (`npm run deploy`) are **not** connected to the trained model: they
use an OpenAI-compatible API or a heuristic. Use the local setup above for the assignment demo.

## Structure

```text
server.mjs                    Node API: /api/* routes, starts FastAPI and Vite
auth.mjs                      sign-in: account check and signed tokens
src/
  api.js                      every /api call, demo-mode data
  api/validation.js           text checks shared by the input forms
  api/articleLinks.js         article link checks
  download.js                 JSON / CSV downloads
  theme.js                    verdict labels, colours, dataset names
  App.jsx                     pages, scan flow, assistant flow
  components/
    LandingInput.jsx          input form, validation, model picker
    Composer.jsx              chat input
    VerdictCard.jsx           result: charts, highlights, evidence check, export
    ProbabilityChart.jsx      doughnut
    ClaimsChart.jsx           horizontal bars: model score
    ModelPerformanceChart.jsx horizontal bars: held-out test scores
    AreaRadarChart.jsx        radar: area match vs expert scores
    SearchHistory.jsx         history: refresh, delete, clear, CSV
    SignInDialog.jsx          sign-in dialog
  sessions.js                 group saved scans by sign-in session, format time ranges
    DataInsights.jsx          About page dataset charts
tests/                        node:test unit tests
```
