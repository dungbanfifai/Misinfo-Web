// ---------------------------------------------------------------------------
// API layer. Calls the real backend by default; set VITE_USE_MOCK=true in .env for demo mode.
//
// POST /api/check   body: { text } or { type: "link", url }
//   -> JSON:
//   {
//     verdict: "true" | "misleading" | "false" | "unverified",
//     confidence: 0..1,
//     probabilities: { true, misleading, false, unverified },
//     summary: string,
//     claims: [{ text, status, score (0..1 risk of being false), explanation,
//                sources: [{ title, url, snippet }] }],
//     red_flags: string[],
//     model: trained-model details,
//     test_metrics: held-out dataset accuracy and macro-F1
//   }
//
// POST /api/explain  body: { claim, result, question, history }
//   -> { text, source } explanation grounded in the classifier result
// ---------------------------------------------------------------------------

import { buildModelGuidedExplanation } from './api/assistant.js';
import { validateArticleUrl } from './api/articleLinks.js';
import { validateText } from './api/validation.js';

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// fetch + JSON + one error message shape ({ error }) for every /api call.
// Sign-in from POST /api/login; kept for this browser tab only. Without it the tools still work, but scans
// are not saved. Each sign-in is one session: the scans saved during it share its session_id.
const AUTH_KEY = 'veracity-auth';
let auth = JSON.parse(sessionStorage.getItem(AUTH_KEY) || 'null'); // { token, username, session_id }

export const currentUser = () => auth?.username || null;
export const currentSession = () => auth?.session_id || null;

// Sign in, or create an account and sign in (register = true). Each call starts a new session.
export async function signIn(username, password, register = false) {
  auth = await requestJson(register ? '/api/register' : '/api/login', { method: 'POST', body: { username, password } });
  sessionStorage.setItem(AUTH_KEY, JSON.stringify(auth));
  return auth.username;
}

export function signOut() {
  auth = null;
  sessionStorage.removeItem(AUTH_KEY);
}

async function requestJson(path, { method = 'GET', body } = {}) {
  const raw = body === undefined || body instanceof FormData; // FormData sets its own multipart header
  const res = await fetch(path, {
    method,
    headers: {
      ...(raw ? {} : { 'Content-Type': 'application/json' }),
      ...(auth ? { Authorization: `Bearer ${auth.token}` } : {}),
    },
    body: raw ? body : JSON.stringify(body),
  });
  if (res.status === 401 && !['/api/login', '/api/register'].includes(path)) {
    signOut();
    window.dispatchEvent(new Event('auth-required')); // App opens the sign-in dialog
  }
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw new Error(error.error || `Server returned ${res.status}`);
  }
  return res.json();
}

export async function checkClaim(payload) {
  const body = typeof payload === 'string' ? { text: payload, type: 'paragraph' } : payload;
  if (body.type !== 'link') {
    const problem = validateText(body.text);
    if (problem) throw new Error(problem);
  }
  const requestBody = body.type === 'link'
    ? { ...body, url: validateArticleUrl(body.url).href }
    : body;
  if (!USE_MOCK) return requestJson('/api/check', { method: 'POST', body: requestBody });
  if (requestBody.type === 'link') {
    throw new Error("Link isn't available while demo analysis is enabled.");
  }
  await sleep(1100);
  return mockResult(requestBody.text || '');
}

// Model types, modes and areas for the model picker (GET /models on the FastAPI back end).
export const getModels = () => requestJson('/api/models');

// Evidence check against trusted documents (POST /verify: RAG, plus the Qwen LLM when a GPU is available).
export const verifyClaim = (text) => requestJson('/api/verify', { method: 'POST', body: { text } });

// OCR: POST /extract/image reads the text in a PNG, JPEG or WebP image (up to 5 MB) for the user to review.
export function extractImageText(file) {
  const form = new FormData();
  form.append('file', file);
  return requestJson('/api/extract/image', { method: 'POST', body: form });
}

export const listHistory = (limit = 5) => requestJson(`/api/history?limit=${limit}`);
export const deleteHistoryItem = (id) => requestJson(`/api/history/${id}`, { method: 'DELETE' });
export const clearHistory = () => requestJson('/api/history', { method: 'DELETE' });
export const clearSession = (sessionId) =>
  requestJson(`/api/history?session_id=${encodeURIComponent(sessionId)}`, { method: 'DELETE' });

export async function explainResult(payload) {
  if (!USE_MOCK) return requestJson('/api/explain', { method: 'POST', body: payload });
  await sleep(500);
  return {
    text: buildModelGuidedExplanation(payload),
    source: 'model',
  };
}

// ----------------------------- mock data -----------------------------------
const FLAG_WORDS = [
  'miracle', 'cure', 'secret', '100%', 'shocking', 'they don\'t want',
  'hoax', 'banned', 'proof', 'everyone', 'nobody', 'always', 'never', 'conspiracy',
];

function riskOf(sentence) {
  const s = sentence.toLowerCase();
  const hits = FLAG_WORDS.filter((w) => s.includes(w)).length;
  const base = 0.18 + Math.min(hits, 3) * 0.24;
  const jitter = ((s.length * 7) % 13) / 100;
  return Math.min(0.97, base + jitter);
}

function statusOf(score) {
  if (score > 0.7) return 'false';
  if (score > 0.45) return 'misleading';
  if (score > 0.28) return 'unverified';
  return 'true';
}

function mockResult(text) {
  const sentences = text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 4);

  const claims = sentences.map((s) => {
    const score = riskOf(s);
    const status = statusOf(score);
    return {
      text: s,
      status,
      score: Number(score.toFixed(2)),
      explanation:
        status === 'true'
          ? 'Consistent with the reference articles retrieved for this topic.'
          : status === 'unverified'
          ? 'No matching fact-check found. Treat with caution until confirmed.'
          : 'Wording and structure resemble claims previously rated false or misleading.',
      sources: [
        {
          title: 'Example Fact-Check Org: related claim review',
          url: 'https://example.org/fact-check/123',
          snippet: 'Placeholder source. Replace with entries from your dataset.',
        },
      ],
    };
  });

  const r = claims.reduce((a, c) => a + c.score, 0) / Math.max(claims.length, 1);
  const raw = {
    true: Math.pow(1 - r, 2),
    misleading: Math.max(0.05, 4 * r * (1 - r)),
    false: Math.pow(r, 2),
    unverified: 0.12,
  };
  const total = Object.values(raw).reduce((a, b) => a + b, 0);
  const probabilities = Object.fromEntries(
    Object.entries(raw).map(([k, v]) => [k, Number((v / total).toFixed(3))])
  );
  const verdict = Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0][0];

  const flags = FLAG_WORDS.filter((w) => text.toLowerCase().includes(w));
  return {
    verdict,
    confidence: probabilities[verdict],
    probabilities,
    summary:
      verdict === 'true'
        ? 'The main claims line up with trusted reference material.'
        : verdict === 'false'
        ? 'Key claims conflict with reference material or use patterns common in misinformation.'
        : 'Some statements may be accurate, but the overall framing is not fully supported.',
    claims,
    red_flags: flags.length
      ? flags.map((f) => `Contains loaded/absolute wording: "${f}"`)
      : ['No strong linguistic red flags detected'],
  };
}
