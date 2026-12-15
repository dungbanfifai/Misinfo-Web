import http from "node:http";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadEnv } from "vite";
import { buildModelGuidedExplanation, createAssistantPrompt } from "./src/api/assistant.js";
import { validateArticleUrl } from "./src/api/articleLinks.js";
import { createAuth } from "./auth.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const env = loadEnv("development", __dirname, ["VITE_", "AUTH_"]); // .env file or the shell
const mockMode = env.VITE_USE_MOCK === "true";
// Without AUTH_SECRET a random key is used, so everyone is signed out when the server restarts.
const auth = createAuth(env.AUTH_SECRET ? { secret: env.AUTH_SECRET } : {});
const port = Number(process.env.API_PORT || 8000);
const model = process.env.LLM_MODEL || "llama3.2";
const projectDir = path.resolve(__dirname, "..");
const backendDir = path.join(projectDir, "backend");
const modelDir = path.join(projectDir, "model");
const webBackendDir = backendDir;
const modelApiPort = process.env.MODEL_API_PORT || "8001";
const modelApiUrl = process.env.MODEL_API_URL || `http://127.0.0.1:${modelApiPort}`;
const venvPython = path.join(projectDir, ".venv-misinfo", "Scripts", "python.exe");
const modelPython = process.env.PYTHON_EXECUTABLE
  || process.env.PYTHON
  || (existsSync(venvPython) ? venvPython : "python");

function readJson(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
      if (body.length > 12 * 1024 * 1024) {
        reject(new Error("Request body too large"));
      }
    });
    req.on("end", () => {
      try { resolve(body ? JSON.parse(body) : {}); }
      catch { reject(new Error("Invalid JSON")); }
    });
  });
}

function sendJson(res, status, payload) {
  res.writeHead(status, {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
  });
  res.end(JSON.stringify(payload));
}

async function callLlm(messages, stream = false) {
  const openAiKey = process.env.OPENAI_API_KEY;
  const openAiBase = (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/$/, "");
  const ollamaUrl = process.env.OLLAMA_URL || "http://localhost:11434";

  if (openAiKey) {
    const response = await fetch(`${openAiBase}/chat/completions`, {
      method: "POST",
      headers: { "Authorization": `Bearer ${openAiKey}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: process.env.OPENAI_MODEL || "gpt-4o-mini",
        messages,
        temperature: 0.3,
        stream,
      }),
    });
    if (!response.ok) throw new Error(`LLM returned ${response.status}`);
    return response;
  }

  const ollamaMessages = messages.map((message) => {
    if (Array.isArray(message.content)) {
      const textPart = message.content.find((part) => part.type === "text");
      const imagePart = message.content.find((part) => part.type === "image_url");
      return {
        role: message.role,
        content: textPart?.text || "",
        ...(imagePart?.image_url?.url
          ? { images: [imagePart.image_url.url.replace(/^data:image\/[^;]+;base64,/, "")] }
          : {}),
      };
    }
    return message;
  });
  const response = await fetch(`${ollamaUrl}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages: ollamaMessages, stream }),
  });
  if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
  return response;
}

// Held-out test scores never change while the API runs, so fetch them once.
let modelInfoCache = null;
async function getModelInfo() {
  if (!modelInfoCache) {
    const response = await fetch(`${modelApiUrl}/model-info`);
    if (!response.ok) throw new Error(`GET /model-info returned ${response.status}`);
    modelInfoCache = await response.json();
  }
  return modelInfoCache;
}

// Forward a request to FastAPI unchanged (path without the /api prefix) and relay its JSON answer.
async function proxyToModelApi(req, res, backendPath) {
  try {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const response = await fetch(`${modelApiUrl}${backendPath}`, {
      method: req.method,
      headers: req.headers["content-type"] ? { "Content-Type": req.headers["content-type"] } : {},
      body: ["GET", "HEAD"].includes(req.method) ? undefined : Buffer.concat(chunks),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      return sendJson(res, response.status, { error: payload.detail || payload.error || `Backend returned ${response.status}` });
    }
    sendJson(res, 200, payload);
  } catch (error) {
    console.error(`Proxy ${req.method} ${backendPath} failed:`, error.message);
    sendJson(res, 503, { error: "The misinformation backend is not ready. Start the FastAPI server and try again." });
  }
}

async function handleCheck(req, res, user) {
  try {
    const payload = await readJson(req);
    const text = String(payload.text || "").trim();
    const url = String(payload.url || "").trim();
    const modelType = String(payload.model_type || "distilbert");
    const mode = String(payload.mode || "auto");
    const area = mode === "manual" ? String(payload.area || "") : null;
    if (!text && !url) return sendJson(res, 400, { error: "Text or an article link is required" });

    let analysisPayload = {
      text,
      display_text: payload.type === "link" ? `Article link: ${url}` : text,
    };
    if (payload.type === "link") {
      let article;
      try {
        // Publisher allow-list stays here; FastAPI /extract/url downloads the page (blocks private addresses).
        const response = await fetch(`${modelApiUrl}/extract/url`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: validateArticleUrl(url).href }),
        });
        article = await response.json();
        if (!response.ok) {
          return sendJson(res, response.status, { error: article.detail || article.error || "The article could not be read." });
        }
      } catch (error) {
        return sendJson(res, 400, { error: error.message });
      }
      analysisPayload.text = `Article URL: ${url}\n\nExtracted article text:\n${article.text}`;
    }

    try {
      const response = await fetch(`${modelApiUrl}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: analysisPayload.text.slice(0, 5000),
          model_type: modelType,
          mode,
          area,
          save: Boolean(user), // guests can scan, but only signed-in users' scans are stored
          ...(user ? { username: user.username, session_id: user.sessionId } : {}),
        }),
      });
      const prediction = await response.json();
      if (!response.ok) {
        return sendJson(res, response.status, {
          error: prediction.detail || prediction.error || "The backend could not analyze this input.",
        });
      }

      const probabilityMisleading = Number(prediction.prob_misleading);
      const areaConfidence = Number(prediction.area_confidence);
      if (
        !Number.isFinite(probabilityMisleading)
        || !Number.isFinite(areaConfidence)
        || !["reliable", "misleading"].includes(prediction.label)
      ) {
        return sendJson(res, 502, { error: "The backend returned an invalid prediction." });
      }

      const verdict = prediction.label === "misleading" ? "misleading" : "true";
      const probabilityReliable = 1 - probabilityMisleading;
      const modelInfo = await getModelInfo();
      const finalModelInfo = modelInfo?.models?.find((item) => item.name === "Final model (router)");
      if (!finalModelInfo?.scores || !Number.isFinite(Number(finalModelInfo.mean))) {
        return sendJson(res, 502, { error: "The backend did not return held-out model performance data." });
      }

      const detectedArea = prediction.detected_area_name;
      const explanation = `The trained ${modelType} model (${mode} mode) classified this as a ${detectedArea.toLowerCase()}-style text (${Math.round(areaConfidence * 100)}% area match). Its output reflects learned language patterns, not independent verification of the claim.${prediction.unfamiliar ? " The router found no close match to its training domains, so treat this result cautiously." : ""}`;
      const datasetScores = Object.fromEntries(
        Object.entries(finalModelInfo.scores).map(([dataset, macroF1]) => [dataset, { macro_f1: Number(macroF1) }]),
      );
      sendJson(res, 200, {
        verdict,
        confidence: Math.max(probabilityReliable, probabilityMisleading),
        probabilities: {
          true: probabilityReliable,
          misleading: probabilityMisleading,
          false: 0,
          unverified: 0,
        },
        summary: `The model classifies the text as ${prediction.label}. The detected style is ${detectedArea.toLowerCase()} (${Math.round(areaConfidence * 100)}% area match). Its label is not independent verification.`,
        claims: [{
          text: analysisPayload.display_text,
          status: verdict,
          score: probabilityMisleading,
          explanation,
          sources: [],
        }],
        red_flags: prediction.unfamiliar
          ? ["The text differs from the model's training domains."]
          : [],
        id: prediction.id,
        saved: Boolean(user),
        session_id: user ? user.sessionId : null,
        input_text: analysisPayload.text.slice(0, 5000),
        model: {
          name: modelType === "distilbert" && mode === "auto" ? "DistilBERT trained ensemble" : `${modelType} (${mode})`,
          model_type: modelType,
          mode,
          area_used: prediction.area_used,
          detected_area: prediction.detected_area,
          detected_area_name: detectedArea,
          area_confidence: areaConfidence,
          area_probabilities: prediction.area_probs,
          expert_probabilities: prediction.expert_probs,
          calibrated: Boolean(prediction.calibrated),
          topic: prediction.topic?.topic || null,
        },
        test_metrics: {
          metric: modelInfo.metric,
          overall: { macro_f1: Number(finalModelInfo.mean) },
          by_dataset: datasetScores,
        },
      });
    } catch (error) {
      console.error("Misinfo-Web API unavailable:", error.message);
      sendJson(res, 503, {
        error: "The misinformation backend is not ready. Check that the misinfo Python environment and Misinfo-Web API are running.",
      });
    }
  } catch (error) {
    sendJson(res, 400, { error: error.message });
  }
}

async function handleExplanation(req, res) {
  try {
    const payload = await readJson(req);
    const claim = String(payload.claim || "");
    const result = payload.result;
    const question = String(payload.question || "");
    if (!claim || !result || typeof result !== "object" || typeof result.verdict !== "string") {
      return sendJson(res, 400, { error: "A claim and its fact-check result are required." });
    }

    const history = Array.isArray(payload.history) ? payload.history : [];
    try {
      const response = await callLlm([
        {
          role: "system",
          content: "You are a careful fact-checking assistant. Explain the provided classifier result; do not debate, invent sources, or treat the classifier's label as proof.",
        },
        ...history.slice(-10).map((item) => ({
          role: item.side === "user" ? "user" : "assistant",
          content: String(item.text || "").slice(0, 4000),
        })),
        { role: "user", content: createAssistantPrompt({ claim, result, question }) },
      ]);
      const data = await response.json();
      const text = process.env.OPENAI_API_KEY
        ? data.choices?.[0]?.message?.content
        : data.message?.content;
      if (typeof text !== "string" || !text.trim()) {
        throw new Error("The AI provider returned an empty explanation.");
      }
      return sendJson(res, 200, { text: text.trim(), source: "ai" });
    } catch (error) {
      console.error("AI explanation unavailable; using model-guided explanation:", error.message);
      return sendJson(res, 200, {
        text: buildModelGuidedExplanation({ result, question }),
        source: "model",
      });
    }
  } catch (error) {
    sendJson(res, 400, { error: error.message });
  }
}

async function handleHistory(req, res, user) {
  const params = new URL(req.url, `http://${req.headers.host || "localhost"}`).searchParams;
  const limit = Number(params.get("limit") || 5);
  if (!Number.isInteger(limit) || limit < 1 || limit > 50) {
    return sendJson(res, 400, { error: "History limit must be between 1 and 50." });
  }
  const query = new URLSearchParams({ limit: String(limit) });
  if (params.get("session_id")) query.set("session_id", params.get("session_id")); // FastAPI checks its format
  query.set("username", user.username); // each user sees only their own scans

  try {
    const response = await fetch(`${modelApiUrl}/history?${query}`);
    const payload = await response.json();
    if (!response.ok) {
      return sendJson(res, response.status, {
        error: payload.detail || payload.error || "Could not load scan history.",
      });
    }
    sendJson(res, 200, payload);
  } catch (error) {
    console.error("Could not load scan history:", error.message);
    sendJson(res, 503, { error: "The misinformation backend is not ready to load scan history." });
  }
}

// Sign in (POST /users/login) or create an account (POST /users) in FastAPI, which keeps the accounts and
// checks passwords; on success, start a new session and return its token.
async function handleAccount(req, res, backendPath, successStatus) {
  let body;
  try {
    const { username, password } = await readJson(req);
    body = JSON.stringify({ username: String(username ?? ""), password: String(password ?? "") });
  } catch (error) {
    return sendJson(res, 400, { error: error.message });
  }
  try {
    const response = await fetch(`${modelApiUrl}${backendPath}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      if (response.status === 401) await new Promise((resolve) => setTimeout(resolve, 500)); // slows down password guessing
      return sendJson(res, response.status, { error: payload.detail || payload.error || "Could not sign in." });
    }
    const session = auth.issue(payload.username);
    sendJson(res, successStatus, { token: session.token, username: session.username, session_id: session.sessionId });
  } catch (error) {
    console.error(`Account request ${backendPath} failed:`, error.message);
    sendJson(res, 503, { error: "The misinformation backend is not ready. Try again in a few seconds." });
  }
}

// DELETE /api/history/{id} or /api/history[?session_id=...], limited to the signed-in user's own scans.
function handleHistoryDelete(req, res, user) {
  const url = new URL(req.url, "http://localhost");
  const match = url.pathname.match(/^\/api\/history(\/\d+)?$/);
  if (!match) return sendJson(res, 404, { error: "Not found" });
  const query = new URLSearchParams({ username: user.username });
  if (!match[1] && url.searchParams.get("session_id")) query.set("session_id", url.searchParams.get("session_id"));
  return proxyToModelApi(req, res, `/history${match[1] || ""}?${query}`);
}

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Content-Type, Authorization", "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS" });
    return res.end();
  }
  if (req.method === "POST" && req.url === "/api/login") return handleAccount(req, res, "/users/login", 200);
  if (req.method === "POST" && req.url === "/api/register") return handleAccount(req, res, "/users", 201);
  // Guests may use every tool; saved history needs a sign-in. A token that was sent but is no longer valid is
  // refused, so a user who thinks they are signed in is not silently scanning as a guest.
  const user = auth.verify(req.headers.authorization);
  if (req.headers.authorization && !user) {
    return sendJson(res, 401, { error: "Your sign-in has expired. Please sign in again." });
  }
  if (!user && req.url.startsWith("/api/history")) {
    return sendJson(res, 401, { error: "Sign in to see your saved scans." });
  }
  if (req.method === "POST" && req.url === "/api/check") return handleCheck(req, res, user);
  if (req.method === "POST" && req.url === "/api/explain") return handleExplanation(req, res);
  if (req.method === "GET" && req.url.startsWith("/api/history")) return handleHistory(req, res, user);
  if (req.method === "GET" && ["/api/models", "/api/model-info"].includes(req.url)) {
    return proxyToModelApi(req, res, req.url.slice(4));
  }
  if (req.method === "POST" && req.url === "/api/verify") return proxyToModelApi(req, res, "/verify");
  if (req.method === "POST" && req.url === "/api/extract/image") {
    // FastAPI enforces the 5 MB limit; refuse much bigger uploads before buffering them here.
    if (Number(req.headers["content-length"]) > 6_000_000) return sendJson(res, 413, { error: "The image is too large (over 5 MB)." });
    return proxyToModelApi(req, res, "/extract/image");
  }
  if (req.method === "DELETE" && req.url.startsWith("/api/history")) return handleHistoryDelete(req, res, user);
  res.writeHead(404, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ error: "Not found" }));
});

server.listen(port, "localhost", () => {
  console.log(`FactCheck API listening on http://localhost:${port}`);
});

if (mockMode) {
  console.log("Running in demo mode; remove VITE_USE_MOCK=true to use the trained model API.");
} else if (process.env.MODEL_API_URL) {
  console.log(`Using the trained model API at ${modelApiUrl}.`);
} else {
  const modelService = spawn(
    modelPython,
    [
      "-m",
      "uvicorn",
      "main:app",
      "--host",
      "127.0.0.1",
      "--port",
      modelApiPort,
    ],
    {
      cwd: webBackendDir,
      stdio: "inherit",
      env: {
        ...process.env,
        MODEL_SRC: process.env.MODEL_SRC || path.join(modelDir, "src"),
        MISINFO_PROJECT_DIR: modelDir,
        ALLOWED_ORIGINS: process.env.ALLOWED_ORIGINS
          || "http://localhost:5173,http://127.0.0.1:5173",
      },
    },
  );

  modelService.on("error", (error) => {
    console.error("Could not start the trained model API:", error.message);
  });

  modelService.on("exit", (code) => {
    if (code !== 0) console.error(`Trained model API exited with code ${code}.`);
  });
}

const vite = spawn(
  process.platform === "win32" ? "npm.cmd" : "npm",
  ["run", "dev:vite", "--", "--host", "localhost"],
  { cwd: __dirname, stdio: "inherit", shell: true },
);

vite.on("exit", (code) => {
  console.log(`Vite exited with code ${code}`);
  server.close();
});
