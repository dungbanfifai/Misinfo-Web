import { extractArticle, localResult } from "../../src/api/shared.js";

const JSON_HEADERS = { "Content-Type": "application/json; charset=utf-8" };

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), { status, headers: JSON_HEADERS });
}

function parseModelResult(content) {
  const result = JSON.parse(content.replace(/^```json\s*|\s*```$/g, ""));
  if (
    !["true", "misleading", "false", "unverified"].includes(result.verdict) ||
    !result.probabilities ||
    !Array.isArray(result.claims) ||
    !Array.isArray(result.red_flags)
  ) {
    throw new Error("The LLM returned an invalid fact-check result.");
  }
  return result;
}

async function checkWithOpenAi(text, env) {
  const baseUrl = (env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, "");
  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.OPENAI_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: env.OPENAI_MODEL || "gpt-4o-mini",
      temperature: 0.3,
      messages: [
        { role: "system", content: "You are a cautious misinformation analysis assistant. Do not invent evidence or sources." },
        {
          role: "user",
          content: `Analyze this claim as an evidence-aware misinformation fact checker.
Return only valid JSON with keys verdict ("true","misleading","false","unverified"), confidence (0-1),
probabilities (true, misleading, false, unverified), summary, claims (text,status,score,explanation,sources),
and red_flags. Do not invent sources or evidence.
Claim or article context: ${text}`,
        },
      ],
    }),
  });
  if (!response.ok) throw new Error(`LLM returned ${response.status}`);
  const payload = await response.json();
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content !== "string") throw new Error("LLM response did not contain a result.");
  return parseModelResult(content);
}

export async function onRequestPost({ request, env }) {
  const length = Number(request.headers.get("Content-Length") || 0);
  if (length > 1024 * 1024) return jsonResponse({ error: "Request body is too large." }, 413);

  let payload;
  try {
    payload = await request.json();
  } catch {
    return jsonResponse({ error: "Invalid JSON request." }, 400);
  }

  let text = String(payload.text || "").trim();
  const url = String(payload.url || "").trim();
  if (payload.type === "link") {
    if (!url) return jsonResponse({ error: "Article URL is required." }, 400);
    try {
      const articleText = await extractArticle(url);
      text = `Article URL: ${url}\n\nExtracted article text:\n${articleText}`;
    } catch (error) {
      return jsonResponse({ error: error.message }, 400);
    }
  }
  if (!text) return jsonResponse({ error: "Text or an article link is required." }, 400);

  if (env.OPENAI_API_KEY) {
    try {
      return jsonResponse(await checkWithOpenAi(text, env));
    } catch {
      return jsonResponse(localResult(text));
    }
  }
  return jsonResponse(localResult(text));
}
