import { buildModelGuidedExplanation, createAssistantPrompt } from "../../src/api/assistant.js";

const JSON_HEADERS = { "Content-Type": "application/json; charset=utf-8" };

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), { status, headers: JSON_HEADERS });
}

export async function onRequestPost({ request, env }) {
  let payload;
  try {
    payload = await request.json();
  } catch {
    return jsonResponse({ error: "Invalid JSON request." }, 400);
  }

  const claim = String(payload.claim || "").trim();
  const result = payload.result;
  if (!claim || !result || typeof result !== "object" || typeof result.verdict !== "string") {
    return jsonResponse({ error: "A claim and its fact-check result are required." }, 400);
  }

  const fallback = () => jsonResponse({
    text: buildModelGuidedExplanation({ result, question: String(payload.question || "") }),
    source: "model",
  });
  if (!env.OPENAI_API_KEY) return fallback();

  const history = Array.isArray(payload.history) ? payload.history.slice(-10) : [];
  const baseUrl = (env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, "");
  try {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.OPENAI_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: env.OPENAI_MODEL || "gpt-4o-mini",
        temperature: 0.2,
        messages: [
          {
            role: "system",
            content: "You are a careful fact-checking assistant. Explain the provided classifier result; do not debate, invent sources, or treat the classifier's label as proof.",
          },
          ...history.map((item) => ({
            role: item.side === "user" ? "user" : "assistant",
            content: String(item.text || "").slice(0, 4000),
          })),
          {
            role: "user",
            content: createAssistantPrompt({
              claim,
              result,
              question: String(payload.question || ""),
            }),
          },
        ],
      }),
    });
    if (!response.ok) throw new Error(`AI provider returned ${response.status}`);
    const data = await response.json();
    const text = data.choices?.[0]?.message?.content;
    if (typeof text !== "string" || !text.trim()) {
      throw new Error("The AI provider returned an empty explanation.");
    }
    return jsonResponse({ text: text.trim(), source: "ai" });
  } catch (error) {
    console.error("AI explanation unavailable; using model-guided explanation:", error.message);
    return fallback();
  }
}
