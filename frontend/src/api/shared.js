import { validateArticleUrl } from './articleLinks.js';

function getSentences(text) {
  return text
    .replace(/\r?\n/g, " ")
    .split(/(?<=[.!?])\s+/)
    .map((item) => item.trim())
    .filter((item) => item.length > 8)
    .slice(0, 5);
}

export function localResult(text) {
  const lower = text.toLowerCase();
  const flags = ["miracle", "cure", "secret", "100%", "shocking", "hoax",
    "banned", "proof", "everyone", "nobody", "always", "never", "conspiracy"];
  const hits = flags.filter((word) => lower.includes(word));
  const unsupported = /\b(until|without|prove|study|source|doctor|government)\b/i.test(text);
  const absolute = /\b(100%|always|never|all|everyone|nobody|definitely)\b/i.test(text);
  const evidenceWords = /\b(study|research|official|reported|confirmed|data|published|health authority)\b/i.test(text);
  const risk = Math.min(0.94, 0.18 + hits.length * 0.18 + (unsupported ? 0.12 : 0) + (absolute ? 0.12 : 0));
  const score = evidenceWords ? Math.max(0.12, risk - 0.28) : risk;
  const verdict = score >= 0.68 ? "false" : score >= 0.42 ? "misleading" : evidenceWords ? "true" : "unverified";

  const probabilities = {
    true: verdict === "true" ? 0.64 : evidenceWords ? 0.34 : 0.12,
    misleading: verdict === "misleading" ? 0.58 : 0.25,
    false: verdict === "false" ? 0.62 : score * 0.45,
    unverified: verdict === "unverified" ? 0.52 : 0.15,
  };
  const total = Object.values(probabilities).reduce((sum, value) => sum + value, 0);
  Object.keys(probabilities).forEach((key) => {
    probabilities[key] = Number((probabilities[key] / total).toFixed(3));
  });

  const claims = getSentences(text).map((claim) => {
    const claimLower = claim.toLowerCase();
    const claimHits = flags.filter((word) => claimLower.includes(word)).length;
    const claimScore = Math.min(0.96, 0.16 + claimHits * 0.21);
    const status = claimScore >= 0.68 ? "false" : claimScore >= 0.42 ? "misleading" : evidenceWords ? "true" : "unverified";
    return {
      text: claim,
      status,
      score: Number(claimScore.toFixed(2)),
      explanation: evidenceWords
        ? "The wording mentions evidence-related language, but an independent source should still confirm the exact claim."
        : "No authoritative corroboration was provided in the submitted text.",
      sources: [{
        title: "Local misinformation reference library",
        url: "https://www.who.int/news-room/questions-and-answers",
        snippet: "Check the exact claim against an official health authority or primary source.",
      }],
    };
  });

  const summary = verdict === "true"
    ? "The text includes evidence-related language, but this result is not independent verification."
    : verdict === "false"
    ? "The wording conflicts with or uses patterns associated with unsupported misinformation."
    : verdict === "misleading"
    ? "The claim may contain a kernel of truth, but its framing or supporting evidence is weak."
    : "There is not enough supporting evidence in the text to confirm or refute the claim.";

  return {
    verdict,
    confidence: probabilities[verdict],
    probabilities,
    summary,
    claims: claims.length ? claims : [{
      text,
      status: verdict,
      score: Number(score.toFixed(2)),
      explanation: "The submitted text could not be split into a separate claim.",
      sources: [{
        title: "Local misinformation reference library",
        url: "https://www.who.int/",
        snippet: "Cross-check the full claim with an authoritative primary source.",
      }],
    }],
    red_flags: hits.length
      ? hits.map((hit) => `Contains loaded or absolute wording: "${hit}"`)
      : ["No strong linguistic red flags detected"],
  };
}

function decodeHtml(value) {
  return value
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/\s+/g, " ")
    .trim();
}

export async function extractArticle(urlValue) {
  let url = validateArticleUrl(urlValue);
  let response;
  try {
    for (let redirects = 0; redirects <= 3; redirects += 1) {
      response = await fetch(url, {
        redirect: "manual",
        headers: { "User-Agent": "Mozilla/5.0 FactCheck-Chat/1.0" },
      });
      if (![301, 302, 303, 307, 308].includes(response.status)) break;
      const location = response.headers.get("Location");
      if (!location || redirects === 3) {
        throw new Error("Link isn't available. The article redirected too many times.");
      }
      url = validateArticleUrl(new URL(location, url).href);
    }

    if (!response.ok) {
      throw new Error("Link isn't available. The approved article page could not be retrieved.");
    }
    const contentType = response.headers.get("Content-Type") || "";
    if (contentType && !/^(text\/html|application\/xhtml\+xml)\b/i.test(contentType)) {
      throw new Error("Link isn't available. The page isn't an HTML article.");
    }
    const contentLength = Number(response.headers.get("Content-Length") || 0);
    if (contentLength > 3 * 1024 * 1024) {
      throw new Error("Link isn't available. The article is too large to analyze.");
    }
    const html = await response.text();
    if (html.length > 3 * 1024 * 1024) {
      throw new Error("Link isn't available. The article is too large to analyze.");
    }
    const articleMatch = html.match(/<article\b[\s\S]*?<\/article>/i);
    const mainMatch = html.match(/<main\b[\s\S]*?<\/main>/i);
    if (!articleMatch && !mainMatch) {
      throw new Error("Link isn't available. The page doesn't contain an article.");
    }
    const text = decodeHtml(articleMatch?.[0] || mainMatch[0]).slice(0, 16000);
    if (text.length < 80) {
      throw new Error("Link isn't available. The page doesn't contain enough readable article text.");
    }
    return text;
  } catch (error) {
    if (
      error instanceof Error
      && (error.message.startsWith("Link isn't valid") || error.message.startsWith("Link isn't available"))
    ) {
      throw error;
    }
    throw new Error("Link isn't available. The approved article page could not be retrieved or read.");
  }
}
