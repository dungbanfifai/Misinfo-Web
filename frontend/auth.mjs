// Sign-in tokens for the Node API. Accounts and passwords live in the FastAPI back end (POST /users,
// POST /users/login); once it accepts a password, this file issues a signed token that expires.
// Each sign-in starts a new session id, so saved scans can be grouped by work session.
import { createHmac, randomBytes, randomUUID, timingSafeEqual } from "node:crypto";

function sameText(a, b) {
  const x = Buffer.from(String(a ?? ""));
  const y = Buffer.from(String(b ?? ""));
  return x.length === y.length && timingSafeEqual(x, y);
}

export function createAuth({ secret = randomBytes(32).toString("hex"), hours = 8 } = {}) {
  const sign = (payload) => createHmac("sha256", secret).update(payload).digest("base64url");

  return {
    // A new session for a user whose password was checked: { token, username, sessionId }.
    issue(username) {
      const session = { username, sessionId: randomUUID(), exp: Date.now() + hours * 3600_000 };
      const payload = Buffer.from(JSON.stringify(session)).toString("base64url");
      return { token: `${payload}.${sign(payload)}`, username, sessionId: session.sessionId };
    },
    // A valid "Bearer <token>" header: { username, sessionId }. Otherwise null.
    verify(header) {
      const [payload, signature] = String(header || "").replace(/^Bearer /, "").split(".");
      if (!payload || !signature || !sameText(signature, sign(payload))) return null;
      const data = JSON.parse(Buffer.from(payload, "base64url").toString());
      return data.exp > Date.now() ? { username: data.username, sessionId: data.sessionId } : null;
    },
  };
}
