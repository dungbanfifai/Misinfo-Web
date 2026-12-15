import assert from 'node:assert/strict';
import test from 'node:test';
import { createAuth } from '../auth.mjs';

const auth = createAuth({ secret: 'test' });
const bearer = (session) => `Bearer ${session.token}`;

test('a token proves who signed in and in which session', () => {
  const session = auth.issue('alex');
  assert.equal(session.username, 'alex');
  assert.deepEqual(auth.verify(bearer(session)), { username: 'alex', sessionId: session.sessionId });
  assert.equal(auth.verify(bearer(auth.issue('sam'))).username, 'sam');
});

test('every sign-in starts a new session', () => {
  const first = auth.issue('alex');
  const second = auth.issue('alex');
  assert.match(first.sessionId, /^[0-9a-f-]{36}$/);
  assert.notEqual(first.sessionId, second.sessionId);
});

test('rejects missing, tampered, forged, foreign and expired tokens', () => {
  const [payload, signature] = auth.issue('alex').token.split('.');
  const forged = Buffer.from(JSON.stringify({ username: 'sam', sessionId: 'x', exp: Date.now() * 2 })).toString('base64url');
  assert.equal(auth.verify(undefined), null);
  assert.equal(auth.verify('Bearer nonsense'), null);
  assert.equal(auth.verify(`Bearer ${forged}.${signature}`), null);      // another user's name, old signature
  assert.equal(auth.verify(`Bearer ${payload}.${signature}x`), null);
  assert.equal(createAuth({ secret: 'other' }).verify(`Bearer ${payload}.${signature}`), null);
  const expired = createAuth({ secret: 'test', hours: -1 });
  assert.equal(auth.verify(bearer(expired.issue('alex'))), null);
});
