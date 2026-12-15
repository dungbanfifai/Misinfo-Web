import assert from 'node:assert/strict';
import test from 'node:test';
import { validateArticleUrl } from '../src/api/articleLinks.js';
import { extractArticle } from '../src/api/shared.js';

test('allows approved article domains and their subdomains', () => {
  assert.equal(
    validateArticleUrl('https://www.reuters.com/world/article').hostname,
    'www.reuters.com',
  );
  assert.equal(
    validateArticleUrl('https://news.bbc.co.uk/story').hostname,
    'news.bbc.co.uk',
  );
  assert.equal(validateArticleUrl('https://research.university.edu/paper').hostname, 'research.university.edu');
  assert.equal(validateArticleUrl('https://www.university.ac.uk/research').hostname, 'www.university.ac.uk');
  assert.equal(validateArticleUrl('https://www.organization.org/report').hostname, 'www.organization.org');
  assert.equal(validateArticleUrl('https://www.city.gov/public-health').hostname, 'www.city.gov');
});

test('rejects domains outside the approved source list', () => {
  assert.throws(
    () => validateArticleUrl('https://example.com/article'),
    /Link isn't available/,
  );
  assert.throws(
    () => validateArticleUrl('https://reuters.com.example.com/article'),
    /Link isn't available/,
  );
});

test('rejects malformed, insecure, and local URLs', () => {
  assert.throws(() => validateArticleUrl('not a url'), /Link isn't valid/);
  assert.throws(() => validateArticleUrl('http://reuters.com/article'), /Link isn't valid/);
  assert.throws(() => validateArticleUrl('https://localhost/article'), /Link isn't valid/);
});

test('extracts readable content from an approved article page', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    headers: { get: () => 'text/html; charset=utf-8' },
    text: async () => `<article>${'A published article with supporting context. '.repeat(4)}</article>`,
  });

  try {
    const text = await extractArticle('https://www.reuters.com/world/article');
    assert.match(text, /published article with supporting context/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('blocks unapproved redirect destinations before fetching them', async () => {
  const originalFetch = globalThis.fetch;
  let fetchCount = 0;
  globalThis.fetch = async () => {
    fetchCount += 1;
    return {
      ok: false,
      status: 302,
      headers: { get: () => 'https://example.com/redirected-article' },
    };
  };

  try {
    await assert.rejects(
      extractArticle('https://www.reuters.com/world/article'),
      /Link isn't available/,
    );
    assert.equal(fetchCount, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
