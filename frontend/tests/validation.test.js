import assert from 'node:assert/strict';
import test from 'node:test';
import { validateText } from '../src/api/validation.js';

test('accepts a normal English claim', () => {
  assert.equal(validateText('Drinking bleach cures the flu and every virus.'), '');
});

test('rejects empty, short, long and non-English text', () => {
  assert.match(validateText('   '), /enter a text/);
  assert.match(validateText('Too short claim'), /at least 5 words/);
  assert.match(validateText('word '.repeat(1001)), /at most 5,000 characters/);
  assert.match(validateText('Uống nước chanh ấm mỗi sáng giúp diệt virus corona'), /Only English/);
  assert.match(validateText('12345 67890 11111 22222 33333'), /Only English/);
});
