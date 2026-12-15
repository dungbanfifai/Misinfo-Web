import assert from 'node:assert/strict';
import test from 'node:test';
import { toCsv } from '../src/download.js';

test('toCsv quotes cells and escapes quotes, commas and new lines', () => {
  const csv = toCsv([{ id: 1, text: 'He said "hi", then\nleft' }, { id: 2 }], ['id', 'text']);
  assert.equal(csv, '"id","text"\n"1","He said ""hi"", then\nleft"\n"2",""');
});
