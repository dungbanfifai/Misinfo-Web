import assert from 'node:assert/strict';
import test from 'node:test';
import { formatTimeRange, groupBySession } from '../src/sessions.js';

const scan = (id, session, time) => ({ id, session_id: session, created_at: `2026-12-06T${time}:00Z` });

test('groups scans by session, newest session first, with start and end times', () => {
  const groups = groupBySession([
    scan(5, 'b', '10:30'), scan(4, 'b', '10:10'),
    scan(3, 'a', '09:20'), scan(2, 'a', '09:05'),
    scan(1, null, '08:00'),
  ]);
  assert.deepEqual(groups.map((g) => [g.sessionId, g.items.map((i) => i.id)]), [['b', [5, 4]], ['a', [3, 2]], [null, [1]]]);
  assert.equal(groups[0].start, '2026-12-06T10:10:00Z');
  assert.equal(groups[0].end, '2026-12-06T10:30:00Z');
  assert.deepEqual(groupBySession([]), []);
});

test('formats a time range', () => {
  const sameDay = formatTimeRange('2026-12-06T09:05:00Z', '2026-12-06T09:20:00Z', 'en-GB');
  assert.match(sameDay, /^06\/12\/2026, \d\d:\d\d – \d\d:\d\d$/);
  assert.doesNotMatch(formatTimeRange('2026-12-06T09:05:10Z', '2026-12-06T09:05:50Z', 'en-GB'), /–/); // same minute
  assert.equal(formatTimeRange('bad', 'worse', 'en-GB'), 'bad – worse');
});
