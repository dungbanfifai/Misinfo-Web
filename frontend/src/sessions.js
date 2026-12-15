// Group saved scans (newest first, as GET /history returns them) by sign-in session.
// Each group: { sessionId, items, start, end }; start/end are the first and last scan times (ISO strings).
// Scans saved before sessions existed (sessionId null) form one group of their own.
export function groupBySession(items) {
  const groups = new Map();
  for (const item of items) {
    const key = item.session_id ?? null;
    if (!groups.has(key)) groups.set(key, { sessionId: key, items: [] });
    groups.get(key).items.push(item);
  }
  return [...groups.values()].map((group) => ({
    ...group,
    start: group.items[group.items.length - 1].created_at,
    end: group.items[0].created_at,
  }));
}

// "06/12/2026, 19:04 – 19:20" on one day, otherwise both full date-times.
export function formatTimeRange(startIso, endIso, locale) {
  const start = new Date(startIso);
  const end = new Date(endIso);
  if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime())) return `${startIso} – ${endIso}`;
  const full = (date) => date.toLocaleString(locale, { dateStyle: 'short', timeStyle: 'short' });
  if (full(start) === full(end)) return full(start); // same minute
  const sameDay = start.toDateString() === end.toDateString();
  return `${full(start)} – ${sameDay ? end.toLocaleTimeString(locale, { timeStyle: 'short' }) : full(end)}`;
}
