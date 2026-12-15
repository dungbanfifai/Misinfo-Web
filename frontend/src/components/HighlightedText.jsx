import { VERDICTS } from '../theme.js';

// Shows the user's original text with each analysed claim highlighted.
export default function HighlightedText({ text, claims, activeIndex, onPick }) {
  const spots = claims
    .map((c, i) => ({ i, start: text.indexOf(c.text), len: c.text.length, status: c.status }))
    .filter((s) => s.start >= 0)
    .sort((a, b) => a.start - b.start);

  const parts = [];
  let cursor = 0;
  spots.forEach((s) => {
    if (s.start < cursor) return; // overlapping, skip
    if (s.start > cursor) parts.push(<span key={`t${cursor}`}>{text.slice(cursor, s.start)}</span>);
    parts.push(
      <mark
        key={`m${s.i}`}
        className={`hl ${activeIndex === s.i ? 'active' : ''}`}
        style={{ '--c': VERDICTS[s.status].color }}
        onClick={() => onPick(s.i)}
        title={VERDICTS[s.status].label}
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && onPick(s.i)}
      >
        {text.slice(s.start, s.start + s.len)}
      </mark>
    );
    cursor = s.start + s.len;
  });
  if (cursor < text.length) parts.push(<span key="tail">{text.slice(cursor)}</span>);

  return <p className="highlighted">{parts}</p>;
}
