import { VERDICTS } from '../theme.js';

export default function AssistantBar({ claim, result, onBack }) {
  const verdict = VERDICTS[result.verdict];

  return (
    <aside className="assistant-bar">
      <div className="assistant-context">
        <small>AI assistant · explaining the model assessment</small>
        <p>{claim.length > 180 ? `${claim.slice(0, 180)}…` : claim}</p>
        <span className="badge small" style={{ '--c': verdict.color }}>
          {verdict.label} · {Math.round(result.confidence * 100)}% model confidence
        </span>
      </div>
      <button className="ghost" onClick={onBack}>Back to result</button>
    </aside>
  );
}
