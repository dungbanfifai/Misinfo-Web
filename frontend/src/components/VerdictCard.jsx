import { useState } from 'react';
import { VERDICTS } from '../theme.js';
import ProbabilityChart from './ProbabilityChart.jsx';
import ClaimsChart from './ClaimsChart.jsx';
import HighlightedText from './HighlightedText.jsx';
import ModelPerformanceChart from './ModelPerformanceChart.jsx';
import AreaRadarChart from './AreaRadarChart.jsx';
import { USE_MOCK, verifyClaim } from '../api.js';
import { downloadJson } from '../download.js';

const EVIDENCE_VERDICTS = { real_news: 'Supported', fake_news: 'Contradicted', unverified: 'Unverified' };

export default function VerdictCard({ result, originalText, onExplain }) {
  const [active, setActive] = useState(null);
  const [feedback, setFeedback] = useState(null);
  const [evidence, setEvidence] = useState(null); // null | 'loading' | { error } | /verify response
  const v = VERDICTS[result.verdict];
  const lowConfidence = result.confidence < 0.6;

  const checkEvidence = () => {
    setEvidence('loading');
    verifyClaim(result.input_text || originalText)
      .then(setEvidence)
      .catch((error) => setEvidence({ error: error.message }));
  };
  const exportResult = () => downloadJson(`prediction-${result.id ?? Date.now()}.json`, { text: originalText, ...result });

  return (
    <article className="verdict-card">
      <header className="verdict-head" style={{ '--c': v.color }}>
        <span className="badge">
          <span aria-hidden="true">{v.icon}</span> {v.label}
        </span>
        <span className="conf">{Math.round(result.confidence * 100)}% confidence</span>
      </header>

      <p className="summary">{result.summary}</p>
      {result.model?.topic && <p className="topic">Topic: {result.model.topic}</p>}
      {result.saved === true && <p className="verdict-saved">Saved to your history (this session).</p>}
      {result.saved === false && <p className="verdict-saved">Not saved: sign in to keep your scans.</p>}
      {lowConfidence && (
        <p className="warn">
          ⚠ Low confidence. Treat this as a model hint and check primary sources.
        </p>
      )}

      <div className="charts">
        <ProbabilityChart
          probabilities={result.probabilities}
          verdict={result.verdict}
          confidence={result.confidence}
        />
        <ClaimsChart claims={result.claims} />
        <AreaRadarChart model={result.model} />
        <ModelPerformanceChart metrics={result.test_metrics} />
      </div>

      <h4>Analysed text</h4>
      <HighlightedText
        text={originalText}
        claims={result.claims}
        activeIndex={active}
        onPick={setActive}
      />

      {active !== null && (
        <div className="claim-detail" style={{ '--c': VERDICTS[result.claims[active].status].color }}>
          <strong>{VERDICTS[result.claims[active].status].label}</strong>
          <p>{result.claims[active].explanation}</p>
          <ul className="sources">
            {result.claims[active].sources.map((s) => (
              <li key={s.url}>
                <a href={s.url} target="_blank" rel="noreferrer noopener">{s.title}</a>
                <span>{s.snippet}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <details>
        <summary>Red flags ({result.red_flags.length})</summary>
        <ul>{result.red_flags.map((f) => <li key={f}>{f}</li>)}</ul>
      </details>

      <footer className="card-actions">
        <button className="primary" onClick={() => onExplain(originalText, result)}>
          Explain this result
        </button>
        {!USE_MOCK && (
          <button type="button" onClick={checkEvidence} disabled={evidence === 'loading'}>
            {evidence === 'loading' ? 'Checking evidence…' : 'Check evidence'}
          </button>
        )}
        <button type="button" onClick={exportResult}>Export JSON</button>
        <span className="spacer" />
        <button
          className={feedback === 'up' ? 'on' : ''}
          onClick={() => setFeedback('up')}
          aria-label="Helpful"
        >👍</button>
        <button
          className={feedback === 'down' ? 'on' : ''}
          onClick={() => setFeedback('down')}
          aria-label="Report wrong result"
        >👎</button>
      </footer>
      {evidence && evidence !== 'loading' && (
        <section className="evidence-panel" aria-live="polite">
          {evidence.error ? (
            <p className="input-error" role="alert">{evidence.error}</p>
          ) : (
            <>
              <h4>
                Evidence check: {evidence.verdict ? EVIDENCE_VERDICTS[evidence.verdict] : 'closest trusted passages'}
              </h4>
              <p>{evidence.reasoning}</p>
              <ol className="sources">
                {evidence.evidence.map((e) => (
                  <li key={`${e.source}-${e.page}-${e.distance}`}>
                    <strong>{e.source}, p. {e.page}</strong> (distance {Number(e.distance).toFixed(2)}, lower is closer)
                    <span>{e.text.length > 280 ? `${e.text.slice(0, 280)}…` : e.text}</span>
                  </li>
                ))}
              </ol>
            </>
          )}
        </section>
      )}
      {result.model && result.test_metrics && (
        <p className="model-evaluation">
          {result.test_metrics.metric?.toLowerCase().includes('f1')
            ? <>Held-out test set mean: {Math.round(result.test_metrics.overall.macro_f1 * 1000) / 10}% macro-F1 across datasets.</>
            : <>Held-out test set: {Math.round(result.test_metrics.overall.accuracy * 1000) / 10}% accuracy,
              {' '}{Math.round(result.test_metrics.overall.macro_f1 * 1000) / 10}% macro-F1
              {' '}({result.test_metrics.overall.samples.toLocaleString()} examples).</>}
          {' '}These are dataset-level metrics, not a guarantee this individual claim is correct.
        </p>
      )}
      <p className="disclaimer">This trained classifier identifies patterns in its training data; it does not independently verify claims. Check primary sources.</p>
    </article>
  );
}
