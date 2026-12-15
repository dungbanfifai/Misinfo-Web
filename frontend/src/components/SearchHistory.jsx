import { useCallback, useEffect, useState } from 'react';
import { clearHistory, clearSession, deleteHistoryItem, listHistory, USE_MOCK } from '../api.js';
import { downloadFile, toCsv } from '../download.js';
import { formatTimeRange, groupBySession } from '../sessions.js';

const REFRESH_MS = 15000; // also picks up scans made in another tab or through /docs
const HISTORY_LIMIT = 50; // most recent saved scans shown, across sessions
const CSV_COLUMNS = ['id', 'created_at', 'username', 'session_id', 'label', 'prob_misleading', 'model_type', 'mode',
  'detected_area', 'topic', 'text'];

function formatTimestamp(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function SearchHistory({ expanded, onToggle, signedIn, sessionId, onSignIn }) {
  const [history, setHistory] = useState(null);
  const [error, setError] = useState('');
  const useMock = USE_MOCK;

  const load = useCallback(() => listHistory(HISTORY_LIMIT)
    .then((payload) => { setHistory(payload.items); setError(''); })
    .catch((requestError) => setError(requestError.message || 'Could not load search history.')), []);

  useEffect(() => {
    if (useMock || !signedIn) {
      setHistory(null);
      setError('');
      return undefined;
    }
    load();
    const timer = setInterval(load, REFRESH_MS);
    return () => clearInterval(timer);
  }, [useMock, signedIn, load]);

  const act = (request) => request.then(load).catch((requestError) => setError(requestError.message));
  const removeItem = (id) => act(deleteHistoryItem(id));
  const removeSession = (id) => {
    if (window.confirm('Delete every scan saved in this session?')) act(clearSession(id));
  };
  const removeAll = () => {
    if (window.confirm('Delete every saved scan?')) act(clearHistory());
  };
  const exportCsv = () => listHistory(HISTORY_LIMIT)
    .then((payload) => downloadFile('scan-history.csv', toCsv(payload.items, CSV_COLUMNS), 'text/csv'))
    .catch((requestError) => setError(requestError.message));

  return (
    <section className={`history-panel history-panel-compact ${expanded ? '' : 'is-collapsed'}`}>
      <header className="history-heading">
        <div className="history-heading-copy">
          <h2>Search History</h2>
        </div>
        <button
          className="search-history-toggle"
          type="button"
          aria-label={`${expanded ? 'Collapse' : 'Expand'} search history`}
          aria-expanded={expanded}
          aria-controls="search-history-content"
          onClick={onToggle}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="m11 5-5 5 5 5m6-10-5 5 5 5" />
          </svg>
        </button>
      </header>
      <div
        id="search-history-content"
        className={`search-history-content ${expanded ? '' : 'is-collapsed'}`}
        aria-hidden={!expanded}
      >
        {useMock ? (
          <p className="history-message">Search history is unavailable in demo mode.</p>
        ) : !signedIn ? (
          <div className="history-message">
            <p>You can scan without an account, but scans are not saved.</p>
            <p>Sign in to save each scan with its time, grouped by session.</p>
            <button className="ghost" type="button" onClick={onSignIn}>Sign in</button>
          </div>
        ) : error ? (
          <p className="history-message" role="alert">{error}</p>
        ) : history === null ? (
          <p className="history-message">Loading search history…</p>
        ) : history.length === 0 ? (
          <p className="history-message">Your scans will be saved here, grouped by session.</p>
        ) : (
          groupBySession(history).map((group) => (
            <section className="history-session" key={group.sessionId ?? 'none'}
              aria-label={`Session ${formatTimeRange(group.start, group.end)}`}>
              <header className="history-session-head">
                <strong>
                  {group.sessionId === null ? 'Earlier scans' : group.sessionId === sessionId ? 'This session' : 'Session'}
                </strong>
                <span>{formatTimeRange(group.start, group.end)} · {group.items.length} scan{group.items.length === 1 ? '' : 's'}</span>
                {group.sessionId !== null && (
                  <button className="link history-delete" type="button" onClick={() => removeSession(group.sessionId)}>
                    Delete session
                  </button>
                )}
              </header>
              <ol className="search-history-list">
                {group.items.map((item) => {
                  const misleading = Number(item.prob_misleading);
                  const confidence = Math.max(misleading, 1 - misleading);
                  return (
                    <li className="search-history-item" key={item.id}>
                      <p title={item.text}>{item.text}</p>
                      <div className="search-history-meta">
                        <span className={`history-verdict ${item.label}`}>
                          {item.label === 'misleading' ? 'Misleading' : 'Reliable'}
                        </span>
                        <span>{(confidence * 100).toFixed(1)}%</span>
                      </div>
                      <time dateTime={item.created_at}>{formatTimestamp(item.created_at)}</time>
                      <button className="link history-delete" type="button" onClick={() => removeItem(item.id)}
                        aria-label={`Delete scan ${item.id}`}>Delete</button>
                    </li>
                  );
                })}
              </ol>
            </section>
          ))
        )}
        {!useMock && signedIn && history?.length > 0 && (
          <div className="history-actions">
            <button className="ghost" type="button" onClick={exportCsv}>Export CSV</button>
            <button className="ghost" type="button" onClick={removeAll}>Clear all</button>
          </div>
        )}
      </div>
    </section>
  );
}
