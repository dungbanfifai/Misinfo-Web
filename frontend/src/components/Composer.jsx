import { useState } from 'react';

export default function Composer({ onSend, busy, placeholder, submitLabel = 'Check', chatOnly = false, validate }) {
  const [text, setText] = useState('');
  const [inputType, setInputType] = useState('paragraph');
  const [url, setUrl] = useState('');
  const problem = validate && inputType === 'paragraph' && text.trim() ? validate(text) : '';

  const submit = () => {
    if (busy) return;
    if (inputType === 'link') {
      const target = url.trim();
      if (!target) return;
      onSend({ type: 'link', url: target });
      setUrl('');
    } else {
      const target = text.trim();
      if (!target || problem) return;
      onSend({ type: 'paragraph', text: target });
      setText('');
    }
  };

  return (
    <form
      className="composer"
      onSubmit={(e) => { e.preventDefault(); submit(); }}
    >
      <div className="composer-inputs">
        {!chatOnly && (
        <div className="input-tabs" role="tablist" aria-label="Claim input type">
          {[
            ['link', 'Link'],
            ['paragraph', 'Paragraph'],
          ].map(([type, label]) => (
            <button
              key={type}
              type="button"
              role="tab"
              aria-selected={inputType === type}
              className={inputType === type ? 'on' : ''}
              onClick={() => setInputType(type)}
              disabled={busy}
            >
              {label}
            </button>
          ))}
        </div>
        )}

        {inputType === 'link' && (
          <input
            className="link-input"
            type="url"
            value={url}
            placeholder="https://example.com/article"
            onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); submit(); } }}
          />
        )}

        {inputType === 'paragraph' && (
          <textarea
            value={text}
            rows={2}
            placeholder={placeholder}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
            }}
          />
        )}
        {problem && <p className="input-error" role="alert">{problem}</p>}
      </div>
      <button className="primary" disabled={
        busy ||
        Boolean(problem) ||
        (inputType === 'link' && !url.trim()) ||
        (inputType === 'paragraph' && !text.trim())
      }>
        {busy ? 'Analyzing...' : submitLabel}
      </button>
    </form>
  );
}
