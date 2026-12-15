import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { extractImageText, getModels, USE_MOCK } from '../api.js';
import { validateText } from '../api/validation.js';

export default function LandingInput({ onSubmit, busy }) {
  const [inputType, setInputType] = useState('Paragraph');
  const [text, setText] = useState('');
  const [url, setUrl] = useState('');
  const cardRef = useRef(null);
  const paragraphRef = useRef(null);
  const resizeFrame = useRef(0);
  const [models, setModels] = useState(null);
  const [modelType, setModelType] = useState('distilbert');
  const [mode, setMode] = useState('auto');
  const [area, setArea] = useState('');
  const [ocr, setOcr] = useState({ busy: false, error: '' });

  // OCR fills the text box; the user reviews the text, then runs the scan as usual.
  const readImage = (event) => {
    const file = event.target.files[0];
    event.target.value = ''; // allow choosing the same file again
    if (!file) return;
    if (file.size > 5_000_000) return setOcr({ busy: false, error: 'The image is too large (over 5 MB).' });
    setOcr({ busy: true, error: '' });
    extractImageText(file)
      .then((result) => { setText(result.text); setOcr({ busy: false, error: '' }); })
      .catch((error) => setOcr({ busy: false, error: error.message }));
  };

  useEffect(() => {
    if (USE_MOCK) return;
    getModels()
      .then((available) => { setModels(available); setArea(available.areas[0]?.id || ''); })
      .catch(() => setModels(null)); // picker stays hidden; the default model is still used
  }, []);

  const problem = inputType === 'Paragraph' && text.trim() ? validateText(text) : '';
  const modelChoice = { model_type: modelType, mode, ...(mode === 'manual' ? { area } : {}) };

  const submit = () => {
    if (busy || problem) return;
    if (inputType === 'Link') {
      if (url.trim()) onSubmit({ type: 'link', url: url.trim(), ...modelChoice });
    } else if (text.trim()) {
      onSubmit({ type: 'paragraph', text: text.trim(), ...modelChoice });
    }
  };

  const canSubmit =
    inputType === 'Link' ? Boolean(url.trim()) :
    Boolean(text.trim());
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;

  useLayoutEffect(() => {
    const card = cardRef.current;
    if (!card) return undefined;
    cancelAnimationFrame(resizeFrame.current);

    if (inputType !== 'Paragraph') {
      card.style.height = '';
      return undefined;
    }

    const paragraph = paragraphRef.current;
    if (paragraph) {
      paragraph.style.height = '180px';
      const maxHeight = Math.floor(window.innerHeight * 0.6);
      const contentHeight = paragraph.scrollHeight;
      const nextHeight = Math.min(Math.max(180, contentHeight), maxHeight);
      paragraph.style.height = `${nextHeight}px`;
      paragraph.style.overflowY = contentHeight > maxHeight ? 'auto' : 'hidden';
    }

    const currentHeight = card.getBoundingClientRect().height;
    card.style.height = 'auto';
    const targetHeight = text.trim() ? Math.max(232, card.offsetHeight) : 232;
    card.style.height = `${currentHeight}px`;
    resizeFrame.current = requestAnimationFrame(() => {
      card.style.height = `${targetHeight}px`;
    });

    return () => cancelAnimationFrame(resizeFrame.current);
  }, [inputType, text, canSubmit]);

  const changeInputType = (type) => {
    if (type !== inputType && cardRef.current) {
      cardRef.current.style.height = `${cardRef.current.getBoundingClientRect().height}px`;
    }
    setInputType(type);
  };

  return (
    <section
      ref={cardRef}
      className={`detection-card mode-${inputType.toLowerCase()}`}
    >
      <div className="detection-heading">
        <h1>Veracity Inspector</h1>
      </div>

      <div className={`landing-tabs position-${inputType.toLowerCase()}`} role="tablist" aria-label="Choose input type">
        {['Link', 'Paragraph'].map((type) => (
          <button
            key={type}
            type="button"
            role="tab"
            aria-selected={inputType === type}
            className={inputType === type ? 'active' : ''}
            onClick={() => changeInputType(type)}
          >
            {type === 'Link' ? 'Web URL' : 'Text Payload'}
          </button>
        ))}
      </div>

      <div className={`landing-panel landing-panel-${inputType.toLowerCase()} key-pop`} key={inputType}>
      {inputType === 'Link' && (
        <input
          className="landing-link"
          type="url"
          value={url}
          placeholder="Paste an article link..."
          onChange={(event) => setUrl(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              event.preventDefault();
              submit();
            }
          }}
        />
      )}

      {inputType === 'Paragraph' && (
        <textarea
          ref={paragraphRef}
          className="landing-paragraph"
          value={text}
          placeholder="Input..."
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
        />
      )}
      </div>

      {inputType === 'Paragraph' && (
        <div className="input-metadata" aria-live="polite">
          <span className={wordCount < 5 ? 'below-minimum' : ''}>Words: {wordCount} (min 5)</span>
          <span className={text.length > 5000 ? 'below-minimum' : ''}>Characters: {text.length} / 5000</span>
          {!models && <span>DistilBERT · Auto Router</span>}
          {!USE_MOCK && (
            <label className="image-upload">
              {ocr.busy ? 'Reading image...' : 'Read text from image'}
              <input type="file" accept="image/png,image/jpeg,image/webp" onChange={readImage} disabled={busy || ocr.busy} />
            </label>
          )}
        </div>
      )}
      {ocr.error && <p className="input-error" role="alert">{ocr.error}</p>}

      {problem && <p className="input-error" role="alert">{problem}</p>}

      {models && (
        <div className="model-picker">
          <label>
            Model
            <select value={modelType} onChange={(event) => setModelType(event.target.value)} disabled={busy}>
              {models.model_types.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </label>
          <label>
            Mode
            <select value={mode} onChange={(event) => setMode(event.target.value)} disabled={busy}>
              <option value="auto">Auto (router picks the area)</option>
              <option value="manual">Manual (choose the area)</option>
            </select>
          </label>
          {mode === 'manual' && (
            <label>
              Area
              <select value={area} onChange={(event) => setArea(event.target.value)} disabled={busy}>
                {models.areas.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
              </select>
            </label>
          )}
        </div>
      )}

      {canSubmit && (
        <button className="landing-check primary" type="button" onClick={submit} disabled={busy || Boolean(problem)}>
          {busy ? 'Analyzing...' : 'Run veracity scan'}
        </button>
      )}
    </section>
  );
}
