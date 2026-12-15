import { useEffect, useRef, useState } from 'react';
import { checkClaim, currentSession, currentUser, explainResult, signOut, USE_MOCK } from './api.js';
import { validateText } from './api/validation.js';
import VerdictCard from './components/VerdictCard.jsx';
import Composer from './components/Composer.jsx';
import AssistantBar from './components/AssistantBar.jsx';
import LandingInput from './components/LandingInput.jsx';
import SearchHistory from './components/SearchHistory.jsx';
import SiteHeader from './components/SiteHeader.jsx';
import DataInsights from './components/DataInsights.jsx';
import AboutContact from './components/AboutContact.jsx';
import SignInDialog from './components/SignInDialog.jsx';

const THEME_STORAGE_KEY = 'eye-of-veracity-theme';
const HISTORY_STORAGE_KEY = 'eye-of-veracity-history-expanded';
const PAGE_PATHS = {
  Detection: '/detection',
  About: '/about',
  Chatbot: '/chatbot',
  Contact: '/contact',
};
const PATH_PAGES = {
  '/': 'Detection',
  '/detection': 'Detection',
  '/about': 'About',
  '/chatbot': 'Chatbot',
  '/contact': 'Contact',
};

function getPageFromPath(pathname) {
  const normalizedPath = pathname.toLowerCase().replace(/\/+$/, '') || '/';
  return PATH_PAGES[normalizedPath] || 'Detection';
}

function getInitialTheme() {
  const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
  if (savedTheme === 'light' || savedTheme === 'dark') return savedTheme;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getInitialHistoryExpanded() {
  const savedState = window.localStorage.getItem(HISTORY_STORAGE_KEY);
  if (savedState === 'true') return true;
  if (savedState === 'false') return false;
  return !window.matchMedia('(max-width: 760px)').matches;
}

let nextId = 1;
const uid = () => nextId++;

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [mode, setMode] = useState('check'); // 'check' | 'assistant'
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [assistantContext, setAssistantContext] = useState(null);
  const [historyExpanded, setHistoryExpanded] = useState(getInitialHistoryExpanded);
  const [navPage, setNavPage] = useState(() => getPageFromPath(window.location.pathname));
  const bottom = useRef(null);
  // Signing in is optional: guests can use every tool, but only signed-in scans are saved to history.
  const [user, setUser] = useState(currentUser);
  const [signInOpen, setSignInOpen] = useState(false);

  useEffect(() => {
    const askToSignIn = () => { setUser(null); setSignInOpen(true); }; // fired by api.js on a 401 (expired sign-in)
    window.addEventListener('auth-required', askToSignIn);
    return () => window.removeEventListener('auth-required', askToSignIn);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem(HISTORY_STORAGE_KEY, String(historyExpanded));
  }, [historyExpanded]);

  useEffect(() => {
    const syncPageFromLocation = () => {
      const page = getPageFromPath(window.location.pathname);
      setNavPage(page);
      const canonicalPath = PAGE_PATHS[page];
      if (window.location.pathname !== canonicalPath) {
        window.history.replaceState(null, '', canonicalPath);
      }
    };

    syncPageFromLocation();
    window.addEventListener('popstate', syncPageFromLocation);
    return () => window.removeEventListener('popstate', syncPageFromLocation);
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const push = (m) => setMessages((prev) => [...prev, { id: uid(), ...m }]);
  const patch = (id, fn) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? fn(m) : m)));
  const navigateToPage = (page) => {
    const path = PAGE_PATHS[page] || PAGE_PATHS.Detection;
    if (window.location.pathname !== path) window.history.pushState(null, '', path);
    setNavPage(page);
  };

  // ---- fact-check flow ----
  async function runCheck(payload) {
    const text = typeof payload === 'string'
      ? payload
      : payload.type === 'link'
      ? `Article link: ${payload.url}`
      : payload.text;
    push({ role: 'user', kind: 'text', text });
    const loadingId = uid();
    setMessages((p) => [...p, { id: loadingId, role: 'bot', kind: 'loading' }]);
    setBusy(true);
    try {
      const result = await checkClaim(payload);
      patch(loadingId, () => ({ id: loadingId, role: 'bot', kind: 'result', result, text }));
    } catch (err) {
      patch(loadingId, () => ({
        id: loadingId, role: 'bot', kind: 'error',
        text: err.message || 'Could not analyse that. Please try again.',
        retry: payload,
      }));
    } finally {
      setBusy(false);
      navigateToPage('Chatbot');
    }
  }

  // ---- assistant explanation flow ----
  function startAssistant(claim, result) {
    const context = { claim, result };
    setAssistantContext(context);
    setMode('assistant');
    push({
      role: 'system',
      kind: 'note',
      text: 'The assistant explains the model assessment. It does not independently verify the claim.',
    });
    runAssistant('', context);
  }

  async function runAssistant(question, context = assistantContext) {
    if (!context) return;
    if (question) push({ role: 'user', kind: 'text', text: question });
    const aiId = uid();
    setMessages((p) => [...p, { id: aiId, role: 'bot', kind: 'assistant', text: '' }]);
    setBusy(true);
    const history = messages
      .filter((m) => m.kind === 'text' || m.kind === 'assistant')
      .slice(-10)
      .map((m) => ({ side: m.role === 'user' ? 'user' : 'assistant', text: m.text }));
    if (question) history.push({ side: 'user', text: question });
    try {
      const response = await explainResult({
        ...context,
        question,
        history,
      });
      patch(aiId, (m) => ({ ...m, text: response.text, source: response.source }));
    } catch (error) {
      patch(aiId, (m) => ({
        ...m,
        kind: 'error',
        text: error.message || 'The assistant could not explain this result. Please try again.',
      }));
    } finally {
      setBusy(false);
    }
  }

  function endAssistant() {
    setMode('check');
    push({ role: 'system', kind: 'note', text: 'Returned to fact-check results.' });
  }

  const send = (payload) => (
    mode === 'assistant'
      ? runAssistant(typeof payload === 'string' ? payload : payload.text)
      : runCheck(payload)
  );
  const newChat = () => {
    setMessages([]);
    setMode('check');
    setAssistantContext(null);
  };
  const launchInput = (payload) => runCheck(payload);

  const header = (
    <>
      <SiteHeader
        activePage={navPage}
        onNavigate={navigateToPage}
        theme={theme}
        onToggleTheme={() => setTheme((current) => current === 'dark' ? 'light' : 'dark')}
        user={user}
        onSignIn={USE_MOCK ? undefined : () => setSignInOpen(true)}
        onSignOut={() => { signOut(); setUser(null); }}
      />
      {signInOpen && (
        <SignInDialog
          onSignedIn={(name) => { setUser(name); setSignInOpen(false); }}
          onClose={() => setSignInOpen(false)}
        />
      )}
    </>
  );

  if (navPage !== 'Chatbot') {
    return (
      <div className="landing-page">
        <div className="conveyor-background" aria-hidden="true" />
        {header}

        {navPage === 'About' ? (
          <DataInsights onOpenScanner={() => navigateToPage('Detection')} />
        ) : navPage === 'Contact' ? (
          <AboutContact
            onOpenScanner={() => navigateToPage('Detection')}
            onOpenInsights={() => navigateToPage('About')}
          />
        ) : (
          <main className={`dashboard-layout section-slide ${historyExpanded ? '' : 'history-collapsed'}`}>
            <aside className={`search-history-sidebar ${historyExpanded ? '' : 'is-collapsed'}`}>
              <SearchHistory
                expanded={historyExpanded}
                onToggle={() => setHistoryExpanded((current) => !current)}
                signedIn={Boolean(user)}
                sessionId={user ? currentSession() : null}
                onSignIn={() => setSignInOpen(true)}
              />
            </aside>

            <div className="dashboard-center">
              <LandingInput onSubmit={launchInput} busy={busy} />
            </div>

            <aside className="assessment-panel">
              <h2>Detection &amp; XAI Assessment</h2>
              <p>Run a scan to see the verdict, model confidence, and explanation here.</p>
              <div className="assessment-placeholder">
                <span className="assessment-mark" aria-hidden="true">◎</span>
                <span>Awaiting a claim or article</span>
                <small>Results are model assessments, not independent proof.</small>
              </div>
            </aside>
          </main>
        )}
      </div>
    );
  }

  return (
    <div className="app chat-app section-slide">
      {header}
      <header className="topbar">
        <div className="modes" role="tablist">
          <button className={mode === 'check' ? 'on' : ''} onClick={endAssistant} disabled={mode === 'check'}>
            Fact-check
          </button>
          <button
            className={mode === 'assistant' ? 'on' : ''}
            onClick={() => setMode('assistant')}
            disabled={!assistantContext || mode === 'assistant'}
          >
            AI assistant
          </button>
        </div>
        <button className="ghost" onClick={newChat}>New chat</button>
      </header>

      {mode === 'assistant' && assistantContext && (
        <AssistantBar
          {...assistantContext}
          onBack={endAssistant}
        />
      )}

      <main className="chat" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty chatbot-welcome">
            <h2 className="chatbot-welcome-heading">Hello! How may I assist you today?</h2>
            <p>Choose Link or Paragraph below. I’ll analyse it and explain the model’s assessment.</p>
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`row ${m.role}`}>
            {m.kind === 'text' && <div className="bubble">{m.text}</div>}
            {m.kind === 'note' && <div className="note">{m.text}</div>}
            {m.kind === 'loading' && (
              <div className="bubble typing">
                <span>Analyzing...</span>
                <i /><i /><i />
              </div>
            )}
            {m.kind === 'assistant' && (
              <div className="bubble ai-assistant">
                <small>{m.source === 'ai' ? 'AI assistant' : 'Model-guided explanation'}</small>
                <p>{m.text || 'Thinking…'}</p>
              </div>
            )}
            {m.kind === 'error' && (
              <div className="bubble error">
                {m.text}{' '}
                {m.retry && <button className="link" onClick={() => runCheck(m.retry)}>Retry</button>}
              </div>
            )}
            {m.kind === 'result' && (
              <VerdictCard result={m.result} originalText={m.text} onExplain={startAssistant} />
            )}
          </div>
        ))}
        <div ref={bottom} />
      </main>

      <Composer
        onSend={send}
        busy={busy}
        chatOnly
        placeholder={
          mode === 'assistant'
            ? 'Ask a follow-up about this result… (Enter to send, Shift+Enter for new line)'
            : 'Paste text to fact-check… (Enter to send, Shift+Enter for new line)'
        }
        submitLabel={mode === 'assistant' ? 'Ask' : 'Check'}
        validate={mode === 'check' ? validateText : undefined}
      />
    </div>
  );
}
