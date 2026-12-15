const NAV_ITEMS = [
  { page: 'Detection', label: 'SCANNER' },
  { page: 'About', label: 'DATA INSIGHTS' },
  { page: 'Chatbot', label: 'CHATBOT' },
  { page: 'Contact', label: 'ABOUT & CONTACT' },
];

export default function SiteHeader({ activePage, onNavigate, theme, onToggleTheme, user, onSignIn, onSignOut }) {
  return (
    <header className="site-header">
      <button className="brand" onClick={() => onNavigate('Detection')} aria-label="Detection home">
        <span className="brand-logo-stack" aria-hidden="true">
          <img className="brand-logo brand-logo-light" src="/EyeBlack.gif" alt="" />
          <img className="brand-logo brand-logo-dark" src="/Eye.gif" alt="" />
        </span>
        <span className="brand-copy">
          <strong>THE EYES OF VERACITY</strong>
          <small>Your reliable fact checking website</small>
        </span>
      </button>

      <nav className={`site-nav nav-position-${activePage.toLowerCase()}`} aria-label="Primary navigation">
        {NAV_ITEMS.map(({ page, label }) => (
          <button
            key={page}
            className={activePage === page ? 'active' : ''}
            aria-current={activePage === page ? 'page' : undefined}
            onClick={() => onNavigate(page)}
          >
            {label}
          </button>
        ))}
      </nav>

      <div className="header-actions">
        <button className="theme-toggle" type="button" onClick={onToggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
          aria-pressed={theme === 'dark'}>
          <span className="theme-toggle-track" aria-hidden="true">
            <span className="theme-toggle-thumb">
              <img src={theme === 'dark' ? '/DarkMode.png' : '/LightMode.png'} alt="" />
            </span>
          </span>
        </button>
        {onSignIn && (user ? (
          <button className="sign-in-cta" type="button" onClick={onSignOut}>Sign out ({user})</button>
        ) : (
          <button className="sign-in-cta" type="button" onClick={onSignIn}>Sign in</button>
        ))}
      </div>
    </header>
  );
}
