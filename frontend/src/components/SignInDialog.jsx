import { useEffect, useRef, useState } from 'react';
import { signIn } from '../api.js';

// Same rules as backend/users.py, checked here first for instant feedback.
const USERNAME_RULE = /^[A-Za-z0-9_.-]{3,32}$/;
const MIN_PASSWORD = 8;

function accountProblem(username, password, confirm) {
  if (!USERNAME_RULE.test(username)) return 'Username: 3 to 32 characters, letters, digits, dot, dash or underscore only.';
  if (password.length < MIN_PASSWORD) return `Password: at least ${MIN_PASSWORD} characters.`;
  if (password !== confirm) return 'The two passwords are not the same.';
  return '';
}

export default function SignInDialog({ onSignedIn, onClose }) {
  const ref = useRef(null);
  const [register, setRegister] = useState(false);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [state, setState] = useState({ busy: false, error: '' });

  useEffect(() => { ref.current.showModal(); }, []);

  const switchMode = () => {
    setRegister((current) => !current);
    setConfirm('');
    setState({ busy: false, error: '' });
  };

  const submit = (event) => {
    event.preventDefault();
    const problem = register ? accountProblem(username.trim(), password, confirm) : '';
    if (problem) return setState({ busy: false, error: problem });
    setState({ busy: true, error: '' });
    signIn(username.trim(), password, register)
      .then(onSignedIn)
      .catch((error) => setState({ busy: false, error: error.message }));
  };

  const title = register ? 'Create account' : 'Sign in';
  return (
    <dialog ref={ref} className="sign-in-dialog" onClose={onClose} aria-labelledby="sign-in-title">
      <form onSubmit={submit} noValidate>
        <h2 id="sign-in-title">{title}</h2>
        <p>
          {register
            ? 'Your own account keeps your own history. Each sign-in is one session.'
            : 'Sign in to save your scans. Each sign-in is one session in your history.'}
        </p>
        <label>
          Username
          <input value={username} onChange={(event) => setUsername(event.target.value)} autoComplete="username"
            maxLength={32} required autoFocus />
        </label>
        <label>
          Password
          <input type="password" value={password} onChange={(event) => setPassword(event.target.value)}
            autoComplete={register ? 'new-password' : 'current-password'} maxLength={128} required />
        </label>
        {register && (
          <label>
            Confirm password
            <input type="password" value={confirm} onChange={(event) => setConfirm(event.target.value)}
              autoComplete="new-password" maxLength={128} required />
          </label>
        )}
        {register && <small className="sign-in-hint">Username 3-32 characters (letters, digits, . - _). Password at least {MIN_PASSWORD} characters.</small>}
        {state.error && <p className="input-error" role="alert">{state.error}</p>}
        <div className="sign-in-actions">
          <button type="button" className="ghost" onClick={() => ref.current.close()}>Cancel</button>
          <button type="submit" className="primary" disabled={state.busy}>
            {state.busy ? 'Please wait...' : title}
          </button>
        </div>
        <p className="sign-in-switch">
          {register ? 'Already have an account?' : 'No account yet?'}{' '}
          <button type="button" className="link" onClick={switchMode}>{register ? 'Sign in' : 'Create one'}</button>
        </p>
      </form>
    </dialog>
  );
}
