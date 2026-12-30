import { CheckCircle2 } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { login, register, setToken, type User } from '../api';
import { CrowdScene } from './CrowdScene';
import { Logo } from './Logo';
import { Button } from './common';
import { Choice, Field } from './form';

export function LoginScreen({ onLoggedIn }: { onLoggedIn: (user: User) => void }) {
  const [mode, setMode] = useState<'in' | 'up' | 'sent'>('in');
  const [role, setRole] = useState<User['role']>('operator');
  const [fullName, setFullName] = useState('');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [again, setAgain] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const show = (m: 'in' | 'up') => { setMode(m); setError(null); setPassword(''); setAgain(''); };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (mode === 'up' && password !== again) { setError('The two passwords are not the same.'); return; }
    setBusy(true); setError(null);
    try {
      if (mode === 'up') { await register(username.trim(), password, fullName.trim()); setMode('sent'); }
      else { const r = await login(username.trim(), password, role); setToken(r.token); onLoggedIn(r.user); }
    } catch (err) { const m = (err as Error).message; setError(m[0].toUpperCase() + m.slice(1)); }
    finally { setBusy(false); }
  };
  const link = 'font-semibold text-accent hover:underline';

  return (
    <div className="relative min-h-screen overflow-hidden bg-navy">
      <CrowdScene />
      <div className="absolute inset-0 bg-gradient-to-r from-navy/45 via-transparent to-navy/60" />
      <div className="absolute inset-x-0 bottom-0 h-1/2 bg-gradient-to-t from-navy to-transparent" />
      <div className="relative mx-auto grid min-h-screen max-w-7xl items-center gap-10 px-6 py-10 lg:grid-cols-[1fr_420px] lg:px-12">
        <div className="lg:self-stretch lg:py-10">
          <div className="flex h-full flex-col justify-between gap-10">
            <Logo size={46} />
            <h1 className="hidden max-w-xl text-[44px] font-bold leading-[1.12] tracking-tight text-white lg:block">See how a crowd is moving, before it becomes a problem.</h1>
          </div>
        </div>
        <div className="mx-auto w-full login-card dark max-w-md rounded-3xl border border-sky-400/35 p-8 text-ink shadow-2xl">
          {mode === 'sent' ? (
            <div className="py-6 text-center">
              <CheckCircle2 className="mx-auto h-12 w-12 text-safe" />
              <h2 className="mt-4 text-2xl font-bold">Request sent</h2>
              <p className="mt-2 text-[15px] text-muted">An administrator needs to approve <strong className="text-ink">{username.trim()}</strong>. You can sign in after that.</p>
              <Button className="mt-6 w-full" onClick={() => show('in')}>Back to sign in</Button>
            </div>
          ) : (
            <form onSubmit={submit} className="space-y-4">
              <h2 className="text-2xl font-bold">{mode === 'in' ? 'Sign in' : 'Create an account'}</h2>
              {mode === 'in' && <Choice label="Sign in as" value={role} onChange={setRole} options={[{ value: 'operator', label: 'Operator' }, { value: 'admin', label: 'Admin' }]} />}
              {mode === 'up' && <Field label="Full name" value={fullName} onChange={e => setFullName(e.target.value)} autoComplete="name" />}
              <Field label="Username" value={username} onChange={e => setUsername(e.target.value)} autoComplete="username" autoCapitalize="none" />
              <Field label="Password" type="password" value={password} onChange={e => setPassword(e.target.value)} autoComplete={mode === 'in' ? 'current-password' : 'new-password'} hint={mode === 'up' ? 'At least 8 characters.' : undefined} />
              {mode === 'up' && <Field label="Repeat password" type="password" value={again} onChange={e => setAgain(e.target.value)} autoComplete="new-password" />}
              {error && <div role="alert" className="rounded-xl bg-danger-soft px-3.5 py-2.5 text-sm text-danger">{error}</div>}
              <Button type="submit" loading={busy} disabled={!username || !password || (mode === 'up' && (!fullName || !again))} className="w-full !py-3">{mode === 'in' ? 'Sign in' : 'Send request'}</Button>
              <p className="pt-1 text-center text-sm text-muted">{mode === 'in'
                ? <>New here? <button type="button" className={link} onClick={() => show('up')}>Create an account</button></>
                : <>Already have an account? <button type="button" className={link} onClick={() => show('in')}>Sign in</button></>}</p>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
