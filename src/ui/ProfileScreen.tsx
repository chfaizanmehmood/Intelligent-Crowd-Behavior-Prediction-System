import { Camera, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { changePassword, getMyActivity, removePhoto, saveName, uploadPhoto, type LogEntry, type User } from '../api';
import { Avatar } from './Avatar';
import { LogTable } from './ActivityScreen';
import { Button, Card, Page } from './common';
import { Field } from './form';
import { useToast } from './toast';

export function ProfileScreen({ user, onChange, photoVersion }: { user: User; onChange: (u: User) => void; photoVersion: number }) {
  const toast = useToast();
  const picker = useRef<HTMLInputElement>(null);
  const [name, setName] = useState(user.fullName);
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [again, setAgain] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [mine, setMine] = useState<LogEntry[]>([]);
  const refresh = () => { getMyActivity().then(r => setMine(r.entries)).catch(() => {}); };
  useEffect(refresh, [user]);

  const run = async (what: string, work: () => Promise<unknown>, done: string) => {
    setBusy(what);
    try { await work(); toast('success', done); } catch (e) { toast('error', (e as Error).message); } finally { setBusy(null); refresh(); }
  };
  const savePassword = (e: FormEvent) => {
    e.preventDefault();
    if (next !== again) { toast('error', 'The two new passwords are not the same.'); return; }
    run('password', async () => { await changePassword(current, next); setCurrent(''); setNext(''); setAgain(''); }, 'Password changed.');
  };

  return (
    <Page title="My profile" subtitle="Your picture, name and password.">
      <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
        <Card className="text-center">
          <div className="relative mx-auto w-fit">
            <Avatar user={user} size={128} version={photoVersion} />
            <button onClick={() => picker.current?.click()} disabled={busy === 'photo'} aria-label="Change picture" title="Change picture" className="absolute bottom-0 right-0 grid h-11 w-11 place-items-center rounded-full border-4 border-surface bg-accent text-white hover:bg-accent-dark">{busy === 'photo' ? <span className="spinner" /> : <Camera className="h-[18px] w-[18px]" />}</button>
          </div>
          <input ref={picker} type="file" accept="image/png,image/jpeg,image/webp" className="hidden" onChange={e => { const f = e.target.files?.[0]; e.target.value = ''; if (f) run('photo', async () => onChange(await uploadPhoto(f)), 'Picture updated.'); }} />
          <div className="mt-4 text-lg font-bold">{user.fullName || user.username}</div>
          <div className="text-sm text-muted">@{user.username} · <span className="capitalize">{user.role}</span></div>
          {user.hasPhoto && <Button kind="plain" className="mt-5" disabled={busy === 'photo'} onClick={() => run('photo', async () => onChange(await removePhoto()), 'Picture removed.')}><Trash2 className="h-4 w-4" /> Remove picture</Button>}
          <p className="mt-4 text-xs text-muted">Click the camera to change your picture. JPG or PNG, up to 5 MB. The middle square is used.</p>
        </Card>
        <div className="space-y-6">
          <Card title="Name">
            <form className="space-y-4" onSubmit={e => { e.preventDefault(); run('name', async () => onChange(await saveName(name)), 'Name saved.'); }}>
              <Field label="Full name" value={name} onChange={e => setName(e.target.value)} />
              <Button type="submit" loading={busy === 'name'} disabled={!name.trim() || name.trim() === user.fullName}>Save name</Button>
            </form>
          </Card>
          <Card title="Password">
            <form className="space-y-4" onSubmit={savePassword}>
              <div className="grid items-start gap-4 lg:grid-cols-3">
                <Field label="Current password" type="password" value={current} onChange={e => setCurrent(e.target.value)} autoComplete="current-password" />
                <Field label="New password" type="password" value={next} onChange={e => setNext(e.target.value)} autoComplete="new-password" hint="At least 8 characters." />
                <Field label="Repeat password" type="password" value={again} onChange={e => setAgain(e.target.value)} autoComplete="new-password" />
              </div>
              <Button type="submit" loading={busy === 'password'} disabled={!current || !next || !again}>Change password</Button>
            </form>
          </Card>
        </div>
      </div>
      <Card title="My recent activity"><LogTable entries={mine.slice(0, 8)} hideUser /></Card>
    </Page>
  );
}
