import { Check, UserPlus, X } from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';
import { changeUser, createUser, getActivityLog, getUsers, removeUser, type LogEntry, type ManagedUser, type User } from '../api';
import { LogTable } from './ActivityScreen';
import { Avatar } from './Avatar';
import { Button, Card, Modal, Notice, Page, ago } from './common';
import { Choice, Field } from './form';
import { useToast } from './toast';

const EMPTY = { fullName: '', username: '', password: '', role: 'operator' as User['role'] };

/** Administrators only: approve sign-ups, add, disable and remove people, reset passwords, see each person's activity. */
export function UsersScreen({ me, onChanged }: { me: User; onChanged: () => void }) {
  const toast = useToast();
  const [users, setUsers] = useState<ManagedUser[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState(EMPTY);
  const [open, setOpen] = useState<ManagedUser | null>(null);
  const [log, setLog] = useState<LogEntry[] | null>(null);
  const [password, setPassword] = useState('');
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);

  const load = () => getUsers().then(r => { setUsers(r.users); setError(null); return r.users; }).catch(e => { setError(e.message); return [] as ManagedUser[]; });
  useEffect(() => { load(); }, []);
  const act = async (work: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await work(); toast('success', done);
      const list = await load(); onChanged();
      setOpen(o => (o ? list.find(u => u.username === o.username) ?? null : null));
      return true;
    } catch (e) { toast('error', (e as Error).message); return false; } finally { setBusy(false); }
  };
  const show = (u: ManagedUser) => { setOpen(u); setPassword(''); setConfirming(false); setLog(null); getActivityLog(100, u.username).then(r => setLog(r.entries)).catch(() => setLog([])); };
  const add = async (e: FormEvent) => { e.preventDefault(); if (await act(() => createUser(form), `${form.username} can sign in now.`)) { setAdding(false); setForm(EMPTY); } };

  const waiting = (users ?? []).filter(u => u.pending), rest = (users ?? []).filter(u => !u.pending);
  const isMe = open?.username === me.username;
  return (
    <Page title="Users" subtitle="People who can use the system." action={<Button onClick={() => setAdding(true)}><UserPlus className="h-4 w-4" /> Add user</Button>}>
      {error && <Notice kind="error">{error}</Notice>}
      {waiting.length > 0 && (
        <Card title={`Waiting for approval (${waiting.length})`} className="border-warn/40">
          <ul className="divide-y divide-line">
            {waiting.map(u => (
              <li key={u.username} className="flex flex-wrap items-center gap-4 py-3 first:pt-0 last:pb-0">
                <Avatar user={u} size={40} /><div className="min-w-0 flex-1"><div className="font-semibold">{u.fullName}</div><div className="text-sm text-muted">@{u.username} · asked {ago(u.createdAt)}</div></div>
                <Button disabled={busy} onClick={() => act(() => changeUser(u.username, { active: true }), `${u.username} approved.`)}><Check className="h-4 w-4" /> Approve</Button>
                <Button kind="plain" disabled={busy} onClick={() => act(() => removeUser(u.username), `Request of ${u.username} declined.`)}><X className="h-4 w-4" /> Decline</Button>
              </li>
            ))}
          </ul>
        </Card>
      )}
      <Card>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead><tr className="border-b border-line text-xs text-muted">{['Person', 'Role', 'Status', 'Last sign-in', 'Videos', 'Logged actions', ''].map((h, k) => <th key={k} className="whitespace-nowrap pb-3 pr-4 font-medium">{h}</th>)}</tr></thead>
            <tbody>
              {rest.map(u => (
                <tr key={u.username} className="border-b border-line/60 transition-colors last:border-0 hover:bg-accent-soft/40">
                  <td className="py-3 pr-4"><div className="flex items-center gap-3"><Avatar user={u} /><div><div className="font-semibold">{u.fullName || u.username}{u.username === me.username && <span className="font-normal text-muted"> (you)</span>}</div><div className="text-xs text-muted">@{u.username}</div></div></div></td>
                  <td className="pr-4 capitalize">{u.role}</td>
                  <td className="pr-4"><span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${u.active ? 'bg-safe-soft text-safe' : 'bg-page text-muted'}`}>{u.active ? 'Active' : 'Disabled'}</span></td>
                  <td className="whitespace-nowrap pr-4 text-muted">{u.lastSignIn ? ago(u.lastSignIn) : 'Never'}</td>
                  <td className="pr-4 tabular-nums">{u.videoCount}</td><td className="pr-4 tabular-nums">{u.actionCount}</td>
                  <td className="w-px"><Button kind="plain" onClick={() => show(u)}>Manage</Button></td>
                </tr>
              ))}
              {!users && !error && <tr><td colSpan={7} className="py-6 text-center text-muted">Loading…</td></tr>}
            </tbody>
          </table>
        </div>
      </Card>

      {adding && (
        <Modal title="Add user" onClose={() => setAdding(false)}>
          <form onSubmit={add} className="space-y-4">
            <Choice label="Role" value={form.role} onChange={role => setForm({ ...form, role })} options={[{ value: 'operator', label: 'Operator' }, { value: 'admin', label: 'Admin' }]} />
            <Field label="Full name" value={form.fullName} onChange={e => setForm({ ...form, fullName: e.target.value })} autoComplete="off" />
            <Field label="Username" value={form.username} onChange={e => setForm({ ...form, username: e.target.value })} autoComplete="off" />
            <Field label="First password" type="password" value={form.password} onChange={e => setForm({ ...form, password: e.target.value })} autoComplete="new-password" hint="At least 8 characters. They can change it in My profile." />
            <Button type="submit" loading={busy} disabled={!form.username || !form.password} className="w-full">Add user</Button>
          </form>
        </Modal>
      )}
      {open && (
        <Modal title={open.fullName || open.username} onClose={() => setOpen(null)} wide>
          <div className="flex flex-wrap items-center gap-4">
            <Avatar user={open} size={56} />
            <div className="min-w-0 flex-1 text-sm text-muted">@{open.username} · <span className="capitalize">{open.role}</span> · {open.active ? 'active' : 'disabled'}<br />Member since {new Date(open.createdAt).toLocaleDateString()}</div>
            {!isMe && <div className="flex flex-wrap gap-2">
              <Button kind="plain" disabled={busy} onClick={() => act(() => changeUser(open.username, { active: !open.active }), open.active ? `${open.username} can no longer sign in.` : `${open.username} can sign in again.`)}>{open.active ? 'Disable' : 'Enable'}</Button>
              <Button kind="plain" disabled={busy} onClick={() => act(() => changeUser(open.username, { role: open.role === 'admin' ? 'operator' : 'admin' }), 'Role changed.')}>{open.role === 'admin' ? 'Make operator' : 'Make admin'}</Button>
            </div>}
          </div>
          {isMe ? <p className="mt-4 text-sm text-muted">This is you. Change your own details in My profile.</p> : (
            <div className="mt-6 flex flex-wrap items-end gap-3 border-t border-line pt-5">
              <Field label="Set a new password" type="password" value={password} onChange={e => setPassword(e.target.value)} autoComplete="new-password" className="min-w-[220px] flex-1" />
              <Button kind="plain" disabled={busy || password.length < 8} onClick={async () => { if (await act(() => changeUser(open.username, { password }), 'New password set.')) setPassword(''); }}>Set password</Button>
              {!confirming ? <Button kind="danger" onClick={() => setConfirming(true)}>Remove user</Button> : (
                <div className="w-full rounded-xl bg-danger-soft p-4 text-sm text-danger">Remove {open.username} for good? Their videos and log entries stay.
                  <div className="mt-3 flex gap-2"><Button kind="danger" loading={busy} onClick={() => act(() => removeUser(open.username), `${open.username} removed.`)}>Yes, remove</Button><Button kind="plain" onClick={() => setConfirming(false)}>Cancel</Button></div></div>
              )}
            </div>
          )}
          <h3 className="mb-3 mt-6 border-t border-line pt-5 text-[15px] font-semibold">Activity</h3>
          <div className="max-h-72 overflow-y-auto">{log ? <LogTable entries={log} hideUser /> : <p className="text-sm text-muted">Loading…</p>}</div>
        </Modal>
      )}
    </Page>
  );
}
