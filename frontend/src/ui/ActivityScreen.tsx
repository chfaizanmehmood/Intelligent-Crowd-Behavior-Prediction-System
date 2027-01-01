import { Download, RefreshCw, Search, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { getActivityLog, type LogEntry } from '../api';
import { Button, Card, Notice, Page, ago, localTime } from './common';
import { INPUT } from './form';
import { ClearActivity } from './Manage';
import { useToast } from './toast';

export const ACTION: Record<string, string> = {
  login: 'Sign-in', register: 'Account requested', 'upload-video': 'Video uploaded', 'analyze-video': 'Video analysed', 'predict-risk': 'Risk predicted',
  'generate-alert': 'Alerts generated', 'change-settings': 'Settings changed', 'phone-alert': 'Alert sent to phones', 'phone-setup': 'Phone alerts changed', 'create-user': 'User added', 'update-user': 'User changed',
  'remove-user': 'User removed', 'update-profile': 'Profile updated', 'change-password': 'Password changed',
  'answer-alert': 'Alert answered', 'video-details': 'Video details saved', 'delete-video': 'Video deleted', 'clear-log': 'Activity cleared',
};

export function LogTable({ entries, hideUser = false }: { entries: LogEntry[]; hideUser?: boolean }) {
  if (!entries.length) return <p className="py-4 text-center text-sm text-muted">Nothing recorded.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead><tr className="border-b border-line text-xs text-muted">{['Time', ...(hideUser ? [] : ['User']), 'Action', 'Details', 'Result'].map(h => <th key={h} className="pb-2.5 pr-4 font-medium">{h}</th>)}</tr></thead>
        <tbody>
          {entries.map(e => (
            <tr key={e.id} className="border-b border-line/60 last:border-0">
              <td className="whitespace-nowrap py-2.5 pr-4 text-muted">{localTime(e.at).toLocaleString()}</td>
              {!hideUser && <td className="whitespace-nowrap pr-4 font-medium">{e.username || '—'}</td>}
              <td className="whitespace-nowrap pr-4">{ACTION[e.action] ?? e.action}</td>
              <td className="min-w-[180px] py-2.5 pr-4 text-muted [overflow-wrap:anywhere]">{e.detail || '—'}</td>
              <td><span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${e.success ? 'bg-safe-soft text-safe' : 'bg-danger-soft text-danger'}`}>{e.success ? 'Done' : 'Failed'}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const PERIODS = [{ label: 'Any time', days: 0 }, { label: 'Last 24 hours', days: 1 }, { label: 'Last 7 days', days: 7 }, { label: 'Last 30 days', days: 30 }];

export function ActivityScreen() {
  const toast = useToast();
  const [entries, setEntries] = useState<LogEntry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [words, setWords] = useState('');
  const [user, setUser] = useState('');
  const [action, setAction] = useState('');
  const [days, setDays] = useState(0);
  const [shown, setShown] = useState(50);
  const [clearing, setClearing] = useState(false);

  const load = (announce = false) => { setBusy(true); getActivityLog().then(r => { setEntries(r.entries); setError(null); if (announce) toast('success', 'Log updated.'); }).catch(e => setError(e.message)).finally(() => setBusy(false)); };
  useEffect(() => { load(); }, []);

  const all = entries ?? [];
  const found = useMemo(() => all.filter(e =>
    (!user || e.username === user) && (!action || e.action === action)
    && (!days || Date.now() - localTime(e.at).getTime() < days * 86400000)
    && (!words || `${e.username} ${ACTION[e.action] ?? e.action} ${e.detail}`.toLowerCase().includes(words.toLowerCase()))), [entries, user, action, days, words]);
  useEffect(() => setShown(50), [user, action, days, words]);
  const signIns = useMemo(() => { const seen = new Set<string>(); return all.filter(e => e.action === 'login' && e.success && !seen.has(e.username) && seen.add(e.username)).slice(0, 6); }, [entries]);
  const failed = all.filter(e => e.action === 'login' && !e.success).length;

  const save = () => {        // a cell starting with = + - @ would be run as a formula by Excel, so it gets a quote in front
    const cell = (v: string) => `"${(/^[=+\-@]/.test(v) ? `'${v}` : v).replace(/"/g, '""')}"`;
    const rows = [['Time', 'User', 'Action', 'Details', 'Result'], ...found.map(e => [localTime(e.at).toLocaleString(), e.username, ACTION[e.action] ?? e.action, e.detail, e.success ? 'Done' : 'Failed'])];
    const url = URL.createObjectURL(new Blob(['\ufeff' + rows.map(r => r.map(cell).join(',')).join('\r\n')], { type: 'text/csv' }));
    const a = document.createElement('a'); a.href = url; a.download = 'icbps-activity-log.csv'; a.click(); URL.revokeObjectURL(url);
    toast('success', `${found.length} entries saved.`);
  };

  return (
    <Page title="Activity log" subtitle="Who did what and when." action={
      <div className="flex gap-2"><Button kind="plain" onClick={save} disabled={!found.length}><Download className="h-4 w-4" /> Save as CSV</Button><Button kind="plain" loading={busy} onClick={() => load(true)}>{!busy && <RefreshCw className="h-4 w-4" />} Refresh</Button><Button kind="danger" onClick={() => setClearing(true)}><Trash2 className="h-4 w-4" /> Clear log</Button></div>}>
      {clearing && <ClearActivity onClose={() => setClearing(false)} onDone={() => load()} />}
      {error && <Notice kind="error">{error}</Notice>}
      <div className="grid items-start gap-6 xl:grid-cols-[1fr_270px]">
        <Card>
          <div className="mb-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <label className="relative"><span className="sr-only">Search</span><Search className="absolute left-3 top-3 h-4 w-4 text-muted" /><input value={words} onChange={e => setWords(e.target.value)} placeholder="Search" className={`${INPUT} pl-9`} /></label>
            <select aria-label="User" value={user} onChange={e => setUser(e.target.value)} className={INPUT}><option value="">All users</option>{[...new Set(all.map(e => e.username))].filter(Boolean).sort().map(u => <option key={u}>{u}</option>)}</select>
            <select aria-label="Action" value={action} onChange={e => setAction(e.target.value)} className={INPUT}><option value="">All actions</option>{[...new Set(all.map(e => e.action))].map(a => <option key={a} value={a}>{ACTION[a] ?? a}</option>)}</select>
            <select aria-label="Period" value={days} onChange={e => setDays(+e.target.value)} className={INPUT}>{PERIODS.map(p => <option key={p.days} value={p.days}>{p.label}</option>)}</select>
          </div>
          {entries ? <LogTable entries={found.slice(0, shown)} /> : !error && <p className="text-sm text-muted">Loading…</p>}
          {found.length > shown && <div className="mt-4 text-center"><Button kind="plain" onClick={() => setShown(n => n + 50)}>Show more ({found.length - shown} left)</Button></div>}
        </Card>
        <Card title="Last sign-ins">
          <ul className="space-y-3 text-sm">{signIns.map(e => <li key={e.id} className="flex justify-between gap-3"><span className="truncate font-medium">{e.username}</span><span className="whitespace-nowrap text-muted">{ago(e.at)}</span></li>)}</ul>
          <div className="mt-5 border-t border-line pt-4 text-sm text-muted">Failed sign-ins: <strong className={failed ? 'text-danger' : 'text-ink'}>{failed}</strong></div>
        </Card>
      </div>
    </Page>
  );
}
