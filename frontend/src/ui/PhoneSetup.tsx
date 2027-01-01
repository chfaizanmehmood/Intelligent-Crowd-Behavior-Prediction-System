import { Copy, Send, Smartphone } from 'lucide-react';
import { useEffect, useState } from 'react';
import { getPhone, phoneOff, phoneOn, phoneTest, type PhoneState } from '../api';
import { Button, Card } from './common';
import { useToast } from './toast';

const STEPS = ['Install the free app "ntfy" (Android or iPhone).', 'In the app, add a subscription and paste the channel name.', 'Press "Send a test message" here. The phone should ring.'];

/** Administrators switch the phone alerts on and give the channel name to field staff. */
export function PhoneSetup() {
  const toast = useToast();
  const [state, setState] = useState<PhoneState | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  useEffect(() => { getPhone().then(setState).catch(() => {}); }, []);
  const run = async (name: string, action: () => Promise<PhoneState | { sent: boolean }>, message: string) => {
    setBusy(name);
    try { const r = await action(); if ('enabled' in r) setState(r); toast('success', message); }
    catch (e) { toast('error', (e as Error).message); }
    finally { setBusy(null); }
  };
  const copy = () => navigator.clipboard.writeText(state!.channel!).then(() => toast('success', 'Channel name copied.')).catch(() => toast('error', 'Could not copy. Select the name and copy it by hand.'));
  if (!state) return null;
  return (
    <Card title="Phone alerts for field staff">
      {!state.enabled || !state.channel ? (
        <div className="flex flex-wrap items-center gap-4">
          <p className="min-w-[240px] flex-1 text-sm text-muted">Operators can send a Dangerous alert to the phones of staff on the ground. This is off now.</p>
          <Button loading={busy === 'on'} onClick={() => run('on', phoneOn, 'Phone alerts are on.')}><Smartphone className="h-4 w-4" /> Turn on</Button>
        </div>
      ) : <>
        <div className="grid gap-x-10 gap-y-6 md:grid-cols-2">
          <ol className="space-y-3 text-sm">{STEPS.map((s, k) => <li key={s} className="flex gap-3"><span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-accent-soft text-xs font-bold text-accent">{k + 1}</span><span className="pt-0.5">{s}</span></li>)}</ol>
          <div><div className="mb-2 text-sm font-semibold">Channel name</div>
            <div className="flex items-center gap-2"><code className="min-w-0 flex-1 select-all break-all rounded-xl border border-line bg-page/60 px-3.5 py-2.5 text-sm">{state.channel}</code><Button kind="plain" onClick={copy}><Copy className="h-4 w-4" /> Copy</Button></div>
            <p className="mt-2 text-xs text-muted">Anyone with this name can read the alerts. Give it only to your staff.</p></div>
        </div>
        <div className="mt-7 flex flex-wrap items-center gap-3 border-t border-line pt-5">
          <Button loading={busy === 'test'} onClick={() => run('test', phoneTest, 'Test message sent.')}><Send className="h-4 w-4" /> Send a test message</Button>
          <Button kind="plain" loading={busy === 'new'} onClick={() => { if (window.confirm('Make a new channel name? Phones on the old channel stop receiving alerts.')) run('new', phoneOn, 'New channel name made. Give it to your staff.'); }}>New channel name</Button>
          <Button kind="plain" loading={busy === 'off'} onClick={() => run('off', phoneOff, 'Phone alerts are off.')}>Turn off</Button>
        </div>
      </>}
    </Card>
  );
}
