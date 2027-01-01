import { Check, Smartphone } from 'lucide-react';
import { useEffect, useState } from 'react';
import { answerAlert, getAnswers, getSent, sendToPhones, type AlertAction, type AlertAnswer, type AlertEvent, type PhoneMessages } from '../api';
import { ACTIONS, cleanMessage } from '../crowd';
import { Button, LEVEL_COLOR, ago, seconds } from './common';
import { INPUT } from './form';
import { useToast } from './toast';

const same = (a: AlertEvent, r: AlertAnswer) => r.kind === a.kind && Math.abs(r.timeS - a.time_s) < 0.11;

/** What staff did about the alerts of a video, kept on the server. */
export function useAnswers(videoId: string | null) {
  const toast = useToast();
  const [answers, setAnswers] = useState<AlertAnswer[]>([]);
  useEffect(() => { setAnswers([]); if (videoId) getAnswers(videoId).then(r => setAnswers(r.responses)).catch(() => {}); }, [videoId]);
  const answer = (a: AlertEvent, action: AlertAction) => { if (videoId) answerAlert(videoId, a.time_s, a.kind, action).then(r => { setAnswers(r.responses); toast('success', 'Response saved.'); }).catch(e => toast('error', e.message)); };
  const find = (a: AlertEvent) => answers.find(r => same(a, r));
  return { find, answer };
}

/** Alerts sent to the phones of field staff. Only a Dangerous alert that was really raised can be sent, and only by a person. */
export function usePhone(videoId: string | null) {
  const toast = useToast();
  const [state, setState] = useState<PhoneMessages>({ enabled: false, messages: [] });
  const [sending, setSending] = useState<number | null>(null);
  useEffect(() => { setState({ enabled: false, messages: [] }); if (videoId) getSent(videoId).then(setState).catch(() => {}); }, [videoId]);
  const send = async (a: AlertEvent) => {
    if (!videoId || sending !== null) return;
    setSending(a.time_s);
    try { setState(await sendToPhones(videoId, a.time_s, a.kind)); toast('success', 'Sent to the phones of field staff.'); }
    catch (e) { toast('error', (e as Error).message); }
    finally { setSending(null); }
  };
  const sentAt = (a: AlertEvent) => state.messages.find(m => m.kind === a.kind && Math.abs(m.timeS - a.time_s) < 0.11);
  return { enabled: state.enabled, sending, send, sentAt, can: (a: AlertEvent) => a.kind === 'current' && a.level === 2 };
}
export type Phone = ReturnType<typeof usePhone>;

export function PhoneButton({ alert, phone, wide = false }: { alert: AlertEvent; phone: Phone; wide?: boolean }) {
  const done = phone.sentAt(alert);
  if (done) return <span title={`${done.username} · ${ago(done.at)}`} className={`inline-flex items-center gap-1.5 text-sm font-semibold text-safe ${wide ? 'w-full justify-center py-2' : ''}`}><Check className="h-4 w-4" /> Sent to phones</span>;
  if (!phone.enabled) return null;
  return <Button className={wide ? 'w-full' : '!py-2 !text-sm'} loading={phone.sending === alert.time_s} disabled={phone.sending !== null} onClick={() => phone.send(alert)}><Smartphone className="h-4 w-4" /> Send to field staff</Button>;
}

export function AlertList({ alerts, find, answer, jump, phone }: { phone?: Phone; alerts: AlertEvent[]; find: (a: AlertEvent) => AlertAnswer | undefined; answer: (a: AlertEvent, action: AlertAction) => void; jump?: (t: number) => void }) {
  return (
    <ul className="divide-y divide-line">
      {alerts.map(a => {
        const done = find(a), needs = a.kind !== 'cleared';
        return (
          <li key={`${a.kind}${a.time_s}`} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3 text-sm first:pt-0 last:pb-0">
            <span className="h-9 w-1 shrink-0 rounded-full" style={{ background: LEVEL_COLOR[a.level] }} />
            {jump ? <button onClick={() => jump(a.time_s)} title="Show this moment" className="w-10 text-left font-semibold tabular-nums text-accent hover:underline">{seconds(a.time_s)}</button> : <span className="w-10 font-semibold tabular-nums">{seconds(a.time_s)}</span>}
            <span className="min-w-[180px] max-w-xs flex-1"><span className="block font-medium">{cleanMessage(a.message)}</span>{done && <span className="block text-xs text-muted">{done.username} · {ago(done.at)}</span>}</span>
            {phone && phone.can(a) && <PhoneButton alert={a} phone={phone} />}
            {needs && (
              <select aria-label={`Response to the alert at ${seconds(a.time_s)}`} value={done?.action ?? ''} onChange={e => answer(a, e.target.value as AlertAction)} className={`${INPUT} !w-52 !py-2 !text-sm ${done ? '' : '!border-warn/60'}`}>
                <option value="" disabled>Record action taken</option>{ACTIONS.map(x => <option key={x.id} value={x.id}>{x.label}</option>)}
              </select>
            )}
          </li>
        );
      })}
    </ul>
  );
}
