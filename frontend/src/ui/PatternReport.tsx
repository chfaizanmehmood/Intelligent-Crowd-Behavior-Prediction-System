import { BellRing, CalendarClock, Clock3, Film, Lightbulb, UsersRound } from 'lucide-react';
import { useEffect, useState } from 'react';
import { ApiError, getReport, type Pattern, type Report, type Slot } from '../api';
import { DAYS, hourName, ruleOf } from '../crowd';
import { DetailsModal } from './Details';
import { Button, Card, LEVELS, LevelBadge, Notice, StatTile, shortName } from './common';
import { Choice, INPUT } from './form';

const hours = (h: number) => `${hourName(h)} – ${hourName(h + 1)}`;
const minutes = (m: number) => m < 1 && m > 0 ? `${Math.round(m * 60)} s` : `${Math.round(m)} min`;
const colour = (s: Slot | undefined) => !s ? undefined : !s.unsafeShare ? 'rgba(15,159,110,.32)' : `rgba(${s.dangerousMinutes ? '220,38,38' : '217,119,6'},${0.35 + Math.min(s.unsafeShare, 1) * 0.65})`;

/** When the crowd leaves Safe, per weekday and hour, over many recordings. */
export function PatternReport({ review }: { review: (videoId: string) => void }) {
  const [days, setDays] = useState('7');
  const [camera, setCamera] = useState('');
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [slot, setSlot] = useState<Slot | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const load = () => { getReport(+days, camera).then(r => { setReport(r); setError(null); }).catch((e: ApiError) => setError(e.status === 404 ? 'Reports are not available because the backend is an older version. Restart the backend, then reload this page.' : e.message)); };
  useEffect(() => { setSlot(null); load(); }, [days, camera]);

  if (error) return <Notice kind="error">{error}</Notice>;
  if (!report) return <Card><div className="flex items-center gap-3 text-muted"><span className="spinner text-accent" /> Loading…</div></Card>;
  const { totals, slots, patterns } = report;
  const find = (wd: number, h: number) => slots.find(s => s.weekday === wd && s.hour === h);
  const sentence = (p: Pattern) => <><strong>{p.weekday === null ? '' : `${DAYS[p.weekday]}s, `}{hours(p.hour)}:</strong> the crowd left Safe on {p.unsafeDays} of {p.days} recorded days.</>;

  return (
    <>
      <div className="no-print flex flex-wrap items-center gap-4">
        <div className="w-full max-w-md"><Choice label="Period" value={days} onChange={setDays} options={[{ value: '7', label: '7 days' }, { value: '30', label: '30 days' }, { value: '90', label: '90 days' }, { value: '0', label: 'All' }]} /></div>
        <select aria-label="Camera or place" value={camera} onChange={e => setCamera(e.target.value)} className={`${INPUT} !w-60 !bg-surface`}><option value="">All cameras</option>{report.cameras.map(c => <option key={c}>{c}</option>)}</select>
      </div>

      {!totals.videos && (
        <Card title="Nothing to report yet">
          <p className="text-sm text-muted">{report.outsidePeriod ? `There are no recordings in this period, but ${report.outsidePeriod} from another time. Choose a longer period above.`
            : report.undated.length ? 'Your videos have no recording date yet, so they cannot be placed in the week. Set the date for each one below.' : 'A report is made from analysed videos that have a recording date.'}</p>
          <ol className="mt-4 grid gap-4 text-sm sm:grid-cols-3">{['Upload recordings of the same place from different days.', 'Enter the camera and when each recording started.', `After ${report.minDays} different days, this page names the hours that keep going wrong.`].map((t, k) => <li key={t} className="flex gap-3"><span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-accent-soft text-xs font-bold text-accent">{k + 1}</span>{t}</li>)}</ol>
        </Card>
      )}

      {totals.videos > 0 && <><div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Recordings" value={totals.videos} icon={<Film className="h-6 w-6" />} tone="blue" hint={`${totals.days} ${totals.days === 1 ? 'day' : 'days'}, ${minutes(totals.minutes)}`} />
        <StatTile label="Time above Safe" value={`${Math.round(totals.unsafeShare * 100)}%`} icon={<Clock3 className="h-6 w-6" />} tone="red" hint={`Dangerous for ${minutes(totals.dangerousMinutes)}`} />
        <StatTile label="Most people" value={totals.peakPeople} icon={<UsersRound className="h-6 w-6" />} tone="amber" hint={`average ${totals.averagePeople}`} />
        <StatTile label="Alerts answered" value={`${totals.alertsAnswered} of ${totals.alerts}`} icon={<BellRing className="h-6 w-6" />} tone="green" />
      </div>

      <Card title="Hours that need attention">
        {patterns.length ? (
          <ul className="space-y-4">{patterns.map(p => (
            <li key={`${p.weekday}-${p.hour}`} className="flex gap-4 rounded-xl border border-warn/40 bg-warn-soft/60 p-4 text-sm">
              <CalendarClock className="mt-0.5 h-5 w-5 shrink-0 text-warn" />
              <div className="space-y-1.5"><p>{sentence(p)}</p><p className="text-muted">Average {p.averagePeople} people, at most {p.peakPeople}.{p.mainSign && ` Most common pattern: ${ruleOf(p.mainSign)!.name.toLowerCase()}.`}</p>
                <p className="flex gap-2 font-medium"><Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-warn" />{ruleOf(p.mainSign)?.plan ?? 'Plan extra staff at this place before this hour.'}</p></div>
            </li>
          ))}</ul>
        ) : <p className="text-sm text-muted">No repeating hour found. An hour is listed when there are recordings from at least {report.minDays} different days and the crowd left Safe on half of them or more.</p>}
      </Card>

      <Card title="Week by hour">
        <div className="overflow-x-auto">
          <div className="grid min-w-[760px] gap-1" style={{ gridTemplateColumns: '84px repeat(24, minmax(0, 1fr))' }}>
            <span />{Array.from({ length: 24 }, (_, h) => <span key={h} className="flex justify-center pb-1 text-xs text-muted">{h % 3 === 0 ? <span className="whitespace-nowrap">{hourName(h)}</span> : ''}</span>)}
            {DAYS.map((d, wd) => [<span key={d} className="self-center text-xs font-medium">{d}</span>, ...Array.from({ length: 24 }, (_, h) => {
              const s = find(wd, h);
              const label = `${d}, ${hours(h)}: ${s ? `${Math.round(s.unsafeShare * 100)}% above Safe` : 'no recording'}`;
              return <button key={`${d}${h}`} disabled={!s} title={label} aria-label={label} onClick={() => setSlot(s!)} className={`h-8 rounded-lg transition disabled:!cursor-default disabled:!opacity-100 ${s ? 'hover:scale-110' : 'bg-page'} ${s && s === slot ? 'ring-2 ring-accent' : ''}`} style={{ background: colour(s) }} />;
            })])}
          </div>
        </div>
        <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-xs text-muted">{([['No recording', 'rgb(var(--page))'], ['Safe', 'rgba(15,159,110,.32)'], ['Reached Warning', 'rgba(217,119,6,.8)'], ['Reached Dangerous', 'rgba(220,38,38,.85)']] as const).map(([t, c]) => <span key={t} className="flex items-center gap-2"><span className="h-3 w-3 rounded-full border border-line" style={{ background: c }} />{t}</span>)}<span>Stronger colour: more of the time.</span></div>
        {slot && <div className="mt-5 flex flex-wrap gap-x-10 gap-y-3 border-t border-line pt-4 text-sm">{([['Hour', `${DAYS[slot.weekday]}, ${hours(slot.hour)}`], ['Recorded', `${slot.days} ${slot.days === 1 ? 'day' : 'days'}, ${minutes(slot.minutes)}`], ['Above Safe', `${Math.round(slot.unsafeShare * 100)}%`], ['People', `average ${slot.averagePeople}, most ${slot.peakPeople}`], ['Alerts', slot.alerts], ['Common pattern', ruleOf(slot.mainSign)?.name ?? 'None']] as const).map(([a, b]) => <div key={a}><div className="text-xs text-muted">{a}</div><div className="font-semibold">{b}</div></div>)}</div>}
      </Card>

      </>}
      {report.undated.length > 0 && (
        <Card title="Recordings without a date" className="no-print">
          <p className="mb-3 text-sm text-muted">These are left out until you say when they were recorded.</p>
          <ul className="max-h-56 divide-y divide-line overflow-y-auto text-sm">{report.undated.map(u => <li key={u.videoId} className="flex items-center justify-between gap-4 py-2 pr-2"><span title={u.filename} className="[overflow-wrap:anywhere]">{shortName(u.filename, 60)}</span><Button kind="plain" onClick={() => setEditing(u.videoId)}>Set date</Button></li>)}</ul>
        </Card>
      )}
      {editing && <DetailsModal videoId={editing} onClose={() => setEditing(null)} onSaved={load} />}

      {totals.videos > 0 && <Card title="Recordings in this period">
          <div className="overflow-x-auto"><table className="w-full text-left text-sm">
            <thead><tr className="border-b border-line text-xs text-muted">{['Recorded on', 'Camera or place', 'File', 'Most people', 'Alerts', 'Highest level', ''].map((h, k) => <th key={k} className="whitespace-nowrap pb-2.5 pr-4 font-medium">{h}</th>)}</tr></thead>
            <tbody>{report.videos.map(v => <tr key={v.videoId} className="border-b border-line/60 transition-colors last:border-0 hover:bg-accent-soft/40"><td className="whitespace-nowrap py-2 pr-4">{new Date(v.recordedAt).toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' })}</td><td className="pr-4">{v.camera || '—'}</td><td title={v.filename} className="min-w-[160px] pr-4 text-muted [overflow-wrap:anywhere]">{shortName(v.filename, 60)}</td><td className="pr-4 tabular-nums">{v.maxPeople}</td><td className="pr-4 tabular-nums">{v.alertCount}</td><td className="pr-4">{v.highestLevel && <LevelBadge level={LEVELS.indexOf(v.highestLevel as typeof LEVELS[number])} />}</td><td className="no-print text-right"><Button kind="plain" onClick={() => review(v.videoId)}>Open</Button></td></tr>)}</tbody>
          </table></div>
      </Card>}
    </>
  );
}
