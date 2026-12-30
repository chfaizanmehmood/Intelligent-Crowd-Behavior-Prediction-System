import { BellRing, CheckCircle2, Clock3, ShieldAlert, ShieldCheck, Timer, TriangleAlert } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { frameUrl, type AlertEvent } from '../api';
import { adviceFor, beep, nextScore } from '../crowd';
import { display } from '../display';
import type { Live } from '../live';
import { momentOf, type Watch } from '../moment';
import { AlertList, useAnswers } from './Alerts';
import { Player } from './Player';
import { AreaMap, BAND_BG, Card, FewPeople, LEVELS, LEVEL_BADGE, LEVEL_COLOR, LevelBadge, Page, StatTile, TimeChart, Waiting, areaCounts, seconds, shortName } from './common';
import { Choice } from './form';

const TITLE = 'Risk and alerts';
const LEVEL_ICON = [ShieldCheck, ShieldAlert, TriangleAlert];
const KIND: Record<AlertEvent['kind'], string> = { current: 'Level rose', predicted: 'Expected soon', cleared: 'Back to Safe' };

/** How dangerous it is, what is coming, and what staff should do and did about it. */
export function RiskScreen({ videoId, live, watch, goUpload }: { videoId: string | null; live: Live; watch: Watch; goUpload: () => void }) {
  const [show, setShow] = useState<AlertEvent['kind'] | 'all'>('all');
  const { find, answer } = useAnswers(videoId);
  const risk = live.risk, ready = !!videoId && live.status !== 'error' && live.steps.length > 0 && !!live.frameSize;
  const m = ready ? momentOf(live, watch.at) : null;
  const due = (risk?.alerts ?? []).filter(a => m && a.time_s <= m.step.timeS);
  const known = useRef<number | null>(null);
  useEffect(() => {              // a new alert was reached while playing: sound (the level panel and the red frame show it too)
    if (known.current !== null && due.length > known.current && watch.playing && due[due.length - 1].kind !== 'cleared' && display().sound) beep();
    known.current = due.length;
  }, [due.length]);

  if (!m || !videoId) return <Page title={TITLE}><Waiting videoId={videoId} live={live} goUpload={goUpload} /></Page>;
  const Icon = LEVEL_ICON[m.now ?? 0], alerts = risk?.alerts ?? [];
  const list = alerts.filter(a => show === 'all' || a.kind === show), open = alerts.filter(a => a.kind !== 'cleared' && !find(a)).length;
  const now = risk?.level.map(l => l[0]) ?? [], stepS = risk && risk.timeS.length > 1 ? risk.timeS[1] - risk.timeS[0] : 0.2;
  const at = LEVELS.map((_, k) => now.filter(v => v === k).length), highest = now.length ? Math.max(...now) : null, first = now.findIndex(l => l > 0);
  const from = live.steps.length - now.length, worst = live.steps.filter((_, k) => k >= from && now[k - from] === highest);   // while the level was highest
  const areas = worst.map(s => areaCounts(s.density, live.grid.width, live.grid.height)).reduce((a, b) => a.map((v, k) => v + b[k]), Array(9).fill(0) as number[]).map(v => v / Math.max(worst.length, 1));

  return (
    <Page title={TITLE} subtitle={watch.video ? `${shortName(watch.video.originalFilename, 60)} · ${seconds(watch.video.durationSeconds)}` : 'How dangerous it is and what to do'}>
      <FewPeople live={live} average={live.steps.reduce((a, s) => a + s.count, 0) / live.steps.length} />
      <div className="grid items-start gap-6 xl:grid-cols-[1fr_330px]">
        <Player videoId={videoId} live={live} step={m.step} at={m.k} setAt={watch.setAt} playing={watch.playing} setPlaying={watch.setPlaying} risk={{ level: m.now, alerts }} />
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-1">
          <section aria-live="polite" className="overflow-hidden rounded-2xl border border-line bg-surface shadow-card">
            {m.now === null ? <p className="flex items-center gap-2 p-6 text-sm text-muted"><span className="spinner text-accent" />The first prediction appears after a moment of video.</p> : <>
              <div className={`flex items-center gap-4 p-5 transition-colors duration-300 ${LEVEL_BADGE[m.now]}`}>
                <Icon className="h-11 w-11 shrink-0" strokeWidth={1.7} /><div><div className="text-sm font-medium opacity-80">Crowd level now</div><div className="text-[28px] font-bold leading-tight">{LEVELS[m.now]}</div></div>
              </div>
              <div aria-hidden className="flex gap-1 px-5 pt-5">{LEVELS.map((l, i) => <span key={l} className="h-2 flex-1 rounded-full transition-colors duration-300" style={{ background: i <= m.now! ? LEVEL_COLOR[m.now!] : 'rgb(var(--line))' }} />)}</div>
              <div className="flex items-center justify-between gap-3 p-5"><div><div className="text-sm font-semibold">Coming up</div><div className="text-xs text-muted">{m.next! > m.now ? 'Expected to get worse' : m.next! < m.now ? 'Expected to ease' : 'No change expected'}</div></div><LevelBadge level={m.next} /></div>
            </>}
          </section>
          <Card title="What to do">
            <ul className="space-y-3 text-sm">{adviceFor(m.now ?? 0, m.next ?? 0, m.busiest).map(a => <li key={a} className="flex gap-3"><CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-accent" />{a}</li>)}</ul>
            <p className="mt-4 border-t border-line pt-3 text-xs text-muted">General steps. Your site's own safety plan comes first.</p>
          </Card>
        </div>
      </div>

      <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Highest level" value={<LevelBadge level={highest} />} icon={<ShieldAlert className="h-6 w-6" />} tone="amber" />
        <StatTile label="Alerts to answer" value={open} icon={<BellRing className="h-6 w-6" />} tone={open ? 'red' : 'green'} hint={`of ${alerts.filter(a => a.kind !== 'cleared').length} raised`} />
        <StatTile label="First left Safe at" value={first < 0 ? 'Never' : seconds(risk!.timeS[first])} icon={<Clock3 className="h-6 w-6" />} tone="blue" />
        <StatTile label="Time in Dangerous" value={seconds(at[2] * stepS)} icon={<Timer className="h-6 w-6" />} tone="red" />
      </div>

      <Card>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-[15px] font-semibold">Alerts</h2>
          <div className="no-print w-full max-w-[540px]"><Choice label="Which alerts" value={show} onChange={setShow} options={(['all', 'current', 'predicted', 'cleared'] as const).map(k => ({ value: k, label: k === 'all' ? 'All' : KIND[k] }))} /></div>
        </div>
        {list.length ? <AlertList alerts={list} find={find} answer={answer} jump={watch.jump} /> : <p className="text-sm text-muted">{alerts.length ? 'No alerts of this type.' : 'No alerts so far.'}</p>}
      </Card>

      {risk && <>
        <Card title="Risk through the video">
          <TimeChart times={risk.timeS} yMax={1} height={270} cursor={m.now === null ? undefined : m.step.timeS}
            bands={[{ from: 0, to: risk.riskConfig.warning_threshold, color: BAND_BG[0], label: 'Safe' }, { from: risk.riskConfig.warning_threshold, to: risk.riskConfig.danger_threshold, color: BAND_BG[1], label: 'Warning' }, { from: risk.riskConfig.danger_threshold, to: 1, color: BAND_BG[2], label: 'Dangerous' }]}
            lines={[{ name: 'Level at that moment', color: '#0ea5e9', values: risk.score.map(s => s[0]) }, { name: 'Expected next', color: '#8291ad', dashed: true, values: risk.score.map(nextScore) }]} />
        </Card>
        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Time at each level">
            <div className="flex h-4 overflow-hidden rounded-full">{at.map((n, k) => n > 0 && <span key={k} style={{ flex: n, background: LEVEL_COLOR[k] }} />)}</div>
            <ul className="mt-5 space-y-3 text-sm">{LEVELS.map((l, k) => <li key={l} className="flex items-center gap-3"><LevelBadge level={k} /><span className="ml-auto tabular-nums text-muted">{seconds(at[k] * stepS)}</span><span className="w-12 text-right font-semibold tabular-nums">{Math.round(at[k] / Math.max(now.length, 1) * 100)}%</span></li>)}</ul>
          </Card>
          <Card title={highest ? `Where people were during ${LEVELS[highest]}` : 'Where people were'}><AreaMap values={areas} digits={1} image={frameUrl(videoId, (worst[0] ?? live.steps[0]).frameIndex)} ratio={live.frameSize!.width / live.frameSize!.height} /><p className="mt-3 text-xs text-muted">Average number of people detected in each part of the picture.</p></Card>
        </div>
      </>}
    </Page>
  );
}
