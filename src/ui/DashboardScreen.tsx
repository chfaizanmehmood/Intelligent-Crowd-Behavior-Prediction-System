import { BellRing, Clock3, Film, Trash2, TriangleAlert, Upload } from 'lucide-react';
import { useEffect, useState } from 'react';
import { frameUrl, getActivityLog, getMyActivity, getReport, getVideos, type LogEntry, type Overview, type Pattern, type User, type VideoRow } from '../api';
import { type Live } from '../live';
import { ACTION } from './ActivityScreen';
import { hourName, DAYS } from '../crowd';
import type { Tab } from '../nav';
import { DeleteVideos } from './Manage';
import { Button, Card, LEVELS, LEVEL_COLOR, LevelBadge, Page, ProgressBar, StatTile, ago, seconds, shortName } from './common';

const levelOf = (v: VideoRow) => { const k = LEVELS.indexOf(v.highestLevel as typeof LEVELS[number]); return k < 0 ? null : k; };

export function DashboardScreen({ user, live, overview, go, watch }: { user: User; live: Live; overview: Overview | null; go: (t: Tab) => void; watch: (id: string) => void }) {
  const [videos, setVideos] = useState<VideoRow[] | null>(null);
  const [attention, setAttention] = useState<Pattern | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const running = live.status === 'starting' || live.status === 'running';
  const admin = user.role === 'admin';
  const [deleting, setDeleting] = useState<VideoRow | null>(null);
  const load = () => {
    getVideos().then(r => setVideos(r.videos)).catch(() => setVideos([]));
    getReport(30, '').then(r => setAttention(r.patterns[0] ?? null)).catch(() => {});
    (admin ? getActivityLog(8) : getMyActivity()).then(r => setLog(r.entries.slice(0, 7))).catch(() => {});
  };
  useEffect(load, [live.status === 'done']);

  const done = (videos ?? []).filter(v => v.status === 'analysed');
  const bars = done.slice(0, 10).reverse();
  const most = Math.max(...bars.map(v => v.maxPeople ?? 0), 1);
  const share = done.length ? LEVELS.map((_, k) => done.filter(v => levelOf(v) === k).length) : [0, 0, 0];

  return (
    <Page title="Dashboard" subtitle={`Hello, ${user.fullName || user.username}`} action={<Button onClick={() => go('upload')}><Upload className="h-4 w-4" /> Analyse a new video</Button>}>
      {(overview?.pendingUsers ?? 0) > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-warn/40 bg-warn-soft px-5 py-3 text-sm font-medium text-ink">
          {overview!.pendingUsers === 1 ? '1 person is' : `${overview!.pendingUsers} people are`} waiting for an account.<Button kind="plain" onClick={() => go('users')}>Review</Button></div>
      )}
      {attention && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-warn/40 bg-warn-soft px-5 py-3 text-sm text-ink">
          <span><strong>{attention.weekday === null ? '' : `${DAYS[attention.weekday]}s, `}{hourName(attention.hour)} – {hourName(attention.hour + 1)}</strong> needs attention: the crowd left Safe on {attention.unsafeDays} of {attention.days} recorded days.</span><Button kind="plain" onClick={() => go('reports')}>See the report</Button></div>
      )}
      {running && <Card><div className="mb-2 flex items-center gap-2 text-sm font-semibold"><span className="spinner text-accent" /> Analysing a video, {Math.round((live.processed / Math.max(live.total, 1)) * 100)}%<Button kind="plain" onClick={() => go('results')} className="ml-auto">Watch</Button></div><ProgressBar value={live.processed / Math.max(live.total, 1)} active /></Card>}

      <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Videos analysed" value={overview?.videos ?? '—'} icon={<Film className="h-6 w-6" />} tone="blue" />
        <StatTile label="Footage analysed" value={overview ? seconds(overview.analysedSeconds) : '—'} icon={<Clock3 className="h-6 w-6" />} tone="green" hint="minutes : seconds" />
        <StatTile label="Alerts raised" value={overview?.alerts ?? '—'} icon={<BellRing className="h-6 w-6" />} tone="amber" />
        <StatTile label="Reached Dangerous" value={overview?.videosWithDanger ?? '—'} icon={<TriangleAlert className="h-6 w-6" />} tone="red" hint="videos" />
      </div>

      <div className="grid items-start gap-6 xl:grid-cols-[1fr_340px]">
        <div className="min-w-0 space-y-6">
          {deleting && <DeleteVideos videos={[deleting]} onClose={() => setDeleting(null)} onDone={load} />}
          <Card title="Recent videos">
            {!videos ? <p className="text-sm text-muted">Loading…</p> : !done.length ? <p className="text-sm text-muted">No analysed videos yet.</p> : (
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {done.slice(0, 6).map(v => (
                  <div key={v.videoId} className="group relative">
                  {admin && <button onClick={() => setDeleting(v)} aria-label={`Delete ${v.filename}`} title="Delete" className="absolute right-2 top-2 z-[1] grid h-10 w-10 place-items-center rounded-full border border-white/30 bg-black/70 text-white transition hover:bg-red-600"><Trash2 className="h-4 w-4" /></button>}
                  <button onClick={() => watch(v.videoId)} className="w-full overflow-hidden rounded-xl border border-line text-left transition hover:border-accent hover:shadow-card">
                    <div className="relative aspect-video overflow-hidden bg-navy">
                      <img src={frameUrl(v.videoId, 0)} alt="" loading="lazy" onError={e => { e.currentTarget.style.visibility = 'hidden'; }} className="h-full w-full object-cover transition duration-300 group-hover:scale-105" />
                      <span className="absolute bottom-2 right-2 rounded-lg bg-black/70 px-1.5 py-0.5 text-xs tabular-nums text-white">{seconds(v.durationS)}</span>
                    </div>
                    <div className="p-3.5">
                      <div className="text-sm font-semibold [overflow-wrap:anywhere]" title={v.filename}>{shortName(v.filename, 42)}</div>
                      <div className="mt-0.5 text-xs text-muted">{ago(v.uploadedAt)}{v.uploadedBy && ` · ${v.uploadedBy}`}</div>
                      <div className="mt-3 flex items-center justify-between"><LevelBadge level={levelOf(v)} /><span className="text-xs text-muted">{v.alertCount} {v.alertCount === 1 ? 'alert' : 'alerts'}</span></div>
                    </div>
                  </button>
                  </div>
                ))}
              </div>
            )}
          </Card>
          {bars.length > 0 && (
            <Card title="Most people seen, by video">
              <div className="flex h-56 items-end gap-3">
                {bars.map(v => (
                  <button key={v.videoId} onClick={() => watch(v.videoId)} title={`${v.filename}: ${v.maxPeople} people, ${v.highestLevel}`} className="group flex h-full min-w-0 max-w-[96px] flex-1 flex-col justify-end">
                    <span className="text-center text-xs font-semibold tabular-nums">{v.maxPeople}</span>
                    <span className="mt-1 block rounded-t-lg transition group-hover:opacity-80" style={{ height: `${((v.maxPeople ?? 0) / most) * 68}%`, minHeight: 3, background: LEVEL_COLOR[levelOf(v) ?? 0] }} />
                    <span className="mt-1.5 block h-[38px] shrink-0 overflow-hidden border-t border-line pt-1.5 text-center text-xs leading-4 text-muted [overflow-wrap:anywhere]">{shortName(v.filename.replace(/\.\w+$/, ''), 18)}</span>
                  </button>
                ))}
              </div>
              <div className="mt-3 flex gap-5 text-xs text-muted">{LEVELS.map((l, k) => <span key={l} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: LEVEL_COLOR[k] }} />Reached {l}</span>)}</div>
            </Card>
          )}
        </div>
        <div className="space-y-6">
          {done.length > 0 && (
            <Card title="Highest level per video">
              <div role="img" aria-label={LEVELS.map((l, k) => `${l}: ${share[k]}`).join(', ')} className="flex h-8 overflow-hidden rounded-lg text-sm font-bold text-white">{share.map((n, k) => n > 0 && <span key={k} title={`${LEVELS[k]}: ${n} of ${done.length} videos`} className="grid min-w-[28px] place-items-center" style={{ flex: n, background: LEVEL_COLOR[k] }}>{n}</span>)}</div>
              <ul className="mt-4 space-y-2.5 text-sm">{LEVELS.map((l, k) => <li key={l} className="flex items-center justify-between"><LevelBadge level={k} /><span className="font-semibold tabular-nums">{share[k]} {share[k] === 1 ? 'video' : 'videos'}</span></li>)}</ul>
            </Card>
          )}
          <Card title={admin ? 'Latest activity' : 'My latest activity'}>
            <ul className="space-y-3.5 text-sm">
              {log.map(e => <li key={e.id} className="flex items-start gap-3"><span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${e.success ? 'bg-accent' : 'bg-danger'}`} /><div className="min-w-0"><div className="font-medium">{ACTION[e.action] ?? e.action}{!e.success && ' failed'}</div><div className="text-xs text-muted">{admin && `${e.username} · `}{ago(e.at)}</div></div></li>)}
              {!log.length && <li className="text-muted">Nothing yet.</li>}
            </ul>
            {admin && <Button kind="plain" onClick={() => go('activity')} className="mt-5 w-full">Open the activity log</Button>}
          </Card>
        </div>
      </div>
    </Page>
  );
}
