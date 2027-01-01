import { ArrowUp, ChevronRight, MapPin, Pencil, TrendingUp, Users, UsersRound, Zap } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { frameUrl, getDetails, type VideoDetails } from '../api';
import type { Live } from '../live';
import { momentOf, type Watch } from '../moment';
import { DetailsModal } from './Details';
import { Patterns } from './Patterns';
import { Player } from './Player';
import { AREA_NAMES, AreaMap, Button, Card, FewPeople, LevelBadge, Page, StatTile, TimeChart, Waiting, areaCounts, seconds, shortName } from './common';
import { Choice } from './form';

const TITLE = 'Analysis result';

/** Turns the short way round: from 170 to -170 degrees it goes over 180 and not back through 0, which would show a wrong direction. */
function Arrow({ heading }: { heading: number }) {
  const angle = useRef(heading);
  angle.current += ((heading - angle.current) % 360 + 540) % 360 - 180;
  return <ArrowUp className="h-8 w-8 transition-transform duration-300" style={{ transform: `rotate(${angle.current}deg)` }} />;
}

/** What the crowd is doing: how many people, where, which way they move, and which patterns were seen. */
export function ResultsScreen({ videoId, live, watch, goUpload, goRisk }: { videoId: string | null; live: Live; watch: Watch; goUpload: () => void; goRisk: () => void }) {
  const [details, setDetails] = useState<VideoDetails | null>(null);
  const [editing, setEditing] = useState(false);
  const [series, setSeries] = useState<'people' | 'movement'>('people');
  const load = () => { if (videoId) getDetails(videoId).then(setDetails).catch(() => setDetails(null)); };
  useEffect(() => { setDetails(null); load(); }, [videoId]);
  const counts = useMemo(() => live.steps.map(s => s.count), [live.steps]);
  const areas = useMemo(() => {
    const sum = Array(9).fill(0);
    live.steps.forEach(s => areaCounts(s.density, live.grid.width, live.grid.height).forEach((v, k) => { sum[k] += v; }));
    return sum.map(v => v / Math.max(live.steps.length, 1));
  }, [live.steps, live.grid]);

  if (!videoId || live.status === 'error' || !live.steps.length || !live.frameSize) return <Page title={TITLE}><Waiting videoId={videoId} live={live} goUpload={goUpload} /></Page>;
  const m = momentOf(live, watch.at), { video, times } = watch;
  const peak = Math.max(...counts), average = counts.reduce((a, b) => a + b, 0) / counts.length;
  const people = series === 'people', values = people ? counts : live.steps.map(s => s.speed * 100);

  return (
    <Page title={TITLE} subtitle={video ? `${shortName(video.originalFilename, 60)} · ${seconds(video.durationSeconds)}` : 'What the crowd is doing'}>
      <FewPeople live={live} average={average} />
      <div className="grid items-start gap-6 xl:grid-cols-[1fr_330px]">
        <Player videoId={videoId} live={live} step={m.step} at={m.k} setAt={watch.setAt} playing={watch.playing} setPlaying={watch.setPlaying} />
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-1">
          <Card title="Movement direction">
            <div className="flex items-center gap-4">
              <span className="grid h-16 w-16 shrink-0 place-items-center rounded-full border-2 border-line text-accent">{m.moving ? <Arrow heading={m.heading} /> : <span className="h-3 w-3 rounded-full bg-muted/50" />}</span>
              <div><div className="text-lg font-bold">{m.moving ? m.compass : 'No clear direction'}</div><div className="text-xs text-muted">Most of the crowd, in the picture</div></div>
            </div>
          </Card>
          <Card title="Busiest area now"><div className="flex items-center gap-3"><MapPin className="h-6 w-6 text-warn" /><span className="text-lg font-bold">{m.step.count ? m.busiest : 'Nobody seen'}</span></div></Card>
          <Card title="Crowd level now" className="md:col-span-2 xl:col-span-1"><div className="flex flex-wrap items-center justify-between gap-3"><LevelBadge level={m.now} /><Button kind="plain" onClick={goRisk}>View predictions <ChevronRight className="h-4 w-4" /></Button></div></Card>
        </div>
      </div>

      <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="People now" value={m.step.count} icon={<Users className="h-6 w-6" />} tone="blue" />
        <StatTile label="Average" value={average.toFixed(1)} icon={<UsersRound className="h-6 w-6" />} tone="green" hint="people per frame" />
        <StatTile label="Most people" value={peak} icon={<TrendingUp className="h-6 w-6" />} tone="amber" hint={`at ${seconds(times[counts.indexOf(peak)])}`} />
        <StatTile label="Behaviour events" value={live.behaviour ? live.behaviour.events.length : '—'} icon={<Zap className="h-6 w-6" />} tone="red" hint={live.behaviour ? undefined : 'after the analysis'} />
      </div>

      <Card>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3"><h2 className="text-[15px] font-semibold">Crowd over time</h2><div className="w-56"><Choice label="What the chart shows" value={series} onChange={setSeries} options={[{ value: 'people', label: 'People' }, { value: 'movement', label: 'Movement' }]} /></div></div>
        <TimeChart times={times} lines={[{ name: people ? 'How many people the camera sees' : 'How fast the crowd moves. A sudden peak can mean running.', color: people ? '#0ea5e9' : '#0f9f6e', values }]} yMax={Math.max(...values, people ? 1 : 0.001)} area cursor={m.step.timeS} />
      </Card>

      <div className="grid items-start gap-6 xl:grid-cols-[1fr_420px]">
        <Card title="Behaviour patterns"><Patterns behaviour={live.behaviour} jump={watch.jump} /></Card>
        <div className="space-y-6">
          <Card title="Busiest area"><AreaMap values={areas} digits={1} image={frameUrl(videoId, live.steps[0].frameIndex)} ratio={live.frameSize.width / live.frameSize.height} /><p className="mt-3 text-sm text-muted"><strong className="text-ink">{AREA_NAMES[areas.indexOf(Math.max(...areas))]}</strong> held the most people on average.</p></Card>
          <Card title="Recording details" action={<Button kind="plain" onClick={() => setEditing(true)}><Pencil className="h-4 w-4" /> Edit</Button>}>
            <dl className="space-y-3 text-sm">{([['Camera or place', details?.camera || 'Not set'], ['Recorded on', details?.recordedAt ? new Date(details.recordedAt).toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', hour: 'numeric', minute: '2-digit' }) : 'Not set'], ['Picture', video ? `${video.width} × ${video.height}, ${Math.round(video.fps)} frames per second` : '—']]).map(([a, b]) => <div key={a} className="flex justify-between gap-4"><dt className="text-muted">{a}</dt><dd className="text-right font-medium">{b}</dd></div>)}</dl>
          </Card>
        </div>
      </div>
      {editing && <DetailsModal videoId={videoId} onClose={() => setEditing(false)} onSaved={load} />}
      <p className="text-sm text-muted">People are counted as a group and never identified or followed.</p>
    </Page>
  );
}
