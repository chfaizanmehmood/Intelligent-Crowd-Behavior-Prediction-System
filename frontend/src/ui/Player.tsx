import { Bell, BellOff, Flame, Gauge, Maximize, Minimize, Pause, Play, RotateCcw, RotateCw, ScanLine, type LucideIcon } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { frameUrl, type AlertEvent, type LiveStep } from '../api';
import { levelRuns } from '../crowd';
import { display, saveDisplay, type Display } from '../display';
import type { Live } from '../live';
import { LEVELS, LEVEL_COLOR, seconds } from './common';

export const FPS = 5;   // analysis steps per second of video
const SPEEDS = [1, 2, 4, 0.5];

const Tool = ({ icon: I, label, on, onClick }: { icon: LucideIcon; label: string; on?: boolean; onClick: () => void }) => (
  <button onClick={onClick} aria-label={label} aria-pressed={on} title={label} className={`grid h-9 w-9 shrink-0 place-items-center rounded-lg transition hover:bg-white/15 ${on === false ? 'text-white/50' : on ? 'text-sky-400' : 'text-white'}`}><I className="h-[18px] w-[18px]" /></button>
);

/** The video with boxes and heatmap on it. With `risk`, it also shows the crowd level and alerts, and a red frame in Dangerous. */
export function Player({ videoId, live, step, at, setAt, playing, setPlaying, risk }: {
  videoId: string; live: Live; step: LiveStep; at: number; setAt: (f: (k: number) => number) => void; playing: boolean; setPlaying: (p: boolean) => void;
  risk?: { level: number | null; alerts: AlertEvent[] };
}) {
  const [look, setLook] = useState<Display>(display);
  const [speed, setSpeed] = useState(1);
  const [full, setFull] = useState(false);
  const level = risk?.level ?? null, alerts = risk?.alerts ?? [], alarm = level === 2;
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const running = live.status === 'starting' || live.status === 'running';
  const ready = live.steps.length, total = Math.max(live.total, 1), durationS = live.total / FPS;
  const waiting = playing && running && at >= ready - 1;
  const change = (c: Partial<Display>) => { const v = { ...look, ...c }; setLook(v); saveDisplay(v); };

  useEffect(() => {              // play at the chosen speed, never past the analysed part
    if (!playing) return;
    const timer = setInterval(() => setAt(k => {
      if (k + 1 < live.steps.length) return k + 1;
      if (live.status === 'done') setPlaying(false);
      return k;
    }), 1000 / FPS / speed);
    return () => clearInterval(timer);
  }, [playing, speed, live.steps.length, live.status]);

  useEffect(() => {              // fetch the next few frames early so playback is smooth
    for (let k = 1; k <= 4; k++) { const s = live.steps[at + k]; if (s) new Image().src = frameUrl(videoId, s.frameIndex); }
  }, [at, live.steps, videoId]);

  useEffect(() => {
    const seen = () => setFull(document.fullscreenElement === box.current);
    document.addEventListener('fullscreenchange', seen);
    return () => document.removeEventListener('fullscreenchange', seen);
  }, []);

  const size = live.frameSize!;
  useEffect(() => {              // density heatmap and boxes (no labels, no IDs) over the frame
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, size.width, size.height);
    if (look.density) {
      const cw = size.width / live.grid.width, ch = size.height / live.grid.height;
      step.density.forEach((v, k) => {
        if (v < 0.15) return;
        ctx.fillStyle = `rgba(239,68,68,${Math.min(v / 1.2, 1) * (look.heat / 100)})`;
        ctx.fillRect((k % live.grid.width) * cw, Math.floor(k / live.grid.width) * ch, cw, ch);
      });
    }
    if (look.boxes) {
      ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = look.line;
      step.boxes.forEach(([x1, y1, x2, y2]) => {
        if (!look.dots) {
          ctx.strokeRect(x1 * size.width, y1 * size.height, (x2 - x1) * size.width, (y2 - y1) * size.height);
          return;
        }
        ctx.beginPath();
        ctx.arc((x1 + x2) * size.width / 2, (y1 + .1 * (y2 - y1)) * size.height, 3 + look.line, 0, 2 * Math.PI);
        ctx.fillStyle = '#38bdf8';
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#082f49';
        ctx.stroke();
      });
    }
  }, [step, size.width, size.height, live.grid, look]);

  const runs = useMemo(() => risk ? levelRuns(live.risk) : [], [live.risk, !risk]);
  const pct = (t: number) => `${Math.min(100, (t / Math.max(durationS, 0.2)) * 100)}%`;
  const move = (steps: number) => setAt(k => Math.min(Math.max(k + steps, 0), ready - 1));
  const toggle = () => { if (!playing && live.status === 'done' && at >= ready - 1) setAt(() => 0); setPlaying(!playing); };
  const keys = (e: React.KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName !== 'DIV') return;
    if (e.key === ' ') { e.preventDefault(); toggle(); } else if (e.key === 'ArrowLeft') move(-5 * FPS); else if (e.key === 'ArrowRight') move(5 * FPS);
  };

  return (
    <div ref={box} tabIndex={0} onKeyDown={keys} aria-label="Video player" className={`relative overflow-hidden bg-[#060b18] shadow-card outline-none ring-accent/50 focus-visible:ring-4 ${full ? 'flex h-screen flex-col' : 'rounded-2xl'} ${alarm ? 'ring-4 !ring-red-500' : ''}`}>
      <div className={full ? 'grid min-h-0 flex-1 place-items-center' : ''}>
        <div className="relative w-full" style={{ aspectRatio: `${size.width} / ${size.height}`, maxHeight: full ? '100%' : undefined, width: full ? 'auto' : undefined, height: full ? '100%' : undefined }} onClick={toggle}>
          <img src={frameUrl(videoId, step.frameIndex)} alt="Video frame" className="absolute inset-0 h-full w-full" />
          <canvas ref={canvas} width={size.width} height={size.height} className="absolute inset-0 h-full w-full" />
          <div className="absolute left-4 top-4 flex items-center gap-2 text-[13px] font-semibold text-white">
            {level !== null && <span className="flex items-center gap-2 rounded-lg px-3 py-1.5" style={{ background: LEVEL_COLOR[level] }}><span className={`h-2 w-2 rounded-full bg-white ${playing ? 'animate-pulse' : ''}`} />{LEVELS[level]}</span>}
            <span className="rounded-lg bg-black/60 px-3 py-1.5">{step.count} people</span>
          </div>
          {running && <span className="absolute right-4 top-4 flex items-center gap-2 rounded-lg bg-black/60 px-3 py-1.5 text-[13px] font-medium text-white"><span className="spinner" />{live.processed >= live.total ? 'Checking patterns' : `Analysing ${Math.round((live.processed / total) * 100)}%`}</span>}
          {!playing && !waiting && <span className="absolute inset-0 grid place-items-center"><span className="grid h-16 w-16 place-items-center rounded-full bg-black/55 text-white"><Play className="ml-1 h-7 w-7" fill="currentColor" /></span></span>}
          {waiting && <span className="absolute inset-0 grid place-items-center bg-black/40 text-sm font-medium text-white"><span className="flex items-center gap-3"><span className="spinner" /> Waiting for the analysis…</span></span>}
        </div>
      </div>

      <div className="px-4 pb-2.5 pt-3 text-white">
        <div className="group relative h-4">
          <div className="absolute inset-x-0 top-1.5 h-1.5 overflow-hidden rounded-full bg-white/15 transition-all group-hover:top-1 group-hover:h-2.5">
            <span className="absolute inset-y-0 left-0 bg-white/20" style={{ width: pct(ready / FPS) }} />
            {!risk && <span className="absolute inset-y-0 left-0 bg-sky-400" style={{ width: pct(step.timeS) }} />}
            {runs.map(([a, b, l]) => <span key={a} className="absolute inset-y-0" style={{ left: pct(a), width: `calc(${pct(b)} - ${pct(a)})`, background: LEVEL_COLOR[l], opacity: a <= step.timeS ? 1 : 0.6 }} />)}
          </div>
          {alerts.filter(a => a.kind !== 'cleared').map((a, k) => <span key={k} aria-hidden className="absolute -top-1 h-1.5 w-1.5 -translate-x-1/2 rounded-full" style={{ left: pct(a.time_s), background: LEVEL_COLOR[a.level] }} />)}
          <span aria-hidden className="absolute top-0.5 h-3.5 w-3.5 -translate-x-1/2 rounded-full border-2 border-[#060b18] bg-white" style={{ left: pct(step.timeS) }} />
          <input type="range" aria-label="Position in the video" min={0} max={Math.max(ready - 1, 0)} value={at} onChange={e => { const v = +e.target.value; setPlaying(false); setAt(() => v); }}
            style={{ width: pct(ready / FPS) }} className="absolute inset-y-0 left-0 cursor-pointer opacity-0" />
        </div>
        <div className="mt-1 flex items-center gap-0.5">
          <Tool icon={playing ? Pause : Play} label={playing ? 'Pause' : 'Play'} onClick={toggle} />
          <Tool icon={RotateCcw} label="Back 5 seconds" onClick={() => move(-5 * FPS)} /><Tool icon={RotateCw} label="Forward 5 seconds" onClick={() => move(5 * FPS)} />
          <span className="ml-2 whitespace-nowrap text-[13px] tabular-nums text-white">{seconds(step.timeS)} <span className="text-white/50">/ {seconds(durationS)}</span></span>
          <span className="flex-1" />
          <button onClick={() => setSpeed(s => SPEEDS[(SPEEDS.indexOf(s) + 1) % SPEEDS.length])} aria-label={`Speed ${speed} times`} title="Speed" className="flex h-9 items-center gap-1.5 rounded-lg px-2 text-[13px] font-semibold tabular-nums transition hover:bg-white/15"><Gauge className="h-[18px] w-[18px]" />{speed}×</button>
          <Tool icon={ScanLine} label="Show detected people" on={look.boxes} onClick={() => change({ boxes: !look.boxes })} />
          <Tool icon={Flame} label="Density heatmap" on={look.density} onClick={() => change({ density: !look.density })} />
          {risk && <Tool icon={look.sound ? Bell : BellOff} label="Alert sound" on={look.sound} onClick={() => change({ sound: !look.sound })} />}
          <Tool icon={full ? Minimize : Maximize} label={full ? 'Leave full screen' : 'Full screen'} onClick={() => { full ? document.exitFullscreen() : box.current?.requestFullscreen().catch(() => {}); }} />
        </div>
      </div>
    </div>
  );
}
