import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Printer, X } from 'lucide-react';
import type { Live } from '../live';
import { Header } from './Header';

export const LEVELS = ['Safe', 'Warning', 'Dangerous'] as const;
export const LEVEL_TEXT = ['text-safe', 'text-warn', 'text-danger'];
export const LEVEL_BADGE = ['bg-safe-soft text-safe', 'bg-warn-soft text-warn', 'bg-danger-soft text-danger'];
export const LEVEL_COLOR = ['#0f9f6e', '#d97706', '#dc2626'];

export function LevelBadge({ level }: { level: number | null }) {
  if (level === null) return <span className="whitespace-nowrap rounded-full bg-page px-3 py-1 text-sm text-muted">No result</span>;
  return <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 text-sm font-semibold ${LEVEL_BADGE[level]}`}><span className="h-2 w-2 rounded-full" style={{ background: LEVEL_COLOR[level] }} />{LEVELS[level]}</span>;
}

export function Page({ title, subtitle, action, children }: { title: string; subtitle?: string; action?: ReactNode; children: ReactNode }) {
  return (
    <>
      <Header title={title} subtitle={subtitle} action={action} />
      <h1 className="hidden px-6 pt-6 text-2xl font-bold print:block">ICBPS {title.toLowerCase()}, {new Date().toLocaleDateString()}</h1>
      <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 lg:px-6">{children}</div>
    </>
  );
}

export const PrintButton = () => <Button kind="plain" onClick={() => window.print()}><Printer className="h-4 w-4" /> Print</Button>;

/** Shown while a page has no video, no result yet, or an error. */
export function Waiting({ videoId, live, goUpload }: { videoId: string | null; live: Live; goUpload: () => void }) {
  if (!videoId) return <Notice kind="info">No video yet. <button className="font-semibold text-accent underline" onClick={goUpload}>Upload a video</button> to begin.</Notice>;
  if (live.status === 'error') return <Notice kind="error">{live.error}</Notice>;
  return <Card><div className="flex items-center gap-3 text-muted"><span className="spinner text-accent" /> Preparing the analysis…</div></Card>;
}

export const FewPeople = ({ live, average }: { live: Live; average: number }) => live.status === 'done' && average < 1
  ? <div className="rounded-xl border border-warn/40 bg-warn-soft px-4 py-3 text-sm">Almost no people were found in this video. That happens with cameras looking straight down or very far away, so do not rely on the crowd level shown here.</div> : null;

/** Long file names are shortened in the middle, so the start and the ending stay readable. The full name belongs in `title`. */
export const shortName = (name: string, max = 44) => name.length <= max ? name : `${name.slice(0, Math.ceil((max - 1) * 0.65))}…${name.slice(-Math.floor((max - 1) * 0.35))}`;

export function Card({ title, action, children, className = '' }: { title?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-line bg-surface p-6 shadow-card ${className}`}>
      {title && <div className="mb-4 flex flex-wrap items-center justify-between gap-3"><h2 className="text-[15px] font-semibold text-ink">{title}</h2>{action}</div>}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div>
      <div className="text-xs font-medium uppercase tracking-wide text-muted">{label}</div>
      <div className="mt-1.5 text-[28px] font-bold leading-none text-ink">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function Notice({ kind, children }: { kind: 'error' | 'info'; children: ReactNode }) {
  const style = kind === 'error' ? 'border-danger/30 bg-danger-soft text-danger' : 'border-line bg-surface text-muted';
  return <div className={`rounded-lg border px-4 py-3 text-sm ${style}`}>{children}</div>;
}

/** The one button of the website: filled for the main action, outlined for the others, red for deleting. All have the same size and corners. */
export function Button({ children, onClick, disabled, loading, kind = 'primary', className = '', type = 'button' }:
  { children: ReactNode; onClick?: () => void; disabled?: boolean; loading?: boolean; kind?: 'primary' | 'plain' | 'danger'; className?: string; type?: 'button' | 'submit' }) {
  const style = kind === 'primary'
    ? 'bg-accent text-white shadow-sm hover:bg-accent-dark' : kind === 'danger' ? 'border border-danger/30 bg-surface text-danger hover:bg-danger-soft'
    : 'border border-line bg-surface text-ink hover:border-accent/40 hover:bg-accent-soft/50';
  return (
    <button type={type} onClick={onClick} disabled={disabled || loading}
      className={`inline-flex min-h-[40px] items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2 text-sm font-semibold transition duration-150 active:scale-[0.97] ${disabled && !loading ? 'border border-line bg-page text-muted !opacity-100' : style} ${className}`}>
      {loading && <span className="spinner" />}{children}
    </button>
  );
}

export function ProgressBar({ value, active = false }: { value: number; active?: boolean }) {
  return (
    <div className="h-2.5 w-full overflow-hidden rounded-full bg-line">
      <div className={`h-full rounded-full bg-accent bg-gradient-to-r from-accent to-indigo-500 transition-all duration-500 ${active ? 'bar-active' : ''}`} style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }} />
    </div>
  );
}

export function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)} className="flex items-center gap-2.5 text-sm text-ink">
      <span className={`relative h-6 w-11 rounded-full transition ${checked ? 'bg-accent' : 'bg-muted/40'}`}>
        <span className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all ${checked ? 'left-[22px]' : 'left-0.5'}`} />
      </span>{label}
    </button>
  );
}

export const seconds = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export const BAND_BG = ['rgba(15,159,110,.12)', 'rgba(217,119,6,.14)', 'rgba(220,38,38,.13)'];

/** Line chart over time. `bands` colour the background (e.g. Safe / Warning / Dangerous), `area` fills under the first line. */
export function TimeChart({ times, lines, yMax, guides = [], bands = [], area = false, cursor, height = 230 }: {
  times: number[]; lines: { name: string; color: string; values: number[]; dashed?: boolean }[]; yMax: number;
  guides?: { y: number; label: string }[]; bands?: { from: number; to: number; color: string; label: string }[];
  area?: boolean; cursor?: number; height?: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(800);          // drawn at the real width, so the text is never scaled down
  useLayoutEffect(() => {
    const watch = new ResizeObserver(([e]) => setW(Math.max(260, Math.round(e.contentRect.width))));
    if (box.current) watch.observe(box.current);
    return () => watch.disconnect();
  }, []);
  const H = height, L = 44, B = 24, T = 10, R = 10;
  const t0 = times[0] ?? 0, t1 = times[times.length - 1] ?? 1;
  const x = (t: number) => L + ((t - t0) / Math.max(t1 - t0, 1e-9)) * (W - L - R);
  const y = (v: number) => T + (1 - Math.min(Math.max(v, 0) / yMax, 1)) * (H - T - B);
  const stride = Math.max(1, Math.floor(times.length / 400));
  const pts = (values: number[]) => times.filter((_, i) => i % stride === 0).map((t, k) => `${x(t)},${y(values[k * stride])}`);
  const gid = `g${lines[0]?.color.replace('#', '')}`;
  return (
    <div ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img">
        <defs><linearGradient id={gid} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={lines[0]?.color} stopOpacity="0.28" /><stop offset="1" stopColor={lines[0]?.color} stopOpacity="0" /></linearGradient></defs>
        {bands.map(b => (
          <g key={b.label}>
            <rect x={L} y={y(b.to)} width={W - L - R} height={y(b.from) - y(b.to)} fill={b.color} rx="4" />
            <text x={L + 8} y={y(b.to) + 15} fontSize="11" fill="rgb(var(--muted))">{b.label}</text>
          </g>
        ))}
        {!bands.length && [0, 0.5, 1].map(f => (
          <g key={f}>
            <line x1={L} x2={W - R} y1={y(f * yMax)} y2={y(f * yMax)} stroke="rgb(var(--line))" />
            <text x={L - 8} y={y(f * yMax) + 4} textAnchor="end" fontSize="11" fill="rgb(var(--muted))">{+(f * yMax).toFixed(2)}</text>
          </g>
        ))}
        {guides.map(g => <line key={g.label} x1={L} x2={W - R} y1={y(g.y)} y2={y(g.y)} stroke="#94a3b8" strokeDasharray="3 5" />)}
        {area && lines[0] && times.length > 1 && <polygon fill={`url(#${gid})`} points={`${x(t0)},${y(0)} ${pts(lines[0].values).join(' ')} ${x(t1)},${y(0)}`} />}
        {lines.map(l => (
          <polyline key={l.name} fill="none" stroke={l.color} strokeWidth={l.dashed ? 1.8 : 2.6} strokeLinejoin="round" strokeLinecap="round"
            strokeDasharray={l.dashed ? '5 5' : undefined} points={pts(l.values).join(' ')} />
        ))}
        {cursor !== undefined && <g><line x1={x(cursor)} x2={x(cursor)} y1={T} y2={H - B} stroke="rgb(var(--ink))" strokeWidth="1.2" strokeDasharray="3 3" />
          <circle cx={x(cursor)} cy={H - B} r="4" fill="rgb(var(--ink))" /></g>}
        <text x={L} y={H - 6} fontSize="11" fill="rgb(var(--muted))">{seconds(t0)}</text>
        <text x={W - R} y={H - 6} textAnchor="end" fontSize="11" fill="rgb(var(--muted))">{seconds(t1)}</text>
      </svg>
      <div className="mt-2 flex flex-wrap gap-5 text-sm text-muted">
        {lines.map(l => <span key={l.name} className="flex items-center gap-2"><span className="inline-block h-1 w-5 rounded-full" style={{ background: l.color }} />{l.name}</span>)}
      </div>
    </div>
  );
}

const TONE = { blue: 'bg-accent-soft text-accent', green: 'bg-safe-soft text-safe', amber: 'bg-warn-soft text-warn', red: 'bg-danger-soft text-danger' };
export function StatTile({ label, value, icon, tone = 'blue', hint }: { label: string; value: ReactNode; icon: ReactNode; tone?: keyof typeof TONE; hint?: string }) {
  return (
    <div className="flex items-center gap-4 rounded-2xl border border-line bg-surface p-5 shadow-card">
      <div className={`grid h-12 w-12 shrink-0 place-items-center rounded-xl ${TONE[tone]}`}>{icon}</div>
      <div className="min-w-0"><div className="text-xs font-medium uppercase tracking-wide text-muted">{label}</div>
        <div className="mt-1 text-[26px] font-bold leading-none text-ink">{value}</div>{hint && <div className="mt-1 text-xs text-muted">{hint}</div>}</div>
    </div>
  );
}

export const Icon = ({ d }: { d: string }) => <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={d} /></svg>;
export const ICON = {
  people: 'M16 20v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 18.5V20M10 12a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM20 20v-1.5a3.5 3.5 0 0 0-2.5-3.35M15.5 5.2a3.5 3.5 0 0 1 0 6.6',
  clock: 'M12 7v5l3 2M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0z',
  alert: 'M12 3 2.5 20h19L12 3zM12 10v4M12 17.5v.01',
  shield: 'M12 3 4 6v6c0 4.5 3.2 7.8 8 9 4.8-1.2 8-4.5 8-9V6l-8-3z',
};

/** Dialog in the middle of the screen. Closes with the cross, Escape, or a click outside. */
export function Modal({ title, onClose, children, wide = false }: { title: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [onClose]);
  return createPortal(
    <div className="fixed inset-0 z-40 grid place-items-center overflow-y-auto bg-navy/60 p-6" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
      <div role="dialog" aria-modal="true" aria-label={title} className={`w-full rounded-2xl bg-surface p-6 shadow-2xl ${wide ? 'max-w-3xl' : 'max-w-md'}`}>
        <div className="mb-5 flex items-center justify-between"><h2 className="text-lg font-bold">{title}</h2><button onClick={onClose} aria-label="Close" className="grid h-10 w-10 place-items-center rounded-xl text-muted hover:bg-page hover:text-ink"><X className="h-5 w-5" /></button></div>
        {children}
      </div>
    </div>,
    document.body,
  );
}

/** "5 min ago", "yesterday" ... for a time given by the backend. */
export function ago(iso: string) {
  const min = Math.round((Date.now() - new Date(/Z|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + 'Z').getTime()) / 60000);
  if (min < 1) return 'just now';
  if (min < 60) return `${min} min ago`;
  if (min < 60 * 24) return `${Math.round(min / 60)} h ago`;
  const days = Math.round(min / 1440);
  return days === 1 ? 'yesterday' : `${days} days ago`;
}
export const localTime = (iso: string) => new Date(/Z|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + 'Z');

export const AREA_NAMES = ['Top left', 'Top centre', 'Top right', 'Middle left', 'Centre', 'Middle right', 'Bottom left', 'Bottom centre', 'Bottom right'];
/** "r0c2" (row 0, column 2 of the 3 x 3 split) -> "Top right". */
export const areaName = (id: string) => { const m = /^r(\d)c(\d)$/.exec(id); return m ? AREA_NAMES[+m[1] * 3 + +m[2]] : id; };

/** People per area: sums the density grid over the same 3 x 3 split the backend uses. */
export function areaCounts(density: number[], gw: number, gh: number): number[] {
  const out = Array(9).fill(0);
  density.forEach((v, k) => { out[Math.floor((Math.floor(k / gw) * 3) / gh) * 3 + Math.floor(((k % gw) * 3) / gw)] += v; });
  return out;
}

/** The picture split in nine areas, darker where there are more people. A faint frame of the video lies behind it. */
export function AreaMap({ values, digits = 0, image, ratio = 16 / 9 }: { values: number[]; digits?: number; image?: string; ratio?: number }) {
  const top = Math.max(...values, 0.001);
  return (
    <div className="relative mx-auto overflow-hidden rounded-lg" style={{ aspectRatio: ratio, width: `min(100%, ${Math.round(340 * ratio)}px)` }}>
    {image && <img src={image} alt="" onError={e => { e.currentTarget.style.visibility = 'hidden'; }} className="absolute inset-0 h-full w-full opacity-40 grayscale" />}
    <div className="relative grid h-full grid-cols-3 grid-rows-3 gap-1.5">
      {values.map((v, k) => {
        const f = v / top;
        return <div key={k} title={AREA_NAMES[k]} className={`grid place-items-center rounded-lg text-center ${f > 0.62 ? 'text-white' : 'text-ink'}`} style={{ backgroundImage: `linear-gradient(rgba(47,91,234,${0.07 + f * 0.8}), rgba(47,91,234,${0.07 + f * 0.8}))`, backgroundColor: image ? 'rgb(var(--surface) / .45)' : undefined }}>
          <span><span className="block text-lg font-bold leading-tight tabular-nums">{v.toFixed(digits)}</span><span className="block text-[13px] font-medium">{AREA_NAMES[k]}</span></span></div>;
      })}
    </div>
    </div>
  );
}
