import { display } from '../display';
import { useState } from 'react';
import { forecastSaved, type Forecast } from '../api';
import { lastAtOrBefore } from '../crowd';
import type { Live } from '../live';
import { Card, LEVEL_BADGE, LEVELS } from './common';
import { stableForecast } from '../forecastLevel';
import { Choice } from './form';

/** Follow playback, including seeks. Never show the next forecast before its source frame. */
export function ForecastPanel({ videoId, live, at }: { videoId: string; live: Live; at: number }) {
  const [saved, setSaved] = useState<Forecast>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [ahead, setAhead] = useState(() => display().ahead);
  const data = saved ?? live.forecast;
  const load = async () => {
    setBusy(true); setError('');
    try { setSaved(await forecastSaved(videoId)); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const info = data && !data.error ? data : null;
  const row = info?.rows[lastAtOrBefore(info.rows.map(r => r.timeS), at)];
  const h = info?.horizonsS.indexOf(Number(ahead)) ?? -1;
  const fresh = row && at - row.timeS <= 1;
  const limits = live.risk?.riskConfig ?? { warning_threshold: 0.30, danger_threshold: 0.60 };
  const now = info?.horizonsS.indexOf(0) ?? -1;
  const result = info && fresh ? stableForecast(info.rows, at, h, limits, info.labels, true) : null;
  const current = info && fresh ? stableForecast(info.rows, at, now, limits, info.labels, true) : null;
  const visible = (state: typeof result) =>
    state?.level === 0 && (row?.provisional || state.congestion) ? null : state?.level ?? null;
  const advisory = (state: typeof result) => state?.congestion ? 'Crowding · keep watch' : null;
  const end = live.steps[live.steps.length - 1]?.timeS ?? 0;
  const history = info?.historyS ?? 8;
  const badge = (label: string, level: number | null, waiting: string) => (
    <div className={`rounded-xl px-4 py-3 ${level === null ? 'bg-page text-muted' : LEVEL_BADGE[level]}`}>
      <div className="text-sm font-semibold">{label}</div>
      <div className={level === null ? 'mt-1 text-sm' : 'text-3xl font-bold'}>{level === null ? waiting : LEVELS[level]}</div>
    </div>
  );
  return <Card>
    <div className="space-y-3">
      {badge('Current status', visible(current), advisory(current) ?? (at < history ? 'Watching movement…' : 'Not enough information'))}
      <Choice label="Forecast horizon" value={ahead} onChange={setAhead}
        options={(info?.horizonsS ?? [3, 5, 10]).filter(s => s > 0).map(s => ({ value: String(s), label: '+' + s + ' s' }))} />
      {badge('In ' + ahead + ' seconds', visible(result),
        (result?.rising ? 'Checking movement…' : advisory(result) ?? (!info ? error || 'Prediction unavailable' :
        live.status === 'done' && end < history ? 'Recording too short' :
        at < history ? 'Watching movement…' : 'Not enough information')))}
      {(!info || now < 0) && live.status === 'done' && <button type="button" disabled={busy} onClick={load}
        className="w-full rounded-xl bg-accent px-3 py-2 text-sm font-semibold text-white disabled:opacity-60">
        {busy ? 'Calculating…' : info ? 'Refresh forecasts' : 'Calculate forecasts'}
      </button>}
      {info && error && <p role="alert">{error}</p>}
    </div>
  </Card>;
}
