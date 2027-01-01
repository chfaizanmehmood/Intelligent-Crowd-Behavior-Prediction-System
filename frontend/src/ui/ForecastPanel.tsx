import { display } from '../display';
import { operatorForecast } from '../operatorForecast';
import { useState } from 'react';
import { forecastSaved, type Forecast } from '../api';
import { lastAtOrBefore } from '../crowd';
import type { Live } from '../live';
import { Card, LEVEL_BADGE, LEVELS } from './common';
import { stableForecast } from '../forecastLevel';
import { Choice } from './form';

/** Follow playback, including seeks. Never show the next forecast before its source frame. */
export function ForecastPanel({ videoId, live, at, current }: { videoId: string; live: Live; at: number; current: number | null }) {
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
  const limits = live.risk?.riskConfig;
  const result = info && fresh ? stableForecast(info.rows, at, h, limits, info.labels) : null;
  const prediction = operatorForecast(result?.level, current, !!row?.provisional);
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
      {badge('Current status', current, live.status === 'done' && !live.risk ? 'Unavailable' : 'Observing movement…')}
      <Choice label="Forecast horizon" value={ahead} onChange={setAhead}
        options={(info?.horizonsS ?? [3, 5, 10]).map(s => ({ value: String(s), label: '+' + s + ' s' }))} />
      {badge('In ' + ahead + ' seconds', prediction.level,
        prediction.message || (result?.rising ? 'Checking movement…' : !info ? error || 'Prediction unavailable' :
        live.status === 'done' && end < history ? 'Recording too short' :
        at < history ? 'Watching movement…' : 'Not enough information'))}
      {(!info || !info.previewMinimum) && live.status === 'done' && <button type="button" disabled={busy} onClick={load}
        className="w-full rounded-xl bg-accent px-3 py-2 text-sm font-semibold text-white disabled:opacity-60">
        {busy ? 'Calculating…' : info ? 'Refresh forecasts' : 'Calculate forecasts'}
      </button>}
      {info && error && <p role="alert">{error}</p>}
    </div>
  </Card>;
}
