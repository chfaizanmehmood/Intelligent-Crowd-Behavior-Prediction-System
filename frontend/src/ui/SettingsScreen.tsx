import { useEffect, useState } from 'react';
import { getSettings, saveSettings, type SystemSettings, type User } from '../api';
import { DEFAULT, display, saveDisplay, type Display } from '../display';
import { Button, Card, LEVEL_COLOR, Notice, Page, Switch } from './common';
import { Choice } from './form';
import { PhoneSetup } from './PhoneSetup';
import { useToast } from './toast';

function Slider({ label, value, min, max, step, unit = '', onChange, disabled }: { label: string; value: number; min: number; max: number; step: number; unit?: string; onChange: (v: number) => void; disabled?: boolean }) {
  return (
    <label className="block"><span className="flex items-center gap-2.5 text-sm font-semibold"><span>{label}</span><span className="rounded-lg bg-accent-soft px-2 py-0.5 tabular-nums text-accent">{step < 1 ? value.toFixed(2) : value}{unit}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={e => onChange(+e.target.value)} className="mt-2.5 w-full accent-accent disabled:opacity-50" /></label>
  );
}

export function SettingsScreen({ user }: { user: User }) {
  const toast = useToast();
  const [values, setValues] = useState<SystemSettings | null>(null);
  const [saved, setSaved] = useState<SystemSettings | null>(null);
  const [defaults, setDefaults] = useState<SystemSettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [view, setView] = useState<Display>(display);
  const admin = user.role === 'admin';

  useEffect(() => { getSettings().then(r => { setValues(r.settings); setSaved(r.settings); setDefaults(r.defaults); }).catch(e => setError(e.message)); }, []);
  const [kept, setKept] = useState<Display>(view);
  const look = (change: Partial<Display>) => setView({ ...view, ...change });
  const keepView = (v: Display) => { saveDisplay(v); setView(v); setKept(v); toast('success', 'Display saved.'); };
  const changed = JSON.stringify(values) !== JSON.stringify(saved), viewChanged = JSON.stringify(view) !== JSON.stringify(kept);
  const save = async (v: SystemSettings) => {
    setSaving(true);
    try { const r = await saveSettings(v); setValues(r.settings); setSaved(r.settings); toast('success', 'Settings saved.'); }
    catch (e) { toast('error', (e as Error).message); }
    finally { setSaving(false); }
  };

  return (
    <Page title="System settings" subtitle="When the system warns, and how results are shown.">
      {error && <Notice kind="error">{error}</Notice>}
      {values && defaults && (
        <Card>
          <div className="flex flex-wrap items-baseline justify-between gap-2"><h2 className="text-[15px] font-semibold">Crowd levels and alerts</h2>{!admin && <span className="text-sm text-muted">Only administrators can change these.</span>}</div>
          <div className="mt-5 flex h-9 overflow-hidden rounded-xl text-xs font-semibold text-white">
            {[['Safe', values.warning_threshold], ['Warning', values.danger_threshold - values.warning_threshold], ['Dangerous', 1 - values.danger_threshold]].map(([l, f], k) => <span key={l} className="grid min-w-0 place-items-center overflow-hidden transition-all" style={{ width: `${Math.max(0, f as number) * 100}%`, background: LEVEL_COLOR[k] }}>{l}</span>)}
          </div>
          <div className="mt-1.5 flex justify-between text-sm font-medium text-ink"><span>0 · lowest risk score</span><span>highest · 1</span></div>
          <div className="mt-6 grid gap-x-10 gap-y-7 md:grid-cols-2">
            <Slider label="Warning starts at" value={values.warning_threshold} min={0.05} max={0.9} step={0.05} disabled={!admin} onChange={v => setValues({ ...values, warning_threshold: v, danger_threshold: Math.max(values.danger_threshold, +(v + 0.05).toFixed(2)) })} />
            <Slider label="Dangerous starts at" value={values.danger_threshold} min={0.1} max={0.95} step={0.05} disabled={!admin} onChange={v => setValues({ ...values, danger_threshold: v, warning_threshold: Math.min(values.warning_threshold, +(v - 0.05).toFixed(2)) })} />
            <Slider label="Wait before repeating an alert" value={values.cooldown_s} min={0} max={60} step={1} unit=" s" disabled={!admin} onChange={v => setValues({ ...values, cooldown_s: v })} />
            <div><div className="mb-2 text-sm font-semibold">Alert in advance when expecting</div>
              <div className={admin ? '' : 'pointer-events-none opacity-60'}><Choice label="Alert in advance when expecting" value={String(values.min_predicted_level)} onChange={v => setValues({ ...values, min_predicted_level: +v })} options={[{ value: '1', label: 'Warning or worse' }, { value: '2', label: 'Dangerous only' }]} /></div></div>
          </div>
          {admin && <div className="mt-7 flex flex-wrap gap-3 border-t border-line pt-5"><Button loading={saving} disabled={!changed} onClick={() => save(values)}>Save changes</Button><Button kind="plain" disabled={saving} onClick={() => save(defaults)}>Restore defaults</Button><span className="self-center text-sm text-muted">{changed ? 'You have changes that are not saved yet.' : 'For everyone, on videos analysed from now on.'}</span></div>}
        </Card>
      )}
      {admin && <PhoneSetup />}
      <Card title="My display">
        <div className="grid items-center gap-x-10 gap-y-6 md:grid-cols-2">
          <Slider label="Heatmap strength" value={view.heat} min={10} max={100} step={5} unit="%" onChange={heat => look({ heat })} />
          <Slider label="Box thickness" value={view.line} min={1} max={5} step={1} unit=" px" onChange={line => look({ line })} />
          <Switch checked={view.boxes} onChange={boxes => look({ boxes })} label="Show detected people" />
          <Switch checked={view.dots} onChange={dots => look({ dots })} label="Use dots instead of boxes" />
          <div><p className="mb-2 text-sm">Default prediction time</p>
            <Choice label="Default prediction time" value={view.ahead} onChange={ahead => look({ ahead })}
              options={['3', '5', '10'].map(value => ({ value, label: value + ' s' }))} />
          </div>
          <Switch checked={view.density} onChange={density => look({ density })} label="Show density heatmap" />
        </div>
        <div className="mt-7 flex flex-wrap gap-3 border-t border-line pt-5"><Button disabled={!viewChanged} onClick={() => keepView(view)}>Save changes</Button><Button kind="plain" onClick={() => keepView({ ...DEFAULT, sound: view.sound })}>Restore defaults</Button><span className="self-center text-sm text-muted">{viewChanged ? 'You have changes that are not saved yet.' : 'Only for you, in this browser.'}</span></div>
      </Card>
    </Page>
  );
}
