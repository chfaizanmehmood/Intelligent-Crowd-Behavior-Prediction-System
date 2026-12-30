import type { Behaviour } from '../api';
import { RULES, ruleOf } from '../crowd';
import { areaName, seconds } from './common';

/** The six crowd patterns the rules look for, how often each was seen, and when. */
export function Patterns({ behaviour, jump }: { behaviour: Behaviour | null; jump?: (t: number) => void }) {
  return (
    <>
      <ul className="grid gap-3 sm:grid-cols-2">
        {RULES.map(rule => {
          const n = behaviour?.eventCounts[rule.id];
          return (
            <li key={rule.id} className={`flex items-center gap-3 rounded-xl border p-3.5 ${n ? 'border-warn/40 bg-warn-soft/60' : 'border-line'}`}>
              <rule.icon className={`h-5 w-5 shrink-0 ${n ? 'text-warn' : 'text-muted'}`} />
              <div className="min-w-0 flex-1"><div className="text-sm font-semibold">{rule.name}</div><div className="text-xs text-muted">{rule.text}</div></div>
              <span className={`text-lg font-bold tabular-nums ${n ? 'text-warn' : 'text-muted'}`}>{n ?? '—'}</span>
            </li>
          );
        })}
      </ul>
      {behaviour && behaviour.events.length > 0 && (
        <div className="mt-5 max-h-64 overflow-y-auto border-t border-line pt-2">
          {behaviour.events.map((e, k) => (
            <button key={k} disabled={!jump} onClick={() => jump?.(e.startS)} className="flex w-full items-center gap-4 rounded-lg px-2 py-2 text-left text-sm enabled:hover:bg-page disabled:!cursor-default disabled:!opacity-100">
              <span className={`w-24 shrink-0 tabular-nums ${jump ? 'text-accent' : 'text-muted'}`}>{seconds(e.startS)} – {seconds(e.endS)}</span><span className="font-medium">{ruleOf(e.indicator)?.name}</span>
              <span className="ml-auto truncate text-xs text-muted">{e.wholeFrame || !e.regions.length ? 'Whole picture' : e.regions.length > 2 ? `${e.regions.length} areas` : e.regions.map(areaName).join(', ')}</span>
            </button>
          ))}
        </div>
      )}
      <p className="mt-4 text-xs text-muted">Patterns are signs to look at, not proof of danger.</p>
    </>
  );
}
