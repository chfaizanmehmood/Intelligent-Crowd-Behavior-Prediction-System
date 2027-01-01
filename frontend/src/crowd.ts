// Words and small calculations about the crowd that several screens share.
import { ChevronsUp, Gauge as GaugeIcon, Shrink, Split, TrendingUp, Zap, type LucideIcon } from 'lucide-react';
import type { AlertAction, Indicator, LiveRisk } from './api';

export const RULES: { id: Indicator; name: string; text: string; icon: LucideIcon; plan: string }[] = [
  { id: 'sudden_acceleration', name: 'Sudden acceleration', text: 'The crowd speeds up sharply', icon: Zap, plan: 'Keep staff at this place and watch the clips to find the cause.' },
  { id: 'panic_like_movement', name: 'Panic-like movement', text: 'Several areas speed up together', icon: ChevronsUp, plan: 'Keep exits clear, place staff here and watch the clips to find the cause.' },
  { id: 'opposing_flow', name: 'Opposing flow', text: 'Two dense streams meet head-on', icon: Split, plan: 'Separate the two directions with barriers or signs before this hour.' },
  { id: 'density_buildup', name: 'Density build-up', text: 'More people than moments before', icon: TrendingUp, plan: 'Open another entrance or exit and slow down entry before this hour.' },
  { id: 'stop_and_go', name: 'Stop and go', text: 'Moving and stopping in turns', icon: GaugeIcon, plan: 'Spread out arrivals and keep the walkway clear before this hour.' },
  { id: 'congestion_bottleneck_like', name: 'Congestion', text: 'Dense, slow and still filling', icon: Shrink, plan: 'Widen or clear the narrow point, or open a second route before this hour.' },
];
export const ruleOf = (id: string | null) => RULES.find(r => r.id === id);

export const ACTIONS: { id: AlertAction; label: string }[] = [
  { id: 'checked', label: 'Checked on camera' }, { id: 'staff_sent', label: 'Staff sent' }, { id: 'entry_held', label: 'Entry held' },
  { id: 'exits_opened', label: 'Extra exits opened' }, { id: 'announcement', label: 'Announcement made' },
  { id: 'emergency', label: 'Emergency services called' }, { id: 'false_alarm', label: 'False alarm' },
];

/** General steps per situation. The site's own safety plan always comes first (the screen says so). */
export const adviceFor = (now: number, next: number, area: string): string[] =>
  now === 2 ? [`Send staff to the ${area.toLowerCase()} of the picture`, 'Stop entry and open extra exits', 'Make a calm announcement', 'Call emergency services if anyone is hurt']
  : now === 1 || next === 2 ? [`Look closely at the ${area.toLowerCase()} of the picture`, 'Put nearby staff on standby', 'Slow down entry if more people are arriving']
  : next === 1 ? [`Keep an eye on the ${area.toLowerCase()} of the picture`] : ['Nothing to do now. Keep watching.'];

/** The worst level the model expects next, over everything it predicts ahead. */
export const nextLevel = (levels: number[]) => Math.max(...levels.slice(1));
export const nextScore = (scores: number[]) => Math.max(...scores.slice(1));
export const cleanMessage = (m: string) => m.replace(/ within [\d.]+ s\.?$/, ' soon.');

/** Index of the last entry of `times` that is <= t (or -1). */
export const lastAtOrBefore = (times: number[], t: number) => {
  let lo = 0, hi = times.length - 1, found = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (times[mid] <= t) { found = mid; lo = mid + 1; } else hi = mid - 1; }
  return found;
};

/** Runs of the same level, as [from, to, level] in seconds: the colours of the player's time line. */
export function levelRuns(risk: LiveRisk | null): [number, number, number][] {
  const out: [number, number, number][] = [];
  risk?.level.forEach((l, k) => { const t = risk.timeS[k], last = out[out.length - 1]; if (last) last[1] = t; if (!last || last[2] !== l[0]) out.push([t, t, l[0]]); });
  return out;
}

export const hourName = (h: number) => `${h % 12 || 12} ${h % 24 < 12 ? 'AM' : 'PM'}`;
export const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

let audio: AudioContext | null = null;
/** Two short tones. Browsers allow sound only after the user has clicked somewhere, which playing the video needs anyway. */
export function beep() {
  try {
    audio ??= new AudioContext();
    [0, 0.22].forEach((at, k) => {
      const o = audio!.createOscillator(), g = audio!.createGain(), t = audio!.currentTime + at;
      o.frequency.value = k ? 660 : 880; g.gain.setValueAtTime(0.12, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
      o.connect(g).connect(audio!.destination); o.start(t); o.stop(t + 0.2);
    });
  } catch { /* no sound available */ }
}
