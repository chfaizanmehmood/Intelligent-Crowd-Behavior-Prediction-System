// Validation-only comparison for this exact bundle. See evidence/US23_panel.json and US23_strict.json.
import type { Forecast } from './api';

type Profile = { timing: number[]; thresholds: Record<string, number[]> };
export const profiles: Record<'balanced' | 'strict', Profile> = {
  "balanced": {
    "thresholds": {
      "congestion": [
        0.43534,
        0.42437,
        0.36104
      ],
      "opposing flow": [
        0.15207,
        0.22791,
        0.31447
      ],
      "standstill": [
        0.42852,
        0.34973,
        0.3706
      ],
      "density build-up": [
        0.01854,
        0.01507,
        0.00886
      ]
    },
    "timing": [
      0.5,
      1,
      1.0
    ]
  },
  "strict": {
    "thresholds": {
      "congestion": [
        0.58026,
        0.68715,
        0.71554
      ],
      "opposing flow": [
        0.03659,
        0.05165,
        0.08479
      ],
      "standstill": [
        0.62932,
        0.66947,
        0.6874
      ],
      "density build-up": [
        0.06181,
        0.05582,
        0.02873
      ]
    },
    "timing": [
      0.5,
      1,
      0.8
    ]
  }
};

// Binary behaviour evidence only. Never issue or cancel an operator alert here.
export function compareForecast(info: Forecast, at: number, seconds: number, policy: Profile) {
  const j = [3, 5, 10].indexOf(seconds);
  const h = info.horizonsS.indexOf(seconds);
  const labels = ['congestion', 'opposing flow', 'density build-up'];
  const indices = labels.map(label => info.labels.indexOf(label));
  if (info.model !== 'large_8s_real_corridor' || info.historyS !== 8 || info.minimumPeople !== 5 ||
      h < 0 || j < 0 || indices.includes(-1)) return null;
  const [rise, drop, release] = policy.timing;
  let active = false, since: number | null = null, last = -Infinity;
  let valid = false;
  for (const row of info.rows) {
    if (row.timeS > at) break;
    const scores = indices.map(i => row.peaks[i]?.[h]?.score);
    valid = !row.provisional && row.maxCount !== undefined && row.maxCount >= info.minimumPeople &&
      scores.every(v => Number.isFinite(v) && v >= 0 && v <= 1);
    if (!valid || row.timeS - last > 1) { active = false; since = null; }
    last = row.timeS;
    if (!valid) continue;
    const ratio = Math.max(...scores.map((score,i) => score / policy.thresholds[labels[i]][j]));
    if (active ? ratio >= release : ratio < 1) { since = null; continue; }
    since ??= last;
    if (last - since >= (active ? drop : rise) - 1e-6) {
      active = !active;
      since = null;
    }
  }
  return valid && at - last <= 1 ? { active, pending: since !== null } : null;
}
