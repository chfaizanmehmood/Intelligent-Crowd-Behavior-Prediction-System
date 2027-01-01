type Peak = { score: number; x: number; y: number };
type Limits = { warning_threshold: number; danger_threshold: number };

// Experimental M9 display policy. The model scores behaviours, not labelled risk classes.
export function forecastLevel(peaks: Peak[][] | undefined, horizon: number, limits?: Limits, labels?: string[]) {
  if (!peaks?.length || !limits || !Number.isFinite(limits.warning_threshold) ||
      !(0 < limits.warning_threshold && limits.warning_threshold < limits.danger_threshold && limits.danger_threshold <= 1)) return null;
  const values = peaks.map(p => p[horizon]);
  if (values.some(p => !p || !Number.isFinite(p.score) || p.score < 0 || p.score > 1)) return null;
  if (labels && labels.length !== values.length) return null;
  const index = values.reduce((best, v, i) => {
    if (labels && !['congestion', 'opposing flow', 'density build-up'].includes(labels[i])) return best;
    return best < 0 || v.score > values[best].score ? i : best;
  }, -1);
  if (index < 0) return null;
  const peak = values[index];
  const level = peak.score >= limits.danger_threshold ? 2 : peak.score >= limits.warning_threshold ? 1 : 0;
  return { level, index, peak };
}

// Independent thresholds let Warning confirm even if scores straddle Dangerous.
// Replay in video time so seeking and playback speed cannot change a decision.
export function stableForecast(rows: { timeS: number; peaks: Peak[][] }[], at: number,
    horizon: number, limits: Limits | undefined, labels: string[], shared = false) {
  if (!limits) return null;
  const gates = [limits.warning_threshold, limits.danger_threshold].map(threshold => ({
    threshold, active: false, since: null as number | null,
  }));
  let previous = -Infinity;
  let raw: ReturnType<typeof forecastLevel> = null;
  for (const row of rows) {
    if (row.timeS > at) break;
    raw = forecastLevel(row.peaks, horizon, limits, labels);
    if (!raw || row.timeS - previous > 1) {
      for (const gate of gates) { gate.active = false; gate.since = null; }
    }
    previous = row.timeS;
    if (!raw) continue;
    let dangerScore = raw.peak.score;
    if (shared) {
      // Require corroborating signals in overlapping neighbourhoods.
      const points = labels.flatMap((label, i) =>
        ['congestion', 'opposing flow', 'density build-up'].includes(label) ? [row.peaks[i][horizon]] : []);
      dangerScore = 0;
      for (let i = 0; i < points.length; i++) {
        for (const other of points.slice(i + 1)) {
          const point = points[i];
          if (Math.abs(point.x - other.x) < 3 && Math.abs(point.y - other.y) < 3) {
            dangerScore = Math.max(dangerScore, Math.min(point.score, other.score));
          }
        }
      }
      if (dangerScore < limits.danger_threshold && raw.level === 2) raw.level = 1;
    }
    for (const [i, gate] of gates.entries()) {
      const score = i === 1 ? dangerScore : raw.peak.score;
      const changing = gate.active ? score < 0.8 * gate.threshold : score >= gate.threshold;
      if (!changing) { gate.since = null; continue; }
      gate.since ??= previous;
      if (previous - gate.since >= (gate.active ? 5 : 1) - 1e-6) {
        gate.active = !gate.active;
        gate.since = null;
      }
    }
  }
  if (!raw || at - previous > 1) return null;
  const confirmed = gates[1].active ? 2 : gates[0].active ? 1 : 0;
  const rising = raw.level > confirmed;
  return { ...raw, level: rising && !confirmed ? null : confirmed, rising, holding: raw.level < confirmed };
}
