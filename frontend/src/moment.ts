// The moment being watched. Analysis result and Risk and alerts share it, so changing page does not restart the video.
import { useEffect, useMemo, useState } from 'react';
import { getResults, type Results } from './api';
import { lastAtOrBefore, nextLevel } from './crowd';
import type { Live } from './live';
import { AREA_NAMES, areaCounts } from './ui/common';

const COMPASS = ['Up', 'Up right', 'Right', 'Down right', 'Down', 'Down left', 'Left', 'Up left'];

export function useWatch(videoId: string | null, live: Live) {
  const [at, setAt] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [video, setVideo] = useState<Results['video']>(null);
  useEffect(() => { setAt(0); setPlaying(true); setVideo(null); if (videoId) getResults(videoId).then(r => setVideo(r.video)).catch(() => {}); }, [videoId]);
  const times = useMemo(() => live.steps.map(s => s.timeS), [live.steps]);
  const jump = (t: number) => { setPlaying(false); setAt(Math.max(0, lastAtOrBefore(times, t))); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  return { at, setAt, playing, setPlaying, video, times, jump };
}
export type Watch = ReturnType<typeof useWatch>;

/** What the crowd is doing at one analysed step, averaged over the last second so the values are steady. */
export function momentOf(live: Live, at: number) {
  const k = Math.min(at, live.steps.length - 1), step = live.steps[k], risk = live.risk;
  const r = risk ? lastAtOrBefore(risk.timeS, step.timeS) : -1;
  const recent = live.steps.slice(Math.max(0, k - 4), k + 1);
  const dx = recent.reduce((a, s) => a + s.drift[0], 0) / recent.length, dy = recent.reduce((a, s) => a + s.drift[1], 0) / recent.length;
  const heading = Math.atan2(dx, -dy) * 180 / Math.PI;
  const areas = recent.map(s => areaCounts(s.density, live.grid.width, live.grid.height)).reduce((a, b) => a.map((v, i) => v + b[i]));
  return {
    k, step, heading, moving: Math.hypot(dx, dy) > 0.15, compass: COMPASS[Math.round(((heading + 360) % 360) / 45) % 8],
    busiest: AREA_NAMES[areas.indexOf(Math.max(...areas))],
    now: r >= 0 ? risk!.level[r][0] : null, next: r >= 0 ? nextLevel(risk!.level[r]) : null,
  };
}
