import { useEffect, useRef, useState } from 'react';
import { ApiError, getLive, startLive, type Behaviour, type LiveRisk, type LiveState, type LiveStep } from './api';

export interface Live {
  forecast?: LiveState['forecast'];
  steps: LiveStep[]; processed: number; total: number; status: LiveState['status'] | 'idle' | 'loading';
  risk: LiveRisk | null; error: string | null; frameSize: LiveState['frameSize']; grid: LiveState['grid']; seconds: number | null; behaviour: Behaviour | null;
}
const EMPTY: Live = { steps: [], processed: 0, total: 0, status: 'idle', risk: null, error: null, frameSize: null, grid: { width: 32, height: 18 }, seconds: null, behaviour: null };

/** Starts the analysis of a video (if not done yet) and keeps collecting new steps while it runs. */
export function useLive(videoId: string | null): Live {
  const [live, setLive] = useState<Live>(EMPTY);
  const steps = useRef<LiveStep[]>([]);
  useEffect(() => {
    steps.current = []; setLive(videoId ? { ...EMPTY, status: 'loading' } : EMPTY);
    if (!videoId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const s = await getLive(videoId, steps.current.length);
        if (stopped) return;
        steps.current = [...steps.current, ...s.steps];
        setLive({ steps: steps.current, processed: s.processedSteps, total: s.totalSteps, status: s.status, risk: s.risk, forecast: s.forecast,
                  error: s.error, frameSize: s.frameSize, grid: s.grid, seconds: s.processingSeconds, behaviour: s.behaviour });
        if (s.status === 'starting' || s.status === 'running') timer = setTimeout(poll, 700);
      } catch (e) {
        if (stopped) return;
        if ((e as ApiError).code === 'not_started') { try { await startLive(videoId); timer = setTimeout(poll, 300); } catch (e2) { setLive({ ...EMPTY, status: 'error', error: (e2 as Error).message }); } }
        else setLive({ ...EMPTY, status: 'error', error: (e as Error).message });
      }
    };
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [videoId]);
  return live;
}
