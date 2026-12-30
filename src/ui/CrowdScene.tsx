import { useEffect, useRef } from 'react';

/**
 * Sign-in background: an illustrated plaza at night, seen from above. People (dots) walk along paths, slow down where
 * the paths meet, and the ground glows where it gets crowded. It is a drawing computed in the browser, not real footage.
 */
const PATHS = [
  [[-0.05, 0.72], [0.14, 0.58], [0.3, 0.42], [0.55, 0.22], [1.05, 0.1]],
  [[-0.05, 0.12], [0.14, 0.26], [0.3, 0.42], [0.6, 0.62], [1.05, 0.88]],
  [[0.26, -0.06], [0.27, 0.18], [0.31, 0.42], [0.4, 0.72], [0.52, 1.06]],
  [[1.05, 0.42], [0.62, 0.4], [0.32, 0.42], [0.12, 0.42], [-0.05, 0.4]],
];
const CELL = 26;

function pointAt(path: number[][], t: number) {
  const s = Math.min(Math.max(t, 0), 0.9999) * (path.length - 1), i = Math.floor(s), f = s - i, u = f * f * (3 - 2 * f);
  return [path[i][0] + (path[i + 1][0] - path[i][0]) * u, path[i][1] + (path[i + 1][1] - path[i][1]) * u];
}

export function CrowdScene() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!, ctx = canvas.getContext('2d')!;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const people = Array.from({ length: 460 }, () => ({ path: Math.floor(rnd() * PATHS.length), t: rnd(), v: 0.00022 + rnd() * 0.0003, off: (rnd() + rnd() - 1) * 0.085, r: 1.5 + rnd() * 1.3, sway: rnd() * 6.3 }));
    let w = 0, h = 0, frame = 0, last = 0;
    const resize = () => {
      const k = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth; h = canvas.clientHeight;
      canvas.width = w * k; canvas.height = h * k; ctx.setTransform(k, 0, 0, k, 0, 0);
      if (still) draw(0);
    };
    const draw = (now: number) => {
      const dt = Math.min(now - last, 50) / 16.7; last = now;
      ctx.fillStyle = '#081026'; ctx.fillRect(0, 0, w, h);
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      for (const [width, colour] of [[0.2, '#0c1838'], [0.13, '#101f47']] as const) {
        ctx.strokeStyle = colour; ctx.lineWidth = Math.min(w, h) * width;
        for (const p of PATHS) { ctx.beginPath(); for (let k = 0; k <= 40; k++) { const [x, y] = pointAt(p, k / 40); k ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h); } ctx.stroke(); }
      }
      const cols = Math.ceil(w / CELL), rows = Math.ceil(h / CELL), heat = new Float32Array(cols * rows);
      const spots = people.map(p => {
        const [cx, cy] = pointAt(PATHS[p.path], p.t);
        const crowded = Math.max(0, 1 - Math.hypot(cx - 0.3, cy - 0.42) / 0.2);
        p.t += p.v * dt * (1 - 0.72 * crowded); if (p.t > 1) p.t = 0;          // slower where the paths meet
        const [ax, ay] = pointAt(PATHS[p.path], p.t + 0.01);
        const dx = ax - cx, dy = ay - cy, len = Math.hypot(dx, dy) || 1, off = p.off + Math.sin(now / 900 + p.sway) * 0.002;
        const x = (cx - (dy / len) * off) * w, y = (cy + (dx / len) * off) * h;
        const c = Math.floor(x / CELL), r = Math.floor(y / CELL);
        if (c >= 0 && r >= 0 && c < cols && r < rows) heat[r * cols + c] += 1;
        return { x, y, r: p.r, c, k: r };
      });
      const warmth = (c: number, r: number) => { let s = 0; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const i = r + a, j = c + b; if (i >= 0 && j >= 0 && i < rows && j < cols) s += heat[i * cols + j]; } return s / 9; };
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const v = warmth(c, r); if (v < 0.35) continue;
        const a = Math.min((v - 0.35) / 1.4, 1);
        ctx.fillStyle = a > 0.55 ? `rgba(249,115,22,${0.1 + a * 0.26})` : `rgba(56,189,248,${0.05 + a * 0.24})`;
        ctx.fillRect(c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2);
      }
      for (const s of spots) {
        const hot = s.c >= 0 && s.k >= 0 && s.c < cols && s.k < rows && warmth(s.c, s.k) > 1.1;
        ctx.fillStyle = hot ? '#fdba74' : '#bae6fd'; ctx.beginPath(); ctx.arc(s.x, s.y, s.r, 0, 6.3); ctx.fill();
      }
      if (!still) frame = requestAnimationFrame(draw);
    };
    const watch = new ResizeObserver(resize); watch.observe(canvas); resize();
    if (!still) frame = requestAnimationFrame(draw);
    return () => { cancelAnimationFrame(frame); watch.disconnect(); };
  }, []);
  return <canvas ref={ref} aria-hidden className="absolute inset-0 h-full w-full" />;
}
