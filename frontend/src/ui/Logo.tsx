/** The project logo made simple for small sizes: a dome camera, its view, a crowd and an arrow for what comes next. */
function CrowdCamera({ size }: { size: number }) {
  return (
    <svg viewBox="0 0 48 48" width={size} height={size} aria-hidden>
      <path d="M19 15 3 40H45L29 15z" fill="currentColor" fillOpacity=".2"/>
      <g fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M9 8.5V5.5Q9 3 11.5 3H36.5Q39 3 39 5.5V8.5z"/>
        <path d="M12.5 8.5a11.5 11.5 0 0 0 23 0"/>
        <path d="M31.5 28C36 27.5 36 21.5 43 21"/>
        <path d="M40 17.6 43.6 21 40.4 24.6"/>
      </g>
      <g fill="currentColor">
        <circle cx="24" cy="13" r="3"/>
        <circle cx="24" cy="31" r="4"/>
        <path d="M16.5 46v-1.8a7.5 7.5 0 0 1 15 0V46z"/>
        <circle cx="10.5" cy="35.5" r="3.2"/>
        <path d="M4 46v-.6a6.2 6.2 0 0 1 10-4.9 10 10 0 0 0-.6 3.6V46z"/>
        <circle cx="37.5" cy="35.5" r="3.2"/>
        <path d="M44 46v-.6a6.2 6.2 0 0 0-10-4.9 10 10 0 0 1 .6 3.6V46z"/>
      </g>
    </svg>
  );
}

/** The logo in a rounded square, used wherever the name ICBPS appears. */
export function LogoMark({ size = 40 }: { size?: number }) {
  return (
    <span className="grid shrink-0 place-items-center rounded-xl border border-sky-400/30 bg-sky-400/10 text-sky-400" style={{ width: size, height: size }}>
      <CrowdCamera size={size * 0.78} />
    </span>
  );
}

export function Logo({ size = 40, dark = false }: { size?: number; dark?: boolean }) {
  return (
    <span className="flex items-center gap-3">
      <LogoMark size={size} />
      <span className="leading-tight">
        <span className={`block text-[17px] font-bold tracking-wider ${dark ? 'text-ink' : 'text-white'}`}>ICBPS</span>
        <span className={`block whitespace-nowrap text-xs ${dark ? 'text-muted' : 'text-slate-400'}`}>Crowd behaviour prediction</span>
      </span>
    </span>
  );
}
