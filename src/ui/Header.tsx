import { Moon, Sun } from 'lucide-react';
import { useContext, useEffect, useState, type ReactNode } from 'react';
import { iconOf, ShellContext } from '../nav';
import { Button } from './common';

function Clock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => { const t = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(t); }, []);
  return (
    <div className="hidden text-right leading-tight lg:block">
      <div className="text-sm font-semibold tabular-nums">{now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</div>
      <div className="text-xs text-muted">{now.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' })}</div>
    </div>
  );
}

const ROUND = 'grid h-10 w-10 shrink-0 place-items-center rounded-xl text-muted transition hover:bg-page hover:text-ink';

/** The bar at the top of every page: page name, the page's own buttons, clock and theme. */
export function Header({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) {
  const shell = useContext(ShellContext);
  const Icon = iconOf(shell.tab);
  return (
    <header className="no-print sticky top-0 z-10 border-b border-line bg-surface">
      <div className="flex min-h-[60px] flex-wrap items-center gap-x-3 gap-y-2 py-1.5 pl-8 pr-4 lg:pr-6">
        <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl border border-sky-400/30 bg-navy text-sky-400"><Icon className="h-[18px] w-[18px]" /></span>
        <div className="min-w-0 flex-1 basis-40"><h1 className="truncate text-[17px] font-bold leading-tight tracking-tight">{title}</h1>{subtitle && <p className="truncate text-xs text-muted">{subtitle}</p>}</div>
        {shell.analysing !== null && shell.tab !== 'results' && shell.tab !== 'risk' && <Button kind="plain" onClick={() => shell.go('results')}><span className="spinner text-accent" /> Analysing {shell.analysing}%</Button>}
        {action}
        <span aria-hidden className="mx-1 hidden h-8 w-px bg-line lg:block" />
        <Clock />
        <button onClick={() => shell.setDark(!shell.dark)} aria-label={shell.dark ? 'Use the light theme' : 'Use the dark theme'} title={shell.dark ? 'Light theme' : 'Dark theme'} className={ROUND}>{shell.dark ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}</button>
      </div>
    </header>
  );
}
