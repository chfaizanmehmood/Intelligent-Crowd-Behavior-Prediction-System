import { ChevronLeft, LogOut } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { User } from '../api';
import { Avatar } from './Avatar';
import { Logo, LogoMark } from './Logo';
import { NAV, type Tab } from '../nav';

/** True in a low window: the menu then drops the second line of each item, so every item stays in view. */
function useLow() {
  const [low, setLow] = useState(window.innerHeight < 690);
  useEffect(() => { const look = () => setLow(window.innerHeight < 690); window.addEventListener('resize', look); return () => window.removeEventListener('resize', look); }, []);
  return low;
}

/** The left menu. It slides between full width and icons only; the highlight slides to the open page. */
export function Sidebar({ user, tab, go, open, toggle, signOut, pending, photoVersion }: {
  user: User; tab: Tab; go: (t: Tab) => void; open: boolean; toggle: () => void; signOut: () => void; pending: number; photoVersion: number;
}) {
  const items = NAV.filter(n => !n.admin || user.role === 'admin');
  const at = items.findIndex(n => n.id === tab);
  const low = useLow(), ROW = low ? 44 : 58;   // height of one menu row, so the highlight can slide to it
  const list = useRef<HTMLElement>(null);
  useEffect(() => { list.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' }); }, [tab, low]);
  const text = `min-w-0 flex-1 overflow-hidden transition-opacity duration-200 ${open ? 'opacity-100' : 'pointer-events-none opacity-0'}`;
  return (
    <aside className={`sticky top-0 z-20 flex h-screen shrink-0 flex-col border-r border-white/5 bg-navy text-slate-300 transition-[width] duration-300 ease-out ${open ? 'w-[272px]' : 'w-[76px]'}`}>
      <button onClick={toggle} aria-label={open ? 'Hide the menu' : 'Show the menu'} title={open ? 'Hide the menu' : 'Show the menu'} aria-expanded={open}
        className="group absolute -right-5 top-[10px] z-10 grid h-10 w-10 place-items-center rounded-full text-sky-400">
        <span className="grid h-8 w-8 place-items-center rounded-full border border-sky-400/60 bg-navy-light shadow-md transition group-hover:border-sky-400 group-hover:text-white"><ChevronLeft className={`h-[18px] w-[18px] transition-transform duration-300 ${open ? '' : 'rotate-180'}`} /></span>
      </button>
      <div className="h-[61px] shrink-0 overflow-hidden border-b border-white/10 px-[18px] py-[10px]">{open ? <Logo /> : <LogoMark />}</div>
      <nav ref={list} className="no-scrollbar relative flex-1 overflow-y-auto overflow-x-hidden px-3 py-4">
        {at >= 0 && <span aria-hidden className="absolute left-3 right-3 top-4 rounded-lg border-l-4 border-sky-400 bg-sky-400/10 transition-transform duration-300 ease-out"
          style={{ height: ROW - 6, transform: `translateY(${at * ROW}px)` }} />}
        {items.map(n => {
          const active = n.id === tab;
          return (
            <button key={n.id} onClick={() => go(n.id)} title={open ? undefined : n.label} aria-label={n.label} aria-current={active ? 'page' : undefined} style={{ height: ROW - 6, marginBottom: 6 }}
              className={`group relative flex w-full items-center gap-3.5 rounded-lg pl-4 pr-3 text-left transition-colors ${active ? 'text-sky-400' : 'hover:bg-surface/5 hover:text-white'}`}>
              <span className="relative"><n.icon className={`h-[19px] w-[19px] shrink-0 ${active ? 'text-sky-400' : 'text-slate-400 group-hover:text-white'}`} />
                {n.id === 'users' && pending > 0 && !open && <span className="absolute -right-1 -top-1 h-2.5 w-2.5 rounded-full bg-warn" />}</span>
              <span className={text}><span className="block truncate text-sm font-semibold">{n.label}</span>{!low && <span className="block truncate text-xs text-slate-400">{n.desc}</span>}</span>
              {n.id === 'users' && pending > 0 && open && <span className="rounded-full bg-warn px-2 py-0.5 text-xs font-bold text-white">{pending}</span>}
            </button>
          );
        })}
      </nav>
      <div className={`space-y-1.5 border-t border-white/10 px-3 ${low ? 'py-1.5' : 'py-3'}`}>
        <button onClick={() => go('profile')} title="My profile" aria-label="My profile" className={`flex w-full items-center gap-3 rounded-lg border-l-4 pl-1.5 pr-3 text-left hover:bg-surface/5 ${low ? 'h-10' : 'h-[52px]'} ${tab === 'profile' ? 'border-sky-400 bg-sky-400/10' : 'border-transparent'}`}>
          <Avatar user={user} size={32} version={photoVersion} />
          <span className={text}><span className="block truncate text-sm font-semibold text-white">{user.fullName || user.username}</span><span className="block truncate text-xs text-slate-400"><span className="capitalize">{user.role}</span> · My profile</span></span>
        </button>
        <button onClick={signOut} title="Sign out" aria-label="Sign out" className="flex h-10 w-full items-center gap-3 overflow-hidden rounded-lg pl-4 text-left text-sm font-medium text-slate-400 hover:bg-red-500/10 hover:text-red-300">
          <LogOut className="h-[18px] w-[18px] shrink-0" /><span className={`whitespace-nowrap ${text}`}>Sign out</span>
        </button>
      </div>
    </aside>
  );
}
