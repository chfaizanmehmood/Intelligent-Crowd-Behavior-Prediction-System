import { createContext } from 'react';
import { BarChart3, CalendarClock, FileSpreadsheet, LayoutDashboard, ShieldAlert, Sliders, UserRound, Users, Video, type LucideIcon } from 'lucide-react';

export type Tab = 'dashboard' | 'upload' | 'results' | 'risk' | 'reports' | 'activity' | 'users' | 'settings' | 'profile';
export const NAV: { id: Tab; label: string; desc: string; icon: LucideIcon; admin?: boolean }[] = [
  { id: 'dashboard', label: 'Dashboard', desc: 'Totals and recent videos', icon: LayoutDashboard },
  { id: 'upload', label: 'Video upload', desc: 'Add a recorded video', icon: Video },
  { id: 'results', label: 'Analysis result', desc: 'People, density, movement', icon: BarChart3 },
  { id: 'risk', label: 'Prediction and alerts', desc: 'Current risk and 3–10 s outlook', icon: ShieldAlert },
  { id: 'reports', label: 'Reports', desc: 'Patterns over days', icon: CalendarClock },
  { id: 'activity', label: 'Activity log', desc: 'Who did what and when', icon: FileSpreadsheet, admin: true },
  { id: 'users', label: 'Users', desc: 'Accounts and access', icon: Users, admin: true },
  { id: 'settings', label: 'System settings', desc: 'Thresholds and display', icon: Sliders },
];
export const iconOf = (tab: Tab): LucideIcon => NAV.find(n => n.id === tab)?.icon ?? UserRound;

/** What the header bar of every page needs from the application. */
export interface Shell { tab: Tab; go: (t: Tab) => void; dark: boolean; setDark: (d: boolean) => void; analysing: number | null; current: string | null; admin: boolean; forget: (videoId: string) => void; }
export const ShellContext = createContext<Shell>({ tab: 'dashboard', go: () => {}, dark: false, setDark: () => {}, analysing: null, current: null, admin: false, forget: () => {} });
