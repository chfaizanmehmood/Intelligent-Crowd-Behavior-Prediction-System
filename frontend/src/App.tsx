import { useCallback, useEffect, useRef, useState } from 'react';
import { getMe, getOverview, getToken, setToken, whenLoggedOut, type Overview, type User } from './api';
import { useLive } from './live';
import { ActivityScreen } from './ui/ActivityScreen';
import { DashboardScreen } from './ui/DashboardScreen';
import { LoginScreen } from './ui/LoginScreen';
import { ProfileScreen } from './ui/ProfileScreen';
import { ReportsScreen } from './ui/ReportsScreen';
import { ResultsScreen } from './ui/ResultsScreen';
import { RiskScreen } from './ui/RiskScreen';
import { useWatch } from './moment';
import { SettingsScreen } from './ui/SettingsScreen';
import { Sidebar } from './ui/Sidebar';
import { ShellContext, type Tab } from './nav';
import { UploadScreen } from './ui/UploadScreen';
import { UsersScreen } from './ui/UsersScreen';
import { ToastProvider, useToast } from './ui/toast';

const KEY = 'icbps.currentVideo';
const USER_KEY = 'icbps.user';
const MENU_KEY = 'icbps.menuOpen';
const THEME_KEY = 'icbps.theme';

export default function App() {
  return <ToastProvider><Shell /></ToastProvider>;
}

function Shell() {
  const toast = useToast();
  const [user, setUser] = useState<User | null>(() => {
    const saved = sessionStorage.getItem(USER_KEY);
    return getToken() && saved ? (JSON.parse(saved) as User) : null;
  });
  const [tab, setTab] = useState<Tab>('dashboard');
  const [videoId, setVideoId] = useState<string | null>(() => localStorage.getItem(KEY));
  const [open, setOpen] = useState(() => (localStorage.getItem(MENU_KEY) ?? (window.innerWidth >= 1100 ? '1' : '0')) === '1');
  const [dark, setDark] = useState(() => localStorage.getItem(THEME_KEY) === 'dark');
  useEffect(() => { document.documentElement.classList.toggle('dark', dark); localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light'); }, [dark]);
  const [photoVersion, setPhotoVersion] = useState(() => Date.now());
  const [overview, setOverview] = useState<Overview | null>(null);

  const keep = useCallback((u: User) => { sessionStorage.setItem(USER_KEY, JSON.stringify(u)); setUser(u); }, []);
  const logOut = useCallback(() => { setToken(null); sessionStorage.removeItem(USER_KEY); setUser(null); setOverview(null); setTab('dashboard'); }, []);
  useEffect(() => { whenLoggedOut(logOut); if (getToken()) getMe().then(keep).catch(() => {}); }, []);

  const live = useLive(user ? videoId : null);
  const moment = useWatch(user ? videoId : null, live);
  const loadOverview = useCallback(() => { getOverview().then(setOverview).catch(() => {}); }, []);
  useEffect(() => { if (user) loadOverview(); }, [user?.username, live.status === 'done', tab === 'dashboard']);

  const wasRunning = useRef(false);
  useEffect(() => {
    const running = live.status === 'starting' || live.status === 'running';
    if (wasRunning.current && live.status === 'done') toast('success', 'Analysis finished.');
    if (live.status === 'error') toast('error', live.error ?? 'The analysis failed.');
    wasRunning.current = running;
  }, [live.status]);

  if (!user) return <LoginScreen onLoggedIn={u => { keep(u); toast('success', `Signed in as ${u.fullName || u.username}`); }} />;
  const watch = (id: string) => { localStorage.setItem(KEY, id); setVideoId(id); setTab('results'); };
  const review = (id: string) => { localStorage.setItem(KEY, id); setVideoId(id); setTab('risk'); };
  const analysing = live.status === 'starting' || live.status === 'running' ? Math.round((live.processed / Math.max(live.total, 1)) * 100) : null;
  const toggle = () => setOpen(o => { localStorage.setItem(MENU_KEY, o ? '0' : '1'); return !o; });
  const admin = user.role === 'admin';
  const forget = (id: string) => { loadOverview(); if (id === videoId) { localStorage.removeItem(KEY); setVideoId(null); } };   // the open video was deleted

  return (
    <ShellContext.Provider value={{ tab, go: setTab, dark, setDark, analysing, current: videoId, admin, forget }}>
    <div className="flex min-h-screen">
      <Sidebar user={user} tab={tab} go={setTab} open={open} toggle={toggle} signOut={logOut} pending={overview?.pendingUsers ?? 0} photoVersion={photoVersion} />
      <main className="min-w-0 flex-1">
        {tab === 'dashboard' && <DashboardScreen user={user} overview={overview} live={live} go={setTab} watch={watch} />}
        {tab === 'upload' && <UploadScreen onReady={watch} />}
        {tab === 'results' && <ResultsScreen videoId={videoId} live={live} watch={moment} goUpload={() => setTab('upload')} goRisk={() => setTab('risk')} />}
        {tab === 'risk' && <RiskScreen videoId={videoId} live={live} watch={moment} goUpload={() => setTab('upload')} />}
        {tab === 'reports' && <ReportsScreen review={review} />}
        {tab === 'activity' && admin && <ActivityScreen />}
        {tab === 'users' && admin && <UsersScreen me={user} onChanged={loadOverview} />}
        {tab === 'settings' && <SettingsScreen user={user} />}
        {tab === 'profile' && <ProfileScreen user={user} photoVersion={photoVersion} onChange={u => { keep(u); setPhotoVersion(Date.now()); }} />}
      </main>
    </div>
    </ShellContext.Provider>
  );
}
