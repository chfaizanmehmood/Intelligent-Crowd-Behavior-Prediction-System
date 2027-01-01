// All calls to the backend. The address can be changed with VITE_API_URL.
export const API: string = (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://127.0.0.1:8000';

export class ApiError extends Error {
  constructor(message: string, public code: string | null, public status: number) { super(message.charAt(0).toUpperCase() + message.slice(1)); }
}

const TOKEN_KEY = 'icbps.token';
export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token: string | null) => token ? sessionStorage.setItem(TOKEN_KEY, token) : sessionStorage.removeItem(TOKEN_KEY);
/** Called when the backend says the login is missing or expired. */
let onLoggedOut: () => void = () => {};
export const whenLoggedOut = (fn: () => void) => { onLoggedOut = fn; };

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  try { response = await fetch(API + path, { ...init, headers }); }
  catch { throw new ApiError('Cannot reach the backend. Is it running?', 'unreachable', 0); }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && path !== '/api/login') onLoggedOut();
    const detail = body?.detail;
    const message = typeof detail === 'string' ? detail : detail?.message ?? `Request failed (${response.status})`;
    throw new ApiError(message, detail?.error ?? null, response.status);
  }
  return body as T;
}

export interface UploadResult {
  videoId: string; filename: string; sizeBytes: number; fps: number; frameCount: number;
  width: number; height: number; durationSeconds: number;
}
export interface Step { frameIndex: number; timeS: number; count: number; boxes: number[][]; }
export interface Playback {
  videoId: string; fps: number; frameSize: { width: number; height: number };
  grid: { width: number; height: number }; densityScale: string; steps: Step[]; density: number[][];
}
export interface AlertEvent { time_s: number; kind: 'current' | 'predicted' | 'cleared'; level: number; horizon_s: number; message: string; }
export interface Risk {
  videoId: string; model: string; horizonsS: number[]; levelNames: string[];
  riskConfig: { warning_threshold: number; danger_threshold: number; rise_steps: number; fall_steps: number };
  timeS: number[]; score: number[][]; level: number[][];
  summary: { windows: number; shareOfWindowsNow: Record<string, number>; highestLevelNow: string; highestLevelAnyHorizon: string; alertCount: number };
  alerts: AlertEvent[]; notes: string[];
}
export interface Results {
  videoId: string; processing: boolean; stages: Record<string, { exists: boolean; state: string }>;
  video: { originalFilename: string; sizeBytes: number; uploadedAt: string; fps: number; frameCount: number; width: number; height: number; durationSeconds: number } | null;
}

export const uploadVideo = (file: File) => {
  const form = new FormData();
  form.append('file', file);
  return call<UploadResult>('/api/upload-video', { method: 'POST', body: form });
};
export const analyzeVideo = (id: string) => call<{ totalSeconds: number }>(`/api/analyze-video/${id}`, { method: 'POST' });
export const predictRisk = (id: string) => call<Risk>(`/api/predict-risk/${id}`, { method: 'POST' });
export const getRisk = (id: string) => call<Risk>(`/api/risk/${id}`);
export const getPlayback = (id: string) => call<Playback>(`/api/playback/${id}`);
export const getResults = (id: string) => call<Results>(`/api/results/${id}`);
export const frameUrl = (id: string, frameIndex: number) =>
  `${API}/api/videos/${id}/frame/${frameIndex}?token=${encodeURIComponent(getToken() ?? '')}`;

export interface User { username: string; fullName: string; role: 'operator' | 'admin'; hasPhoto: boolean; active: boolean; pending: boolean; createdAt: string; }
export interface StoredAlert { id: number; videoId: string; timeS: number; kind: 'current' | 'predicted' | 'cleared'; level: string; horizonS: number; message: string; createdAt: string; }
export interface LogEntry { id: number; at: string; username: string; action: string; detail: string; success: boolean; }
export interface SystemSettings { warning_threshold: number; danger_threshold: number; cooldown_s: number; min_predicted_level: number; }

const json = (method: string, body: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const login = (username: string, password: string, role: User['role']) =>
  call<{ token: string; user: User }>('/api/login', json('POST', { username, password, role }));
export const register = (username: string, password: string, fullName: string) => call<{ pending: boolean }>('/api/register', json('POST', { username, password, fullName }));

// my own account
export const getMe = () => call<User>('/api/me');
export const saveName = (fullName: string) => call<User>('/api/me', json('PUT', { fullName }));
export const changePassword = (current: string, next: string) => call<{ changed: boolean }>('/api/me/password', json('POST', { current, new: next }));
export const uploadPhoto = (file: File) => { const form = new FormData(); form.append('file', file); return call<User>('/api/me/photo', { method: 'PUT', body: form }); };
export const removePhoto = () => call<User>('/api/me/photo', { method: 'DELETE' });
export const getMyActivity = () => call<{ entries: LogEntry[] }>('/api/my-activity');
export const photoUrl = (username: string, version: number) => `${API}/api/users/${encodeURIComponent(username)}/photo?v=${version}&token=${encodeURIComponent(getToken() ?? '')}`;

// administrators
export interface ManagedUser extends User { lastSignIn: string | null; actionCount: number; videoCount: number; }
const userPath = (username: string) => `/api/users/${encodeURIComponent(username)}`;
export const getUsers = () => call<{ users: ManagedUser[] }>('/api/users');
export const createUser = (u: { username: string; password: string; fullName: string; role: User['role'] }) => call<User>('/api/users', json('POST', u));
export const changeUser = (username: string, change: { active?: boolean; role?: User['role']; password?: string }) => call<User>(userPath(username), json('PATCH', change));
export const removeUser = (username: string) => call<{ removed: string }>(userPath(username), { method: 'DELETE' });

// dashboard
export interface Overview { videos: number; alerts: number; videosWithDanger: number; analysedSeconds: number; pendingUsers?: number; }
export interface VideoRow { videoId: string; filename: string; uploadedAt: string; uploadedBy: string | null; durationS: number; status: string; maxPeople: number | null; averagePeople: number | null; highestLevel: string | null; alertCount: number; }
export const getOverview = () => call<Overview>('/api/overview');
export const getVideos = (limit = 12) => call<{ videos: VideoRow[] }>(`/api/videos?limit=${limit}`);
export const getAlerts = (videoId?: string) => call<{ alerts: StoredAlert[] }>('/api/alerts' + (videoId ? `?video_id=${videoId}` : ''));
export const generateAlert = (id: string) => call<{ alertCount: number }>(`/api/generate-alert/${id}`, { method: 'POST' });
export const getActivityLog = (limit = 500, username?: string) => call<{ entries: LogEntry[] }>(`/api/activity-log?limit=${limit}${username ? `&username=${encodeURIComponent(username)}` : ''}`);
export const deleteVideo = (id: string) => call<{ deleted: string; filename: string }>(`/api/videos/${id}`, { method: 'DELETE' });
export const clearActivity = (olderThanDays: number) => call<{ removed: number }>(`/api/activity-log?older_than_days=${olderThanDays}`, { method: 'DELETE' });
export const getSettings = () => call<{ settings: SystemSettings; defaults: SystemSettings }>('/api/settings');
export const saveSettings = (values: Partial<SystemSettings>) =>
  call<{ settings: SystemSettings; defaults: SystemSettings }>('/api/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });

// reports, recording details and what was done about alerts
export type AlertAction = 'checked' | 'staff_sent' | 'entry_held' | 'exits_opened' | 'announcement' | 'emergency' | 'false_alarm';
export interface AlertAnswer { timeS: number; kind: string; action: AlertAction; username: string; at: string; }
export interface VideoDetails { videoId: string; camera: string; recordedAt: string | null; }
export interface PeriodNumbers { minutes: number; averagePeople: number; peakPeople: number; unsafeShare: number; dangerousMinutes: number; alerts: number; days: number; unsafeDays: number; mainSign: Indicator | null; }
export interface Slot extends PeriodNumbers { weekday: number; hour: number; }
export interface Pattern extends PeriodNumbers { weekday: number | null; hour: number; }
export interface Report {
  days: number; camera: string; cameras: string[]; minDays: number; outsidePeriod: number; undated: { videoId: string; filename: string }[];
  totals: PeriodNumbers & { videos: number; alertsAnswered: number }; slots: Slot[]; patterns: Pattern[];
  videos: { videoId: string; filename: string; camera: string; recordedAt: string; durationS: number; maxPeople: number; alertCount: number; highestLevel: string | null }[];
}
export const getReport = (days: number, camera: string) => call<Report>(`/api/report?days=${days}&camera=${encodeURIComponent(camera)}&tz_minutes=${-new Date().getTimezoneOffset()}`);
export const getDetails = (id: string) => call<VideoDetails>(`/api/videos/${id}/details`);
export const saveDetails = (id: string, camera: string, recordedAt: string | null) => call<VideoDetails>(`/api/videos/${id}/details`, json('PUT', { camera, recordedAt }));
export const getAnswers = (id: string) => call<{ responses: AlertAnswer[] }>(`/api/alerts/${id}/responses`);
export const answerAlert = (id: string, timeS: number, kind: string, action: AlertAction) => call<{ responses: AlertAnswer[] }>(`/api/alerts/${id}/respond`, json('POST', { timeS, kind, action }));

// phone alerts for field staff
export interface PhoneState { enabled: boolean; channel: string | null; link: string | null; }
export interface PhoneMessages { enabled: boolean; messages: { timeS: number; kind: string; username: string; at: string }[]; }
export const getPhone = () => call<PhoneState>('/api/phone-alerts');
export const phoneOn = () => call<PhoneState>('/api/phone-alerts', { method: 'POST' });
export const phoneOff = () => call<PhoneState>('/api/phone-alerts', { method: 'DELETE' });
export const phoneTest = () => call<{ sent: boolean }>('/api/phone-alerts/test', { method: 'POST' });
export const getSent = (id: string) => call<PhoneMessages>(`/api/alerts/${id}/phone`);
export const sendToPhones = (id: string, timeS: number, kind: string) => call<PhoneMessages>(`/api/alerts/${id}/phone`, json('POST', { timeS, kind }));

export interface LiveStep { frameIndex: number; timeS: number; count: number; speed: number; drift: [number, number]; boxes: number[][]; density: number[]; }
export type Indicator = 'density_buildup' | 'opposing_flow' | 'sudden_acceleration' | 'stop_and_go' | 'panic_like_movement' | 'congestion_bottleneck_like';
export interface BehaviourEvent { indicator: Indicator; startS: number; endS: number; regions: string[]; wholeFrame: boolean; }
export interface Behaviour { eventCounts: Record<Indicator, number>; events: BehaviourEvent[]; }
export interface LiveRisk {
  horizonsS: number[]; levelNames: string[]; timeS: number[]; score: number[][]; level: number[][];
  riskConfig: { warning_threshold: number; danger_threshold: number };
  summary: { highestLevelNow: string; highestLevelAnyHorizon: string; alertCount: number; shareOfWindowsNow: Record<string, number> };
  alerts: AlertEvent[];
}
export interface ForecastPeak { score: number; x: number; y: number }
export interface Forecast {
  model: string; historyS: number; labels: string[]; horizonsS: number[]; minimumPeople: number;
  grid: { width: number; height: number; block: number };
  previewMinimum?: number;
  rows: { timeS: number; provisional?: boolean; maxCount?: number; peaks: ForecastPeak[][] }[]; error: string | null;
}
export const forecastSaved = (id: string) => call<Forecast>(`/api/forecast/${id}`, { method: 'POST' });
export interface LiveState {
  forecast?: Forecast;
  videoId: string; status: 'starting' | 'running' | 'done' | 'error'; error: string | null;
  processedSteps: number; totalSteps: number; from: number; frameSize: { width: number; height: number } | null;
  grid: { width: number; height: number }; processingSeconds: number | null; steps: LiveStep[]; risk: LiveRisk | null; behaviour: Behaviour | null;
}
export const startLive = (id: string, force = false) => call<{ status: string }>(`/api/live/${id}/start${force ? '?force=true' : ''}`, { method: 'POST' });
export const getLive = (id: string, since: number) => call<LiveState>(`/api/live/${id}?since=${since}`);

/** Upload with a progress callback (0..1). */
export function uploadVideoWithProgress(file: File, onProgress: (fraction: number) => void): Promise<UploadResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', API + '/api/upload-video');
    const token = getToken();
    if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onerror = () => reject(new ApiError('Cannot reach the backend. Is it running?', 'unreachable', 0));
    xhr.onload = () => {
      let body: any = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as UploadResult);
      if (xhr.status === 401) onLoggedOut();
      const detail = body?.detail;
      reject(new ApiError(typeof detail === 'string' ? detail : detail?.message ?? `Upload failed (${xhr.status})`, detail?.error ?? null, xhr.status));
    };
    const form = new FormData(); form.append('file', file);
    xhr.send(form);
  });
}
