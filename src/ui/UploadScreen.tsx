import { Activity, ScanSearch, ShieldAlert, Trash2, Upload, UploadCloud } from 'lucide-react';
import { useContext, useEffect, useRef, useState } from 'react';
import { DetailFields, localInput } from './Details';
import { ApiError, getVideos, saveDetails, startLive, uploadVideoWithProgress, type VideoRow } from '../api';
import { Button, Card, LEVELS, LevelBadge, Page, ProgressBar, ago, seconds, shortName } from './common';
import { ShellContext } from '../nav';
import { DeleteVideos } from './Manage';
import { useToast } from './toast';

const size = (bytes: number) => bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
const STAGES = [
  { icon: Upload, title: 'Check', text: 'The file is checked and stored.' },
  { icon: ScanSearch, title: 'Count', text: 'People are found in every sampled frame.' },
  { icon: Activity, title: 'Measure', text: 'Crowd density and movement are measured.' },
  { icon: ShieldAlert, title: 'Predict', text: 'The crowd level now and what comes next.' },
];

export function UploadScreen({ onReady }: { onReady: (videoId: string) => void }) {
  const toast = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [info, setInfo] = useState<{ s: number; w: number; h: number } | null>(null);
  const [over, setOver] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);   // null = not uploading
  const [camera, setCamera] = useState(() => localStorage.getItem('icbps.camera') ?? '');
  const [when, setWhen] = useState('');
  const [recent, setRecent] = useState<VideoRow[]>([]);
  const input = useRef<HTMLInputElement>(null);
  const { admin, analysing, current } = useContext(ShellContext);
  const [shown, setShown] = useState(8);
  const [picked, setPicked] = useState<string[]>([]);
  const [deleting, setDeleting] = useState(false);
  const loadVideos = () => { setPicked([]); getVideos(200).then(r => setRecent(r.videos)).catch(() => {}); };
  useEffect(loadVideos, []);
  const pick = (id: string) => setPicked(p => p.includes(id) ? p.filter(x => x !== id) : [...p, id]);
  useEffect(() => {
    setInfo(null);
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const choose = (f: File | undefined | null) => {
    if (!f) return;
    if (!/\.(mp4|avi|mov|mkv)$/i.test(f.name)) { toast('error', 'Please choose an MP4, AVI, MOV or MKV video.'); return; }
    setFile(f); setWhen(localInput(new Date(Math.min(f.lastModified, Date.now()))));   // a good first guess; the user can change it
  };
  async function go() {
    if (!file) return;
    setProgress(0);
    try {
      const uploaded = await uploadVideoWithProgress(file, setProgress);
      localStorage.setItem('icbps.camera', camera.trim());
      await saveDetails(uploaded.videoId, camera, when ? new Date(when).toISOString() : null);
      await startLive(uploaded.videoId);
      toast('success', 'Video accepted. Analysis started.');
      onReady(uploaded.videoId);
    } catch (e) { toast('error', (e as ApiError).message); setProgress(null); }
  }

  return (
    <Page title="Video upload" subtitle="Add a recorded video. You can watch the results while it is being analysed.">
      <Card>
        {progress !== null ? (
          <div className="py-8">
            <div className="flex items-center justify-between text-sm"><span className="font-semibold" title={file?.name}>{shortName(file?.name ?? '', 60)}</span><span className="text-muted">{progress < 1 ? `Uploading ${Math.round(progress * 100)}%` : 'Checking the video…'}</span></div>
            <div className="mt-3"><ProgressBar value={progress} active /></div>
          </div>
        ) : file ? (
          <div className="grid items-center gap-6 md:grid-cols-[320px_1fr]">
            <video src={preview ?? undefined} muted controls className="aspect-video w-full rounded-xl bg-navy" onLoadedMetadata={e => setInfo({ s: e.currentTarget.duration, w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight })} />
            <div className="min-w-0">
              <div className="text-lg font-semibold [overflow-wrap:anywhere]" title={file.name}>{shortName(file.name, 70)}</div>
              <dl className="mt-3 flex flex-wrap gap-x-8 gap-y-2 text-sm">
                {([['Size', size(file.size)], ['Length', info && isFinite(info.s) ? seconds(info.s) : null], ['Picture', info?.w ? `${info.w} × ${info.h}` : null]] as const).map(([k, v]) => v && <div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="font-medium">{v}</dd></div>)}
              </dl>
              <div className="mt-5"><DetailFields {...{ camera, setCamera, when, setWhen }} /></div>
              <div className="mt-5 flex gap-3"><Button onClick={go}>Upload and analyse</Button><Button kind="plain" onClick={() => setFile(null)}>Choose another</Button></div>
            </div>
          </div>
        ) : (
          <button type="button" onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={e => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]); }} onClick={() => input.current?.click()}
            className={`flex w-full flex-col items-center rounded-2xl border-2 border-dashed px-6 py-14 transition ${over ? 'border-accent bg-accent-soft' : 'border-muted/40 bg-page/60 hover:border-accent/60 hover:bg-accent-soft/40'}`}>
            <UploadCloud className="h-12 w-12 text-accent" strokeWidth={1.5} /><span className="mt-4 text-lg font-semibold">Drag a video here, or click to browse</span><span className="mt-1 text-sm text-muted">MP4, AVI, MOV or MKV</span>
          </button>
        )}
        <input ref={input} type="file" accept=".mp4,.avi,.mov,.mkv" className="hidden" onChange={e => { choose(e.target.files?.[0]); e.target.value = ''; }} />
      </Card>
      <Card title="What happens next">
        <ol className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">{STAGES.map(s => <li key={s.title} className="flex gap-3.5"><s.icon className="mt-0.5 h-6 w-6 shrink-0 text-accent" strokeWidth={1.8} /><div><div className="text-sm font-semibold">{s.title}</div><div className="mt-0.5 text-sm text-muted">{s.text}</div></div></li>)}</ol>
      </Card>
      {recent.length > 0 && (
        <Card>
          <div className="mb-4 flex min-h-[38px] flex-wrap items-center gap-4"><h2 className="text-[15px] font-semibold">Earlier videos <span className="font-normal text-muted">({recent.length})</span></h2>
            {admin && <div className="ml-auto flex items-center gap-4"><label className="flex items-center gap-2 text-sm text-muted"><input type="checkbox" checked={picked.length === recent.length} onChange={e => setPicked(e.target.checked ? recent.map(v => v.videoId) : [])} className="h-4 w-4 accent-accent" /> Select all</label>
              <Button kind="danger" disabled={!picked.length} onClick={() => setDeleting(true)}><Trash2 className="h-4 w-4" /> Delete{picked.length > 0 && ` (${picked.length})`}</Button></div>}
          </div>
          {deleting && <DeleteVideos videos={recent.filter(v => picked.includes(v.videoId))} onClose={() => setDeleting(false)} onDone={loadVideos} />}
          <ul className="divide-y divide-line text-sm">{recent.slice(0, shown).map(v => <li key={v.videoId} className="-mx-3 flex items-center gap-4 rounded-lg px-3 py-2.5 transition-colors hover:bg-accent-soft/50">{admin && <input type="checkbox" aria-label={`Select ${v.filename}`} checked={picked.includes(v.videoId)} onChange={() => pick(v.videoId)} className="h-4 w-4 shrink-0 accent-accent" />}<div className="min-w-0 flex-1"><div className="font-medium [overflow-wrap:anywhere]" title={v.filename}>{shortName(v.filename, 64)}</div><div className="text-xs text-muted">{ago(v.uploadedAt)} · {seconds(v.durationS)}</div></div>{v.highestLevel ? <LevelBadge level={LEVELS.indexOf(v.highestLevel as typeof LEVELS[number])} /> : <span className="whitespace-nowrap rounded-full bg-page px-3 py-1 text-sm font-semibold text-muted">{v.videoId === current && analysing !== null ? 'Analysing' : v.status === 'analysed' ? 'No result' : 'Not analysed'}</span>}<Button kind="plain" onClick={() => onReady(v.videoId)}>Open</Button></li>)}</ul>
          {recent.length > shown && <div className="mt-4 text-center"><Button kind="plain" onClick={() => setShown(n => n + 20)}>Show more ({recent.length - shown} left)</Button></div>}
        </Card>
      )}
    </Page>
  );
}
