import { useContext, useState } from 'react';
import { clearActivity, deleteVideo, type ApiError, type VideoRow } from '../api';
import { ShellContext } from '../nav';
import { Button, Modal } from './common';
import { INPUT } from './form';
import { useToast } from './toast';

/** Asks first, then deletes one or more videos for good (administrators). */
export function DeleteVideos({ videos, onClose, onDone }: { videos: VideoRow[]; onClose: () => void; onDone: () => void }) {
  const toast = useToast();
  const { forget } = useContext(ShellContext);
  const [busy, setBusy] = useState(false);
  const one = videos.length === 1;
  const go = async () => {
    setBusy(true);
    let removed = 0;
    for (const v of videos) {
      try { await deleteVideo(v.videoId); removed++; forget(v.videoId); }
      catch (e) { toast('error', `${v.filename}: ${(e as ApiError).message}`); }
    }
    if (removed) toast('success', removed === 1 ? 'Video deleted.' : `${removed} videos deleted.`);
    onDone(); onClose();
  };
  return (
    <Modal title={one ? 'Delete this video?' : `Delete ${videos.length} videos?`} onClose={onClose}>
      <ul className="max-h-40 space-y-1 overflow-y-auto text-sm font-medium">{videos.map(v => <li key={v.videoId} className="truncate">{v.filename}</li>)}</ul>
      <p className="mt-4 text-sm text-muted">The video, its results, alerts and answers are removed from the system and from all reports. This cannot be undone.</p>
      <div className="mt-6 flex justify-end gap-3"><Button kind="plain" onClick={onClose} disabled={busy}>Keep</Button><Button kind="danger" loading={busy} onClick={go}>Delete</Button></div>
    </Modal>
  );
}

/** Clears old activity (administrators). The clearing itself stays in the log. */
export function ClearActivity({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const toast = useToast();
  const [days, setDays] = useState('30');
  const [busy, setBusy] = useState(false);
  const go = () => { setBusy(true); clearActivity(+days).then(r => { toast('success', `${r.removed} ${r.removed === 1 ? 'entry' : 'entries'} removed.`); onDone(); onClose(); }).catch(e => { toast('error', e.message); setBusy(false); }); };
  return (
    <Modal title="Clear activity" onClose={onClose}>
      <label className="block text-sm font-medium">Remove
        <select value={days} onChange={e => setDays(e.target.value)} className={`${INPUT} mt-1.5`}><option value="7">Entries older than 7 days</option><option value="30">Entries older than 30 days</option><option value="90">Entries older than 90 days</option><option value="0">All entries</option></select></label>
      <p className="mt-4 text-sm text-muted">This also clears the recent activity on the dashboard and on every profile. It cannot be undone, so save the log as CSV first if you may need it. The log keeps one line saying who cleared it.</p>
      <div className="mt-6 flex justify-end gap-3"><Button kind="plain" onClick={onClose} disabled={busy}>Keep</Button><Button kind="danger" loading={busy} onClick={go}>Clear</Button></div>
    </Modal>
  );
}
