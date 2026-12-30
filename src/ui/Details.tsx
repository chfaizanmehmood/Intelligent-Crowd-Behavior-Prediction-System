import { useEffect, useState } from 'react';
import { getDetails, saveDetails } from '../api';
import { Button, Modal } from './common';
import { Field } from './form';
import { useToast } from './toast';

/** A moment as the text an <input type="datetime-local"> needs, in local time. */
export const localInput = (d: Date) => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);

export function DetailFields({ camera, setCamera, when, setWhen }: { camera: string; setCamera: (v: string) => void; when: string; setWhen: (v: string) => void }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <Field label="Camera or place" value={camera} maxLength={80} placeholder="Main gate" onChange={e => setCamera(e.target.value)} />
      <Field label="Recorded on" type="datetime-local" value={when} max={localInput(new Date())} onChange={e => setWhen(e.target.value)} hint="When the recording starts. Reports use this time." />
    </div>
  );
}

export function DetailsModal({ videoId, onClose, onSaved }: { videoId: string; onClose: () => void; onSaved: () => void }) {
  const toast = useToast();
  const [camera, setCamera] = useState('');
  const [when, setWhen] = useState('');
  const [busy, setBusy] = useState(true);
  useEffect(() => { getDetails(videoId).then(d => { setCamera(d.camera); setWhen(d.recordedAt ? localInput(new Date(d.recordedAt)) : ''); }).catch(e => toast('error', e.message)).finally(() => setBusy(false)); }, [videoId]);
  const save = async () => {
    setBusy(true);
    try { await saveDetails(videoId, camera, when ? new Date(when).toISOString() : null); toast('success', 'Details saved.'); onSaved(); onClose(); }
    catch (e) { toast('error', (e as Error).message); setBusy(false); }
  };
  return <Modal title="Video details" onClose={onClose}><DetailFields {...{ camera, setCamera, when, setWhen }} /><Button className="mt-6 w-full" loading={busy} onClick={save}>Save</Button></Modal>;
}
