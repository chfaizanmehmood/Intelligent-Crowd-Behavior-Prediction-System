import { photoUrl } from '../api';

/** Profile picture, or the initials when there is none. `version` changes after an upload so the new picture is shown. */
export function Avatar({ user, size = 36, version = 0 }: { user: { username: string; fullName: string; hasPhoto?: boolean }; size?: number; version?: number }) {
  const name = user.fullName || user.username;
  const initials = name.split(/[\s._-]+/).filter(Boolean).slice(0, 2).map(w => w[0].toUpperCase()).join('');
  const box = { width: size, height: size };
  if (user.hasPhoto) return <img src={photoUrl(user.username, version)} alt="" style={box} className="shrink-0 rounded-full object-cover" />;
  return <span style={{ ...box, fontSize: size * 0.38 }} className="grid shrink-0 place-items-center rounded-full border border-sky-400/40 bg-navy-light font-semibold text-sky-300">{initials}</span>;
}
