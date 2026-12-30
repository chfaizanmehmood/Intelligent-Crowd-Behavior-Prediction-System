import { Eye, EyeOff } from 'lucide-react';
import { useState, type InputHTMLAttributes } from 'react';

export const INPUT = 'block w-full rounded-xl border border-line bg-page/60 px-3.5 py-2.5 text-[15px] text-ink outline-none transition focus:border-accent focus:bg-surface focus:ring-4 focus:ring-accent/10 disabled:opacity-60';

export function Field({ label, hint, className = '', ...input }: { label: string; hint?: string } & InputHTMLAttributes<HTMLInputElement>) {
  const [shown, setShown] = useState(false);
  const secret = input.type === 'password';
  return (
    <label className={`block text-sm font-medium text-ink ${className}`}>{label}
      <span className="relative mt-1.5 block">
        <input {...input} type={secret && shown ? 'text' : input.type} className={`${INPUT} ${secret ? 'pr-11' : ''}`} />
        {secret && <button type="button" onClick={() => setShown(s => !s)} aria-label={shown ? 'Hide password' : 'Show password'} className="absolute right-1 top-1/2 grid h-9 w-9 -translate-y-1/2 place-items-center rounded-lg text-muted hover:text-ink">{shown ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}</button>}
      </span>
      {hint && <span className="mt-1 block text-xs font-normal text-muted">{hint}</span>}
    </label>
  );
}

export function Choice<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  const at = options.findIndex(o => o.value === value);
  return (
    <div role="radiogroup" aria-label={label} className="relative grid rounded-xl bg-line/60 p-1" style={{ gridTemplateColumns: `repeat(${options.length}, 1fr)` }}>
      <span aria-hidden className="absolute bottom-1 left-1 top-1 rounded-lg bg-surface shadow transition-transform duration-200" style={{ width: `calc((100% - 8px) / ${options.length})`, transform: `translateX(${at * 100}%)` }} />
      {options.map(o => <button key={o.value} type="button" role="radio" aria-checked={o.value === value} onClick={() => onChange(o.value)} className={`relative whitespace-nowrap px-3 py-2 text-sm font-semibold ${o.value === value ? 'text-accent' : 'text-muted hover:text-ink'}`}>{o.label}</button>)}
    </div>
  );
}
