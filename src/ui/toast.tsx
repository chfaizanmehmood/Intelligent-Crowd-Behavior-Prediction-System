import { createContext, useCallback, useContext, useState, type ReactNode } from 'react';

type Kind = 'success' | 'error' | 'info';
interface Toast { id: number; kind: Kind; text: string; }
const Ctx = createContext<(kind: Kind, text: string) => void>(() => {});
export const useToast = () => useContext(Ctx);

const STYLE: Record<Kind, string> = {
  success: 'border-safe/30 bg-surface text-ink', error: 'border-danger/30 bg-surface text-ink', info: 'border-accent/30 bg-surface text-ink',
};
const DOT: Record<Kind, string> = { success: 'bg-safe', error: 'bg-danger', info: 'bg-accent' };

/** Small pop-up messages in the top-right corner (they disappear by themselves). */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const show = useCallback((kind: Kind, text: string) => {
    const id = Date.now() + Math.random();
    setItems(list => [...list, { id, kind, text }]);
    setTimeout(() => setItems(list => list.filter(t => t.id !== id)), kind === 'error' ? 6000 : 3500);
  }, []);
  return (
    <Ctx.Provider value={show}>
      {children}
      <div className="pointer-events-none fixed right-5 top-[88px] z-50 flex w-80 flex-col gap-3">
        {items.map(t => (
          <div key={t.id} className={`toast-in pointer-events-auto flex items-start gap-3 rounded-xl border px-4 py-3 text-sm shadow-lg ${STYLE[t.kind]}`}>
            <span className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${DOT[t.kind]}`} />
            <span>{t.text}</span>
          </div>
        ))}
      </div>
    </Ctx.Provider>
  );
}
