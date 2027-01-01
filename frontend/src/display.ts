/** How results are drawn on the video. Personal, so it is kept in this browser and not on the server. */
export interface Display { ahead: string; dots: boolean; boxes: boolean; density: boolean; heat: number; line: number; sound: boolean; }
const KEY = 'icbps.display';
export const DEFAULT: Display = { ahead: '10', dots: true, boxes: true, density: true, heat: 55, line: 2, sound: true };

export function display(): Display {
  try { return { ...DEFAULT, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }; } catch { return DEFAULT; }
}
export const saveDisplay = (d: Display) => localStorage.setItem(KEY, JSON.stringify(d));
