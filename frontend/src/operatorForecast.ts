// A low behaviour score does not establish that a current incident will end.
export function operatorForecast(level: number | null | undefined, current: number | null, sparse: boolean) {
  if (level === 0 && current != null && current > 0)
    return { level: null, message: 'No all-clear yet' };
  if (sparse && level === 0)
    return { level: null, message: 'Too few people detected' };
  return { level: level ?? null, message: '' };
}
