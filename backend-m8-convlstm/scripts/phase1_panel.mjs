// Invoke the actual dashboard policy, restarting the history at each video.
import fs from 'node:fs';
import {stableForecast, forecastLevel} from '../../frontend/src/forecastLevel.ts';
const limits = {warning_threshold:.30, danger_threshold:.60};
const clips = JSON.parse(fs.readFileSync(0,'utf8'));
const outputs = clips.map(({rows, labels}) => rows.map(r => [0,1,2].map(h => {
  const legacy = forecastLevel(r.peaks,h,limits);
  const raw = forecastLevel(r.peaks,h,limits,labels);
  const stable = stableForecast(rows,r.timeS,h,limits,labels);
  return [legacy?.level ?? -2, raw?.level ?? -2, stable ? stable.level ?? -1 : -2];
})));
process.stdout.write(JSON.stringify(outputs));
