import fs from 'node:fs';
import {stableForecast} from '../../frontend/src/forecastLevel.ts';

for (const path of process.argv.slice(2)) {
  const d=JSON.parse(fs.readFileSync(path,'utf8'));
  const counts=[0,1,2,null];
  for (const seconds of [0,3,5,10]) {
    const index=d.horizonsS.indexOf(seconds);
    if (index < 0) continue;
    const levels=d.rows.map(row => {
      const state=stableForecast(d.rows,row.timeS,index,{warning_threshold:.3,danger_threshold:.6},d.labels,true);
      return row.provisional && state?.level===0 ? null : state?.level ?? null;
    });
    console.log(path,seconds,'Safe/Warning/Dangerous/Unavailable',counts.map(level => levels.filter(v=>v===level).length));
  }
}

