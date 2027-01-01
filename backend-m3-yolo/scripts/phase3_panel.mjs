import fs from 'node:fs';
import {stableForecast} from '../../frontend/src/forecastLevel.ts';
import {compareForecast,profiles} from '../../frontend/src/calibration.ts';
const limits={warning_threshold:.30,danger_threshold:.60};
console.log("clip,confidence,horizon,regular,available,warning,danger,pending,comparison_signals");
for(const clip of ['MOT17-03','MOT20-02']){
  for(const phase of [1,2]){
    const info=JSON.parse(fs.readFileSync('tmp/phase'+phase+'/'+clip+'.json'));
    const {rows,labels,horizonsS}=info;
    horizonsS.forEach((seconds,h)=>{
      const regular=rows.filter(r=>r.peaks.length&&!r.provisional);
      const levels=rows.map(r=>stableForecast(rows,r.timeS,h,limits,labels)).filter(Boolean);
      const comparison=regular.map(r=>compareForecast(info,r.timeS,seconds,profiles.balanced));
      console.log([clip,phase===1?.25:.15,seconds,regular.length,levels.length,
        ...[1,2,null].map(level=>levels.filter(r=>r.level===level).length),comparison.filter(c=>c?.active).length].join(','));
    });
  }
}

