import fs from 'node:fs';
import {stableForecast, forecastLevel} from '../../frontend/src/forecastLevel.ts';
const limits={warning_threshold:.30,danger_threshold:.60};
for(const name of ['MOT17-03','MOT17-04','MOT20-02','MOT20-02-walkway']){
 const path='tmp/phase1/'+name+'.json';
 const {rows,labels,horizonsS}=JSON.parse(fs.readFileSync(name==='MOT17-04' && !fs.existsSync(path)?'tmp/phase1/demo.json':path));
 console.log(name,rows.length,'regular',rows.filter(r=>r.peaks.length&&!r.provisional).length);
 for(let h=0;h<3;h++){
  const timeline=[],raw=[];
  let last=-3;
  for(const r of rows){
   const a=stableForecast(rows,r.timeS,h,limits,labels), b=forecastLevel(r.peaks,h,limits,labels);
   const v=a?a.level??-1:-2;
   if(v!==last) timeline.push([r.timeS,v]);
   last=v;
   raw.push(b?.level??-2);
  }
  console.log(horizonsS[h], 's raw changes',raw.slice(1).filter((v,i)=>raw[i]!==v).length,
              'stable changes',timeline.length-1,JSON.stringify(timeline));
 }
}
