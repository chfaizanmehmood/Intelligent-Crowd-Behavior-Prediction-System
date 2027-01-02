import fs from 'node:fs';
import assert from 'node:assert/strict';
import {stableForecast} from '../../frontend/src/forecastLevel.ts';

const limits = {warning_threshold: .30, danger_threshold: .60};
for (const path of process.argv.slice(2)) {
  const inputs = JSON.parse(fs.readFileSync(path, 'utf8'));
  const clips = Array.isArray(inputs) ? inputs : [inputs];
  for (const horizon of [3, 5, 10]) {
    const counts = {safe:0, advisory:0, warning:0, dangerous:0, unavailable:0};
    let oldWarnings=0, oldDanger=0, eligible=0, oldHits=0, newHits=0, visibleHits=0;
    for (const {rows, labels, horizonsS, targets} of clips) {
      const i = horizonsS.indexOf(horizon);
      assert(i >= 0);
      for (const [k, row] of rows.entries()) {
        const old = stableForecast(rows,row.timeS,i,limits,labels,true,false);
        const next = stableForecast(rows,row.timeS,i,limits,labels,true);
        assert.equal(old?.level === 2,next?.level === 2);
        oldWarnings += Number(old?.level === 1);
        oldDanger += Number(old?.level === 2);
        const label = next?.level === 2 ? 'dangerous' : next?.level === 1 ? 'warning'
          : next?.congestion && next.level === 0 ? 'advisory'
          : next?.level === 0 && !row.provisional ? 'safe' : 'unavailable';
        counts[label]++;
        if (targets?.[k]?.[i]) {
          eligible++;
          oldHits += Number(old?.level >= 1);
          newHits += Number(next?.level >= 1);
          visibleHits += Number(['advisory','warning','dangerous'].includes(label));
        }
      }
    }
    console.log(path,horizon,JSON.stringify({oldWarnings,oldDanger,...counts,...(eligible?{eligible,oldHits,newHits,visibleHits}:{})}));
  }
}

