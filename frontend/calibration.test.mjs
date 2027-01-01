import assert from 'node:assert/strict';
import {compareForecast,profiles} from './src/calibration.ts';

const labels=['standstill','density build-up','opposing flow','congestion'];
const row=(timeS,score)=>({timeS,maxCount:6,peaks:[.99,0,0,score].map(score=>[0,1,2].map(()=>({score})))});
const data={model:'large_8s_real_corridor',historyS:8,minimumPeople:5,labels,horizonsS:[10,3,5],
 rows:[row(8,.4),row(8.5,.4),row(9,0),row(9.5,0),row(10,0)]};
const get=(at,s,d=data)=>compareForecast(d,at,s,profiles.balanced);
assert.equal(get(8,10).pending,true);
assert.equal(get(8.5,10).active,true);
assert.equal(get(8.5,3).active,false);
assert.equal(get(9.5,10).active,true);
assert.equal(get(10,10).active,false);
assert.equal(get(12,10),null);
assert.equal(get(8,10,{...data,model:'other'}),null);
assert.equal(get(8,10,{...data,rows:[{...row(8,1),provisional:true}]}),null);
assert.equal(get(8,10,{...data,rows:[row(8,NaN)]}),null);
assert.equal(get(8,10,{...data,rows:[row(8,0)]}).active,false);
console.log('Passed calibrated thresholds, missing data, model guard, standstill and smoothing checks');

