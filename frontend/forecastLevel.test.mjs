import assert from 'node:assert/strict';
import { forecastLevel } from './src/forecastLevel.ts';
const limits = { warning_threshold: .3, danger_threshold: .6 };
const p = score => ({score,x:1,y:2});
const peaks = [[p(.2),p(.3),p(.4)],[p(.1),p(.1),p(.6)]];
assert.deepEqual([0,1,2].map(h => forecastLevel(peaks,h,limits).level), [0,1,2]);
assert.equal(forecastLevel(peaks,2,limits).index,1);
for(const v of [[],undefined,[[p(NaN)]],[[]]]) assert.equal(forecastLevel(v,0,limits),null);
assert.equal(forecastLevel(peaks,0),null);
console.log('Passed levels, horizons, strongest area, missing and invalid inputs');

import { stableForecast } from './src/forecastLevel.ts';
const labels = ['standstill','congestion'];
const rows = scores => scores.map((s,i)=>({timeS:i/2,peaks:s===null?[]:[[p(.98)],[p(s)]]}));
const run = (scores,at=(scores.length-1)/2) => stableForecast(rows(scores),at,0,limits,labels);
assert.equal(run([.1]).level,0);
assert.equal(run([.7,.7]).level,null);
assert.equal(run([.7,.7,.7]).level,2);
assert.equal(run([.7,.5,.7]).level,1);
assert.equal(run([.7,.7,.7,.1,.1]).level,2);
assert.equal(run([.7,.7,.7,...Array(12).fill(.5)]).level,2);
assert.equal(run([.7,.7,.7,...Array(10).fill(.1)]).level,2);
assert.equal(run([.7,.7,.7,...Array(11).fill(.1)]).level,0);
assert.equal(run([.7,.7,.7,null]),null);
assert.equal(run([.7,.7,.7,null,.7]).level,null);
assert.equal(run([.7,.7,.7],2.1),null);
assert.deepEqual(run([.1,.7,.7,.7],0),run([.1]));
assert.equal(stableForecast([...rows([.7,.7,.7]),{...rows([.1])[0],timeS:4}],4,0,limits,labels).level,0);
console.log('Passed standstill, escalation, sustained release, hysteresis, missing data, gaps and seek tests');

const sharedLabels = ['congestion','opposing flow','standstill','density build-up'];
const sharedRow = (timeS, otherX, otherScore) => ({
  timeS, peaks: [[{score:.95,x:1,y:0}], [{score:otherScore,x:otherX,y:0}],
                 [{score:.99,x:1,y:0}], [{score:.1,x:1,y:0}]]
});
for (const [x,s,expected] of [[1,.2,0],[8,.8,1],[2,.8,2]]) {
  const trace = [0,.5,1].map(t => sharedRow(t,x,s));
  const result = stableForecast(trace,1,0,limits,sharedLabels,true);
  assert.equal(result.level,expected);
  assert.equal(result.congestion,true);
  assert.equal(result.level === 2, stableForecast(trace,1,0,limits,sharedLabels,true,false).level === 2);
}
console.log('Passed isolated congestion and overlapping risk evidence checks');
