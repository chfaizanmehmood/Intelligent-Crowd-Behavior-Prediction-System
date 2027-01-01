import assert from 'node:assert/strict';
import {operatorForecast as show} from './src/operatorForecast.ts';
assert.equal(show(0,2,false).level,null);
assert.equal(show(0,0,true).level,null);
assert.equal(show(0,0,false).level,0);
assert.equal(show(2,0,true).level,2);
assert.equal(show(undefined,0,false).level,null);
console.log('Passed sparse, current danger, normal, warning preservation and missing-data cases');

