import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {decodeState} from '../js/stateFile.module.js';

for (const dir of process.argv.slice(2)) {
  const {restart} = JSON.parse(readFileSync(join(dir,'report.json')));
  const original = await decodeState(readFileSync(restart));
  const restored = await decodeState(readFileSync(join(dir,'analysis.bin')));
  for (const key of ['validUtc','pi','u','q','qc','theta','levels','cumulusCover','cumulusWater',
    'mlmGate','boundaryDepth','boundaryRegime','subcloudVirtual','surfaceT','mlmHeight',
    'mlmSubsidence','mixingTop','boundaryBuoyancy']) {
    assert.ok(original[key] != null,key);
    assert.deepEqual(restored[key],original[key],key+' changed on restart');
  }
  console.log('Shared restart verified',original.validUtc);
}
