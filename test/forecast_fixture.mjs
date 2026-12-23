import { join } from 'node:path';
import { closeSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { decodeState } from '../js/stateFile.module.js';
import { stateGrid } from '../js/stateGrid.module.js';
import { createGeography, geographyOptions, savedGeography, readTopography, surfaceGeopotential } from '../js/geography.module.js';
import { createSigmaCore } from '../js/dynamics/sigmaCore.module.js';
import { writeGrid, writeGeometry, writeBoundary, writeMemory } from '../scripts/forecast/sigma.mjs';
import { observed } from '../scripts/forecast/bridge.mjs';

const inputsOnly = process.argv.includes('--inputs-only');
for (const folder of process.argv.slice(2).filter(x => x !== '--inputs-only')) {
  const saved = await decodeState(readFileSync(join(folder,'analysis.bin')));
  const {mesh} = stateGrid(saved,null);
  const options = savedGeography(saved);
  const geography = createGeography(mesh,readTopography(options.topography),geographyOptions(options).geography);
  const phi = surfaceGeopotential(mesh,geography);
  const core = createSigmaCore(mesh,{levels:saved.levels,surfaceGeopotential:phi});
  const model = {mesh,core,geography,surfaceGeopotential:phi,state:{6:saved.ice},seaIce:{concentration:saved.concentration}};
  const file = openSync(join(folder,'sigma.dat'),'w');
  try {
    const store = a => { if (writeSync(file,a)!==a.byteLength) throw Error('Short write'); };
    writeGrid(model,store);
    for(const field of ['pi','theta','u','q','qc']) store(Float64Array.from(saved[field]));
  } finally { closeSync(file); }
  writeGeometry(model,join(folder,'sigma.geometry'));
  writeMemory(mesh,saved,join(folder,'sigma.memory'));
  writeBoundary(mesh,saved,join(folder,'sigma.boundary'));
  if (inputsOnly) continue;
  const valid = Date.parse(saved.validUtc);
  const leads = [];
  for(let h=0;h<=48;h+=3) {
    const mask = observed(mesh,valid+h*3600000);
    if (mask) {
      writeFileSync(join(folder,'truth-'+h+'.f32'),mask);
      leads.push(h);
    }
  }
  console.log(folder, saved.validUtc, leads);
}
