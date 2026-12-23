import assert from 'node:assert/strict';
import { Grid } from '../js/grid.module.js';
import { buildMesh } from '../js/mesh.module.js';
import { createGeography, geographyOptions, FRESH_GEOGRAPHY, readTopography, surfaceGeopotential } from '../js/geography.module.js';
import { createSigmaCore } from '../js/dynamics/sigmaCore.module.js';
import { readAnalysis, analyze } from '../scripts/forecast/analysis.mjs';
import { loadRemap, remap } from '../scripts/forecast/remap.mjs';
import { mkdirSync } from 'node:fs';

const [, , julia, out, ...inputs] = process.argv;
assert.ok(inputs.length);
mkdirSync(out,{recursive:true});
const mesh=buildMesh(new Grid(16));
const geography=createGeography(mesh,readTopography(FRESH_GEOGRAPHY.topography), geographyOptions(FRESH_GEOGRAPHY).geography);
const phi=surfaceGeopotential(mesh,geography), core=createSigmaCore(mesh,{surfaceGeopotential:phi});
const {C,K,E}=core.diagnostics;
const state=[C,C*K,E*K,C,C*K,C*K,C].map(size=>new Float64Array(size));
const concentration = new Float64Array(C);
const model={mesh,geography,core,state,surfaceGeopotential:phi,seaIce:{load(ice,values){concentration.set(values);}}};
const mapped=remap(model,inputs,out,julia);
for(const file of inputs){
  const input=readAnalysis(file);
  analyze(model,input);
  const fields=[...state,concentration], reference=fields.map(x=>Float32Array.from(x));
  loadRemap(model,mapped.get(file));
  for(const [k,view] of fields.entries()){
    let worst=0;
    for(let j=0;j<view.length;j++) worst=Math.max(worst,Math.abs(view[j]-reference[k][j]));
    console.log(input.meta.source,['pi','theta','u','surfaceT','q','qc','ice','cover'][k],worst);
    assert.ok(worst<=[0.01,0.001,0.0001,0.0001,1e-7,1e-8,1e-6,1e-6][k]);
  }
}
