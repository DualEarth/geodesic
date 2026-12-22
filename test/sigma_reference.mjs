import { Grid } from '../js/grid.module.js';
import { writeGrid, writeGeometry, writeBoundary } from '../scripts/forecast/sigma.mjs';
import { buildMesh } from '../js/mesh.module.js';
import { createGeography, geographyOptions, FRESH_GEOGRAPHY, readTopography, surfaceGeopotential } from '../js/geography.module.js';
import { createSigmaCore } from '../js/dynamics/sigmaCore.module.js';
import { createRK4Arrays } from '../js/dynamics/integrators.module.js';
import { createMoistPhysics } from '../js/physics/moist.module.js';
import { createSurface } from '../js/physics/surface.module.js';
import { readAnalysis, analyze } from '../scripts/forecast/analysis.mjs';
import { openSync, closeSync, writeFileSync, writeSync } from 'node:fs';
import { observed } from '../scripts/forecast/bridge.mjs';

const [path,destination] = process.argv.slice(2);
const mesh=buildMesh(new Grid(16));
const geography=createGeography(mesh,readTopography(FRESH_GEOGRAPHY.topography), geographyOptions(FRESH_GEOGRAPHY).geography);
const phi=surfaceGeopotential(mesh,geography), core=createSigmaCore(mesh,{surfaceGeopotential:phi});
const {C,K,E,V}=core.diagnostics;
const lengths=[C,C*K,E*K,C,C*K,C*K,C];
const zeros=()=>lengths.map(n=>new Float64Array(n));
const state=zeros(), out=zeros(), model={mesh,geography,core,state,surfaceGeopotential:phi,seaIce:{load(){}}};
const source=readAnalysis(path);
analyze(model,source);
const moist = createMoistPhysics(mesh,core,{stratocumulusInversion:null});
const [pi,theta,,,q,qc]=state.map(a=>a.slice());
for(let i=0;i<C;i++){
  core.diagnoseColumn(i,pi,theta,q,qc);
  moist.condenseColumn(i,pi,theta,q,qc);
}
const adjusted = openSync(destination+'.condensation','w');
try {
  for(const field of [theta,q,qc])writeSync(adjusted,field);
} finally {closeSync(adjusted);}
const sponge=writeGeometry(model,destination+'.geometry');
const spacing=mesh.dcEdge.reduce((a,b)=>a+b)/E, nu4=(spacing/Math.PI)**4/10800;
const closed=createSigmaCore(mesh,{surfaceGeopotential:phi,splitClosure:true,nu4,nu4Theta:nu4,divergenceDamping:0.03,...sponge});
const stable=state.map(a=>a.slice());
closed.diagnose(stable[0],stable[1],stable[4],stable[5]);
closed.phaseClosure(stable,0,K,300);
function writeResult(suffix,fields) {
  const f=openSync(destination+suffix,'w');
  try { for (const field of fields) if (writeSync(f,field)!==field.byteLength) throw Error('Short fixture'); }
  finally { closeSync(f); }
}
writeResult('.stable',[stable[1],stable[2],stable[4],stable[5]]);
const wet=createMoistPhysics(mesh,core,{stratocumulusInversion:null,land:geography.land,iceSheet:geography.iceSheet});
const rain=new Float64Array(C);
for(let i=0;i<C;i++) {
  core.diagnoseColumn(i,pi,theta,q,qc);
  rain[i]=wet.autoconvertColumn(i,pi,theta,q,qc,300,null,state[6][i]>0 ? 1 : 0);
}
writeResult('.wet',[theta,q,qc,rain]);
const physics=state.map(a=>a.slice());
wet.adjust(physics,0,C,300);
writeResult('.adjust',[physics[1],physics[4],physics[5],wet.rain]);
const dry=state.map(a=>a.slice());
createSurface(mesh,core).convectiveAdjustment(dry[0],dry[1],0,C,dry[4],dry[5]);
writeResult('.dry',[dry[1],dry[4],dry[5]]);
const depth=new Float64Array(C).fill(900), buoyancy=new Float64Array(C).fill(0.002);
const gate=depth.map((_,i)=>[0,0.55,0.6,0][i%4]);
const regime=depth.map((_,i)=>i%4);
const mixingTop=depth.map(h=>h+500);
writeBoundary(mesh,{surfaceT:state[3],boundaryDepth:depth,boundaryBuoyancy:buoyancy,
  mixingTop,boundaryRegime:regime,mlmGate:gate},destination+'.boundary');
const mid=core.diagnostics.sigmaMid;
const stabilityLayer=mid.reduce((a,v,i)=>Math.abs(v-0.7)<Math.abs(mid[a]-0.7)?i:a,0);
const boundary={boundaryDepth:depth.map((h,i)=>h+phi[i]/core.diagnostics.g),
  boundaryTop:mixingTop.map((h,i)=>h+phi[i]/core.diagnostics.g),boundaryRegime:regime,
  surfaceBuoyancy:buoyancy,stabilityLayer,deckGate:gate,land:geography.land,iceSheet:geography.iceSheet};
const shallow=createMoistPhysics(mesh,core,boundary);
const [p0,t0,,,v0,c0]=state.map(a=>a.slice());
for (let i=0;i<C;i++) {
  core.diagnoseColumn(i,p0,t0,v0,c0);
  shallow.condenseColumn(i,p0,t0,v0,c0);
  shallow.cumulusColumn(i,p0,t0,v0,c0,300);
  if (shallow.cumulusBaseFlux[i]>0) shallow.condenseColumn(i,p0,t0,v0,c0,true);
  rain[i]=shallow.autoconvertColumn(i,p0,t0,v0,c0,300,null,state[6][i]>0 ? 1 : 0);
}
console.log('Active shallow columns',shallow.cumulusBaseFlux.filter(a=>a>0).length);
writeResult('.shallow',[t0,v0,c0,rain]);
const deep=createMoistPhysics(mesh,core,{...boundary,cumulusMemory:0});
const coupled=state.map(a=>a.slice());
deep.adjust(coupled,0,C,300);
deep.transportMomentum(coupled[0],coupled[2],0,E,300);
console.log('Deep columns',deep.momentum.source.filter(k=>k<K).length);
writeResult('.deep',[coupled[1],coupled[2],coupled[4],coupled[5],deep.rain]);
writeResult('.deep-active',[Uint8Array.from(deep.momentum.source,k=>Number(k<K))]);
const carried=createMoistPhysics(mesh,core,boundary);
const remembered=state.map(a=>a.slice());
carried.adjust(remembered,0,C,300);
const previous=new Float64Array(C*K);
previous.set(carried.subcloudVirtual,previous.length-carried.subcloudVirtual.length);
writeResult('.memory',[carried.cumulusCover,carried.cumulusCover.map((x,i)=>x*carried.cumulusWater[i]),previous]);
for(let h=3;h<=48;h+=3){
  const mask=observed(mesh,Date.parse(source.meta.date)+3600000*h);
  if(mask)writeFileSync(destination+'.'+h+'h',mask);
}
const file=openSync(destination,'w');
function store(buffer) { if(writeSync(file,buffer)!==buffer.byteLength)throw Error('Incomplete fixture'); }
function writeState(s) { for(const n of [0,1,2,4,5])store(s[n]); }
writeGrid(model,store);
writeState(state);
core.tendency(state,out);
writeState(out);
const step=createRK4Arrays(lengths);
step(core.tendency,state,300);
writeState(state);
const start=performance.now();
for(let i=0;i<4;i++)step(core.tendency,state,300);
console.log('JS dynamics, ms/step',(performance.now()-start)/4);
closeSync(file);
