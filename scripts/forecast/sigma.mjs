import { writeSync, openSync, closeSync, writeFileSync, readFileSync, copyFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { spongeGeometry, spongeRates, spongeSigmaFor, lidFrictionRates, lidFrictionFor, SPONGE } from '../../js/dynamics/sponge.module.js';
import { sigmaGridName } from '../../js/dynamics/sigmaCore.module.js';

export function writeGeometry(model,path) {
  const {mesh,core,geography} = model;
  const geo = spongeGeometry(mesh);
  const name = sigmaGridName(core.levels);
  const rates = spongeRates(core.diagnostics.sigmaMid,spongeSigmaFor(name),SPONGE.days);
  const friction = lidFrictionRates(core.levels,lidFrictionFor(name));
  const file = openSync(path,'w');
  try {
    const fields = [Int32Array.of(geo.bands), ...[geo.order,geo.bandStart,geo.edgeBand].map(a => Int32Array.from(a,x=>x+1)),
      geo.eastWeight,geo.northWeight,geo.edgeShare,geo.edgeEast,geo.edgeNorth,rates,friction,
      Int32Array.from(geography.land,(x,i)=>x && !geography.iceSheet?.[i] ? 1 : 0),
      Float64Array.from(model.state[6],(h,i)=>h>0 ? model.seaIce?.concentration?.[i] || 1 : 0)];
    for (const data of fields) if (writeSync(file,data)!==data.byteLength) throw Error('Short geometry write');
  } finally {closeSync(file);}
  return {spongeRates:rates,spongeMeanRates:friction};
}

export function writeBoundary(mesh,saved,path) {
  const file=openSync(path,'w');
  try {
    const missing=new Float64Array(mesh.nCells);
    for (const values of [mesh.nEdge,saved.surfaceT,saved.boundaryDepth ?? missing,
      saved.boundaryBuoyancy ?? missing,saved.mixingTop ?? missing,
      saved.boundaryRegime ?? missing,saved.mlmGate ?? missing]) {
      if (values!==mesh.nEdge && values.length!==mesh.nCells) throw Error('Wrong boundary size');
      const a=Float64Array.from(values);
      if (!a.every(Number.isFinite) || writeSync(file,a)!==a.byteLength) throw Error('Invalid boundary fields');
    }
  } finally {closeSync(file);}
}

export function writeMemory(mesh,fields,path) {
  const file=openSync(path,'w');
  try {
    for(const name of ['cumulusCover','cumulusWater','subcloudVirtual']) {
      const data=Float64Array.from(fields[name] ?? []);
      const count=data.length/mesh.nCells;
      if (!Number.isInteger(count) || !data.every(Number.isFinite)) throw Error('Invalid '+name);
      if (writeSync(file,Int32Array.of(count))!==4 || writeSync(file,data)!==data.byteLength) throw Error('Short memory write');
    }
  } finally {closeSync(file);}
}

export function writeGrid(model, store) {
  const { mesh, core, surfaceGeopotential:phi } = model;
  const { C,E,V,K }=core.diagnostics;
  store(Int32Array.of(C,E,V,K));
  for(const name of ['cellsOnEdge','edgesOnCell','edgeSignOnCell','nEdgesOnCell','verticesOnEdge','cellsOnVertex','edgesOnVertex','edgeSignOnVertex','nEdgesOnEdge','edgesOnEdge']){
    const base = name.startsWith('nEdges') || name.includes('Sign') ? 0 : 1;
    store(Int32Array.from(mesh[name],v=>v+base));
  }
  for(const field of [core.levels,phi,mesh.areaCell,mesh.dcEdge,mesh.dvEdge,mesh.fVertex,mesh.areaTriangle,mesh.kiteAreasOnVertex,mesh.weightsOnEdge])store(Float64Array.from(field));
}

export function prepareAtmosphere(model, masks, directory, gpu, saved) {
  if (!masks.length || (!gpu && masks.length!==1) || masks.some(m =>
    !(m instanceof Float32Array) || m.length!==model.mesh.nCells ||
    !m.every(v=>v===-1 || (v>=0 && v<=1)) || !m.some(v=>v>=0))) throw Error('Invalid atmospheric masks');
  const file = openSync(join(directory,'atmosphere.dat'),'w');
  try {
    const put = data => {
      if (writeSync(file,data)!==data.byteLength) throw Error('Short atmosphere write');
    };
    writeGrid(model,put);
    for(const i of [0,1,2,4,5]) put(model.state[i]);
  } finally { closeSync(file); }
  writeFileSync(join(directory,'observed.f32'),Buffer.concat(masks.map(m =>
    Buffer.from(m.buffer,m.byteOffset,m.byteLength))));
  const inputs = ['atmosphere.dat','observed.f32','operator.txt'];
  if (gpu) {
    writeGeometry(model,join(directory,'sigma.geometry'));
    writeBoundary(model.mesh,saved,join(directory,'sigma.boundary'));
    writeMemory(model.mesh,saved,join(directory,'sigma.memory'));
    inputs.push('sigma.geometry','sigma.boundary','sigma.memory');
  }
  writeFileSync(join(directory,'operator.txt'),gpu ? 'cuda-deep-memory-centered-v3' : 'cpu-transport-v1');
  return inputs;
}

export function operatorId(method='opacity') {
  if (!['opacity','random','adjacent'].includes(method)) throw Error('Unknown cloud operator');
  return method === 'opacity' ? 'cuda-deep-memory-centered-v3' : 'cuda-deep-memory-centered-v4-'+method;
}

export function correctAtmosphere(model, masks, directory, julia, project, reuse, gpu=false, saved, method='opacity') {
  const inputs = prepareAtmosphere(model,masks,directory,gpu,saved);
  if (gpu) writeFileSync(join(directory,'operator.txt'),operatorId(method));
  else if (method !== 'opacity') throw Error('Layer operators require CUDA');
  const cwd=fileURLToPath(new URL('../../', import.meta.url));
  if (reuse) {
    for (const name of inputs) {
      if (!readFileSync(join(reuse,name)).equals(readFileSync(join(directory,name)))) {
        throw Error('Cannot reuse a correction for a different '+name);
      }
    }
    for (const name of ['adjusted.f64','atmospheric.csv']) copyFileSync(join(reuse,name),join(directory,name));
    if (existsSync(join(reuse,'atmospheric_scans.csv'))) copyFileSync(join(reuse,'atmospheric_scans.csv'),join(directory,'atmospheric_scans.csv'));
  } else {
    execFileSync(julia,['--startup-file=no','--project='+project,'scripts/forecast/atmospheric.jl',directory,...(gpu ? ['--gpu','--cloud='+method] : [])],{cwd,stdio:'inherit'});
  }
  return readCorrection(model,directory);
}

export function readCorrection(model,directory) {
  const data = readFileSync(join(directory,'adjusted.f64'));
  const adjusted = {};
  let offset=0;
  for(const [i,name] of [[1,'theta'],[4,'q'],[5,'qc']]){
    const field=model.state[i];
    const next=new Float64Array(data.buffer,data.byteOffset+offset,field.length);
    if(!next.every(Number.isFinite)) throw Error('Nonfinite corrected atmosphere');
    adjusted[name]=next;
    offset+=8*field.length;
  }
  if(offset!==data.byteLength) throw Error('Wrong size of corrected atmosphere');
  return adjusted;
}

// A step accepted by the Julia surrogate can degrade the full physics.
// Require improvement against the same pixels before and after the mask update.
export function chooseReplay(trials) {
  const control = trials.find(t => t.scale === 0);
  if (!control || !Number.isFinite(control.before + control.after)) throw Error('Missing control replay');
  return trials.reduce((best,t) =>
    t.before < control.before && t.after < best.after ? t : best,control);
}
