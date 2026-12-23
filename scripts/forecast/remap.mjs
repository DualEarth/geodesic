import { readFileSync, writeFileSync, openSync, closeSync, writeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export function remap(model, inputs, dir, julia) {
  const {mesh,core,geography,surfaceGeopotential} = model;
  const files = new Map(), rows = [];
  for(const file of inputs) {
    const {fields,levels,source,schema} = JSON.parse(readFileSync(file));
    if (source==='goes') continue;
    if (schema!==1 || fields.join()!=='msl,skin,air,ice,t,q,u,v,qc,cloud') throw Error('Unrecognized field layout');
    const dest=join(dir,'remap-'+files.size+'.f32');
    files.set(file,dest);
    rows.push([join(dirname(file),'fields.f32'), levels.join(','), dest].join('\t'));
  }
  if(!rows.length) return files;
  const fd=openSync(join(dir,'geometry.dat'),'w');
  try {
    for (const field of [Int32Array.of(1,mesh.nCells,mesh.nEdges,core.K), core.levels,
      mesh.latCell,mesh.lonCell,Uint8Array.from(geography.land),surfaceGeopotential,
      Int32Array.from(mesh.cellsOnEdge),mesh.latEdge,mesh.xEdge,mesh.nEdge]) {
      if (writeSync(fd,field)!==field.byteLength) throw Error('Short geometry write');
    }
  } finally {closeSync(fd);}
  writeFileSync(join(dir,'remap.tsv'),rows.join('\n'));
  const cwd=fileURLToPath(new URL('../../', import.meta.url));
  execFileSync(julia,['--startup-file=no','-e','include("ji/CloudForecast.jl"); include("ji/Initialization.jl"); Initialization.prepare(ARGS[1])',dir],{cwd,stdio:'inherit'});
  return files;
}

export function loadRemap(model, path) {
  const bytes=readFileSync(path);
  const cover=new Float64Array(model.mesh.nCells);
  let offset=0;
  for(const field of [...model.state,cover]) {
    const input=new Float32Array(bytes.buffer,bytes.byteOffset+offset,field.length);
    if (!input.every(Number.isFinite)) throw Error('Invalid remap output');
    field.set(input);
    offset+=4*field.length;
  }
  if (offset!==bytes.length) throw Error('Unexpected analysis size');
  model.seaIce.load(model.state[6],cover);
}
