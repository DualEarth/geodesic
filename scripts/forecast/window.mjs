import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeFileSync, readFileSync } from 'node:fs';
import { bridge, observed } from './bridge.mjs';

const interval = 10800000;

export async function fitWindow(folder, mesh, start, end, julia) {
  if (end <= start || (end-start)%interval) throw Error('Invalid GOES window');
  await bridge(folder,false);
  const scans = [];
  for(let time=start;time<=end;time+=interval) {
    const mask=observed(mesh,time);
    if(!mask) throw Error('Missing cloud mask at '+new Date(time).toISOString());
    scans.push(mask);
  }
  writeFileSync(join(folder,'masks.f32'),Buffer.concat(scans.map(m=>Buffer.from(m.buffer))));
  const cwd=fileURLToPath(new URL('../../', import.meta.url));
  execFileSync(julia,['--startup-file=no','-e','include("ji/CloudForecast.jl"); include("ji/Assimilation.jl"); Assimilation.fit_window(ARGS[1])',folder],{cwd,stdio:'inherit'});
  return readPosterior(folder,mesh,start,end);
}

export function readPosterior(folder,mesh,start,end) {
  const masks=readFileSync(join(folder,'masks.f32'));
  const bytes=readFileSync(join(folder,'posterior.f32'));
  const count=1+(end-start)/interval;
  if (!Number.isInteger(count) || bytes.length!==4*mesh.nCells*count || masks.length!==bytes.length) throw Error('Invalid posterior length');
  const fields = new Map();
  for(let j=0;j<count;j++) {
    const obs=new Float32Array(masks.buffer,masks.byteOffset+4*mesh.nCells*j,mesh.nCells);
    const value=new Float32Array(bytes.buffer,bytes.byteOffset+4*mesh.nCells*j,mesh.nCells);
    if (!value.every(Number.isFinite)) throw Error('Nonfinite posterior');
    fields.set(start+interval*j,Float32Array.from(value,(x,i)=>obs[i]<0 ? -1 : Math.max(0,Math.min(x,1))));
  }
  return fields;
}
