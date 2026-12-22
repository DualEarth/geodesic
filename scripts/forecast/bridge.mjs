// Export a native C-grid checkpoint for the Julia cloud forecast. The forecast
// file contains no observations after its start. Targets are written separately.
import { readFileSync, writeFileSync, existsSync, readdirSync, openSync, closeSync, writeSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { decodeState } from '../../js/stateFile.module.js';
import { stateGrid } from '../../js/stateGrid.module.js';
import { coarseMask, readAnalysis } from './analysis.mjs';

const root = 'D:/hydrosphere/webgcm/analyses';
const hour = 3600000;
const stamp = t => new Date(t).toISOString().replace(/[-T:]/g, '').slice(0,10);
const stampTime = s => Date.UTC(+s.slice(0,4), +s.slice(4,6)-1, +s.slice(6,8), +s.slice(8,10));
export function observed(mesh, time) {
  const dir = join(root,stamp(time));
  if (!existsSync(dir)) return null;
  for (const source of ['goes','gfs','era5']) {
    const file = join(dir,source+'-g19-g18','analysis.json');
    if (!existsSync(file)) continue;
    const {meta, data} = readAnalysis(file);
    if (Date.parse(meta.date) !== time || !meta.observations.length) throw Error('Wrong satellite time');
    return coarseMask(mesh,data.cloud);
  }
  return null;
}

export async function bridge(dir, verify) {
  const state = await decodeState(readFileSync(join(dir,'analysis.bin')));
  const {mesh} = stateGrid(state,null);
  const {nCells:C,nEdges:E,areaCell,edgesOnCell,edgeSignOnCell,nEdgesOnCell,cellsOnEdge,dvEdge} = mesh;
  const t = Date.parse(state.validUtc);
  if (verify) {
    for(let h=3;h<=48;h+=3) {
      const truth=observed(mesh,t+h*hour);
      if (truth) writeFileSync(join(dir,'verify-'+h+'.f32'),truth);
    }
    if (existsSync(join(dir,'initial.dat'))) return;
  }
  const mask = observed(mesh, t);
  if (!mask) throw Error('No GOES analysis at '+stamp(t));
  if (!existsSync(join(dir,'goes.f32'))) writeFileSync(join(dir,'goes.f32'),mask);
  const earlier = readdirSync(root).filter(x=>/^\d{10}$/.test(x)).map(stampTime)
    .filter(x=> x < t && x >= t-7*24*hour).sort((a,b)=>b-a);
  const sum = new Float64Array(C).fill(2*0.65), count = new Float64Array(C).fill(2);
  const history = [];
  for (const date of earlier) {
    const previous = observed(mesh,date);
    if (!previous) continue;
    history.push(stamp(date));
    for (let i=0;i<C;i++) if (previous[i]>=0) { sum[i]+=previous[i]; count[i]++; }
  }
  const neighbor = new Int32Array(6*C), edge = new Int32Array(6*C), factor = new Float32Array(6*C);
  for (let i=0;i<C;i++) for(let k=0;k<6;k++) {
    const j = i*6+k;
    if (k>=nEdgesOnCell[i]) { neighbor[j]=i+1; edge[j]=1; continue; }
    const e = edgesOnCell[j];
    neighbor[j] = 1 + cellsOnEdge[2*e + (cellsOnEdge[2*e] === i ? 1 : 0)];
    edge[j] = 1 + e;
    factor[j] = -edgeSignOnCell[j]*dvEdge[e]/areaCell[i];
  }
  const f = openSync(join(dir,'initial.dat'),'w');
  try {
    for (const a of [Int32Array.of(1,C,E,state.K), neighbor, edge, factor, areaCell,
        state.levels, state.pi, state.theta, state.q, state.qc, state.u, mask, sum.map((x,i)=>x/count[i])]) {
      const bytes = a instanceof Int32Array ? a : Float32Array.from(a);
      if (!bytes.every(Number.isFinite)) throw Error('Nonfinite forecast input');
      if (writeSync(f,bytes)!==bytes.byteLength) throw Error('Short write');
    }
  } finally {closeSync(f);}
  writeFileSync(join(dir,'history.json'),JSON.stringify({initial:stamp(t),history},null,2));
}
if (process.argv[1] && resolve(process.argv[1]) === (await import('node:url')).fileURLToPath(import.meta.url)) {
  for(const arg of process.argv.slice(2).filter(x=>x!=='--verify')) await bridge(resolve(arg),process.argv.includes('--verify'));
}
