import { copyFileSync, mkdirSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { Grid } from '../../js/grid.module.js';
import { createGpuModel } from '../../js/gpu/model.gpu.js';
import { getDevice } from '../../js/gpu/device.module.js';
import { withCadence } from '../../js/cadence.module.js';
import { readTopography, geographyOptions, geographyHeader, FRESH_GEOGRAPHY } from '../../js/geography.module.js';
import { decodeState, encodeState } from '../../js/stateFile.module.js';
import { gridHeader } from '../../js/stateGrid.module.js';
import { analyze, coarseMask, nudgeCloud, modelTime, readAnalysis } from './analysis.mjs';
import { remap, loadRemap } from './remap.mjs';
import { fitWindow, readPosterior } from './window.mjs';
import { correctAtmosphere, chooseReplay, prepareAtmosphere, readCorrection, operatorId } from './sigma.mjs';

globalThis.self = {};
const { placeSaved, snapshotArrays } = await import('../../js/model.worker.js');

const hour = 3600000;
function atomic(path, bytes) {
  writeFileSync(path + '.part', bytes);
  renameSync(path + '.part', path);
}

async function save(model, N, time, path) {
  const { arrays, land } = await snapshotArrays(model);
  const unpack = obj => Object.fromEntries(Object.entries(obj).map(([k,v]) => [k, new Float64Array(v)]));
  const state = { ...unpack(arrays), land: unpack(land), N, K: model.core.K,
    ...gridHeader(model.mesh), ...geographyHeader(FRESH_GEOGRAPHY), terrain: true,
    time: model.time, day: model.time / 86400, validUtc: new Date(time).toISOString(),
    forecastVersion: 1, globalUtc:model.globalUtc, options: { ocean: false, ice: { slabHeatCapacity: 1e12 } } };
  for (const group of [state, state.land]) {
    for (const [key, v] of Object.entries(group)) {
      if (ArrayBuffer.isView(v) && !v.every(Number.isFinite)) throw Error('Nonfinite checkpoint ' + key);
    }
  }
  atomic(path, encodeState(state));
}

async function main() {
  const config=JSON.parse(readFileSync(process.argv[2]));
  const jobs=Array.isArray(config) ? config : [config];
  const N=jobs[0].N;
  if (![16,32,64,128].includes(N) || jobs.some(j=>j.N!==N || (jobs.length>1 && !j.restart))) {
    throw Error('Batch jobs need same-grid restart states');
  }
  const t0 = performance.now();
  const { device, adapter } = await getDevice();
  let failure;
  device.addEventListener('uncapturederror', e => { failure = e.error.message; });
  device.lost.then(info => { failure = info.message || 'Device lost'; });
  console.log('GPU', adapter.info.vendor, adapter.info.architecture, adapter.info.description);
  if (adapter.info.isFallbackAdapter) throw Error('Software GPU refused');
  const dt = 21600 / N;
  const { geography, land } = geographyOptions(FRESH_GEOGRAPHY);
  const model = await createGpuModel(new Grid(N), { topography: readTopography(FRESH_GEOGRAPHY.topography),
    geography, land, ...withCadence({ocean:false}, dt, N), ice:{slabHeatCapacity: 1e12} });
  const {mesh, state} = model;
  await model.settle();
  if (failure) throw Error(failure);
  console.log('Ready', N, mesh.nCells, 'cells', model.core.K, 'levels', Math.round(performance.now()-t0), 'ms');
  for (const job of jobs) {
    await runJob(job, model, dt, () => { if (failure) throw Error(failure); });
  }
}

async function runJob(job,model,dt,checkDevice) {
  const { N, analyses, restart, hours, out, gain = 0.35, weight = 0.9, julia, windowStart, atmospheric, reuse, cudaAdjoint, captureHours, atmosphericHours=3, prepared } = job;
  if (!(weight >= 0 && weight <= 1)) throw Error('Analysis weight outside [0,1]');
  if (![16,32,64,128].includes(N) || !Number.isInteger(hours) || hours < 0 || hours % 3) throw Error('Invalid grid or duration');
  mkdirSync(out, {recursive: true});
  if (![3,6,12,24].includes(atmosphericHours) || (atmosphericHours>3 && !cudaAdjoint)) {
    throw Error('Long atmospheric windows require CUDA and 6, 12 or 24 hours');
  }
  const t0=performance.now();
  const {mesh,state}=model;
  let time = null;
  const report = { N, dt, levels:model.core.K, cells:mesh.nCells, gain, weight, restart, cycles:[], frames:[] };
  const mapped = julia ? remap(model, analyses, out, julia) : null;
  report.initialization = julia ? 'Julia' : 'JS';
  const status = () => atomic(join(out, 'report.json'), JSON.stringify(report, null, 2));
  if (restart) {
    const saved = await decodeState(readFileSync(restart));
    if (saved.N !== N || saved.K !== model.core.K || saved.forecastVersion !== 1 || saved.grid.relax !== mesh.relax || !Number.isFinite(Date.parse(saved.validUtc))) throw Error('Incompatible checkpoint');
    await placeSaved(model, saved, N, dt);
    model.globalUtc = saved.globalUtc;
    time = Date.parse(saved.validUtc);
    console.log('Restored', saved.validUtc);
  }
  async function advance(duration) {
    if (duration < 0 || duration > 24 || duration % 3) throw Error('Expected chronological updates no more than 24 hours apart');
    let steps = duration * 3600 / dt;
    while (steps > 0) {
      const count = Math.min(8, steps);
      await model.stepBatch(count, dt);
      checkDevice();
      steps -= count;
    }
    time += duration * hour;
  }
  let posterior;
  function targets(files) {
    return files.map((path,i) => {
      const {meta,data} = readAnalysis(path);
      if (meta.source!=='goes' || Date.parse(meta.date)!==time+3*(i+1)*hour) {
        throw Error('Expected consecutive three-hour GOES inputs');
      }
      return coarseMask(mesh,data.cloud);
    });
  }
  // Store nested backgrounds for the comparative experiment before any
  // atmospheric correction. Each subsequent mask is used at its valid time.
  async function capture(files) {
    const length = 3*files.length;
    if (!captureHours?.includes(length)) return;
    const folder=join(out,'starts',String(length));
    mkdirSync(folder,{recursive:true});
    const base=join(folder,'background.bin');
    await save(model,N,time,base);
    const saved=await decodeState(readFileSync(base));
    prepareAtmosphere(model,targets(files),folder,true,saved);
  }
  async function replayAtmosphere(files) {
    const folder = join(out,'window');
    const method = job.cloudOperator ?? 'opacity';
    mkdirSync(folder,{recursive:true});
    const base = join(folder,'background.bin');
    const start = time;
    const masks = targets(files);
    let corrected;
    if (prepared) {
      // A batch comparison resumes the exact checkpoint whose CUDA solve
      // was recorded, including the pre-serialization Float64 fields.
      const dir = join(prepared,'starts',String(atmosphericHours));
      if (readFileSync(join(dir,'operator.txt'),'utf8').trim() !== operatorId(method) ||
          restart !== join(dir,'background.bin') ||
          !readFileSync(join(dir,'observed.f32')).equals(Buffer.concat(masks.map(m=>Buffer.from(m.buffer))))) {
        throw Error('Different benchmark background or masks');
      }
      for (const name of ['background.bin','atmosphere.dat','observed.f32','operator.txt',
                          'sigma.geometry','sigma.memory','sigma.boundary','adjusted.f64',
                          'atmospheric.csv','atmospheric_scans.csv']) {
        copyFileSync(join(dir,name),join(folder,name));
      }
      corrected = readCorrection(model,folder);
    } else {
      await save(model,N,start,base);
    }
    const saved = await decodeState(readFileSync(base));
    if (!prepared) corrected = correctAtmosphere(model,masks,folder,julia,atmospheric,reuse,cudaAdjoint,saved,method);
    report.window.cloudOperator = method;
    report.window.adjoint = cudaAdjoint ? 'CUDA moist with cumulus memory' : 'CPU transport';
    async function restore(scale) {
      const initial = {...saved};
      for (const [key,field] of Object.entries(corrected)) {
        initial[key] = saved[key].map((x,i) => x + scale * (field[i] - x));
      }
      await placeSaved(model,initial,N,dt);
      time = start;
    }
    const trials = [];
    for (const scale of [0,1,0.5,0.25,0.125]) {
      await restore(scale);
      const scans = [];
      for (const [index,mask] of masks.entries()) {
        await advance(3);
        await model.sync();
        model.time = modelTime(new Date(time).toISOString());
        const before = nudgeCloud(model,mask,0).maeBefore;
        nudgeCloud(model,posterior.get(time),gain);
        const after = nudgeCloud(model,mask,0).maeAfter;
        scans.push({utc:new Date(time).toISOString(),before,after});
        if (index < masks.length-1) {
          const ground = await model.land.serialize();
          model.load({ocean:false});
          model.land.load(ground,state[6],model.time,state[3]);
          await model.settle();
          checkDevice();
        }
      }
      // Preserve the original latest-image acceptance criterion. The
      // atmospheric objective upstream uses every scan in this window.
      const {before,after} = scans.at(-1);
      trials.push({scale,before,after,scans});
    }
    const selected = chooseReplay(trials);
    console.log('Full GPU replay',atmosphericHours,'hours selected',selected.scale);
    report.window.replay = {trials,selected};
    report.window.atmosphericHours = atmosphericHours;
    report.window.atmosphericImages = masks.length;
    report.window.atmosphericStart = new Date(start).toISOString();
    // Re-enter the normal update loop, preserving every intermediate nudge,
    // model clock, diagnostic and restart rather than skipping to the end.
    await restore(selected.scale);
  }
  async function smooth() {
    if (prepared || !windowStart || time !== Date.parse(windowStart)) return;
    const folder=join(out,'window');
    mkdirSync(folder,{recursive:true});
    await save(model,N,time,join(folder,'analysis.bin'));
    const end=Date.parse(JSON.parse(readFileSync(analyses.at(-1))).date);
    posterior=await fitWindow(folder,mesh,time,end,julia);
    const ground=await model.land.serialize();
    nudgeCloud(model,posterior.get(time),gain);
    model.load({ocean:false});
    model.land.load(ground,state[6],model.time,state[3]);
    await model.settle();
    report.window={start:windowStart,end:new Date(end).toISOString(),images:posterior.size};
  }
  if (prepared) {
    const start=Date.parse(windowStart);
    const end=time+atmosphericHours*hour;
    if (!restart || !cudaAdjoint || analyses.length*3!==atmosphericHours) {
      throw Error('Invalid prepared atmospheric job');
    }
    targets(analyses);
    posterior=readPosterior(join(prepared,'window'),mesh,start,end);
    report.window={start:windowStart,end:new Date(end).toISOString(),images:posterior.size};
  }
  if (restart && analyses.length && Date.parse(JSON.parse(readFileSync(analyses[0])).date) > time) await smooth();
  for (const [index,file] of analyses.entries()) {
    const input = readAnalysis(file);
    const t = Date.parse(input.meta.date);
    if (atmospheric && index === analyses.length-atmosphericHours/3) {
      if (!posterior || t-time !== 3*hour) throw Error('Incomplete atmospheric window');
      await replayAtmosphere(analyses.slice(index));
    }
    let ground;
    if (time !== null) {
      await advance((t - time) / hour);
      const diag = await model.diagnostics();
      if (!(diag.piMin > 20000 && diag.piMax < 120000 && diag.maxWind < 300)) throw Error('Unstable background at ' + input.meta.date);
      await model.sync();
      ground = await model.land.serialize();
    }
    model.time = modelTime(input.meta.date);
    time = t;
    const mask = coarseMask(mesh, input.data.cloud);
    const background = ground ? nudgeCloud(model, mask, 0) : null;
    if (input.meta.source !== 'goes') {
      model.globalUtc = new Date(time).toISOString();
      const previous = ground && weight < 1 ? [0,1,2,4,5].map(i => [state[i], state[i].slice()]) : [];
      if (mapped) loadRemap(model, mapped.get(file));
      else analyze(model, input);
      for (const [field, old] of previous) {
        for (let j=0; j<field.length; j++) field[j] = weight*field[j] + (1-weight)*old[j];
      }
    }
    else if (!ground) throw Error('GOES needs a background state');
    const adjustment = posterior && nudgeCloud(model, posterior.get(time), gain);
    const comparison = nudgeCloud(model, mask, posterior ? 0 : gain);
    if (posterior) {
      comparison.changed = adjustment.changed;
      comparison.maeBefore = background.maeBefore;
      comparison.agreementBefore = background.agreementBefore;
    }
    if (input.meta.observations.length && !comparison) throw Error('No usable observations');
    model.load({ocean:false});
    if (ground) model.land.load(ground, state[6], model.time, state[3]);
    else model.land.initialize(model.time);
    await model.settle();
    checkDevice();
    report.cycles.push({file, ...input.meta, background, comparison});
    console.log(input.meta.date, input.meta.source, 'cloud MAE', comparison?.maeBefore, 'to', comparison?.maeAfter);
    if (file === analyses.at(-1)) atomic(join(out, 'goes.f32'), mask);
    await save(model, N, time, join(out,'analysis.bin'));
    if (posterior && time%(6*hour) === 0 && file!==analyses.at(-1)) {
      const stamp=new Date(time).toISOString().replace(/[-T:]/g,'').slice(0,10);
      atomic(join(out,'cycle-'+stamp+'.bin'),readFileSync(join(out,'analysis.bin')));
    }
    await smooth();
    if (captureHours && posterior) await capture(analyses.slice(index+1));
    status();
  }
  if (atmospheric && !report.window?.replay) throw Error('Atmospheric solve was not reached');
  if (windowStart && !posterior) throw Error('Assimilation start was not reached');
  if (posterior) atomic(join(out,'smoothed.f32'),posterior.get(time));
  if (!Number.isFinite(time)) throw Error('Missing start');
  if (!analyses.length) await save(model, N, time, join(out,'analysis.bin'));
  report.start = new Date(time).toISOString();
  const product = (name, array) => {
    if (!array.every(Number.isFinite)) throw Error('Nonfinite ' + name);
    atomic(join(out,name+'.f32'), Float32Array.from(array));
  };
  product('latitude', mesh.latCell.map(x => x*180/Math.PI));
  product('longitude', mesh.lonCell.map(x => x*180/Math.PI));
  product('land', model.geography.land);
  product('area', mesh.areaCell);
  const start = performance.now();
  for (let h=0; h<=hours; h+=3) {
    if (h) await advance(3);
    const rain = (await model.readFreshwater()).rainTotal;
    const { fields, diagnostics:d } = await model.beginFrame({
      fields:['temperature','speed','mslp','cloud','water','surfaceT',
        ...(job.cloudDiagnostics ? ['cloudLow','cloudMid','cloudHigh','cloudCumulus','cloudDeck'] : [])],
      diagnostics:true });
    checkDevice();
    if (!(d.piMin > 20000 && d.piMax < 120000 && d.maxWind < 300 && d.meanSurfaceT > 200 && d.meanSurfaceT < 330)) throw Error('Unstable at +' + h + 'h: ' + JSON.stringify(d));
    for (const [name, array] of Object.entries(fields)) product(name+'-'+h, array);
    if (job.cloudDiagnostics) {
      const {arrays} = await snapshotArrays(model);
      const fields = ['pi','theta','q','qc','cumulusCover','cumulusWater'];
      for (const name of fields) product('layer-'+name+'-'+h, new Float64Array(arrays[name]));
    }
    if (h) product('rain-'+h, rain);
    report.frames.push({h,utc:new Date(time).toISOString(), maxWind:d.maxWind,
      meanSurfaceT:d.meanSurfaceT, piMin:d.piMin, piMax:d.piMax, meanRainMm:h ? d.precipitation*10800 : 0});
    status();
    console.log('+'+h+'h', new Date(time).toISOString(), 'wind max', d.maxWind.toFixed(2), 'm/s', Math.round((performance.now()-start)/1000), 's');
  }
  await save(model, N, time, join(out,'end.bin'));
  report.seconds = (performance.now()-t0)/1000;
  report.complete = true;
  status();
}
main().then(() => process.exit(0), error => { console.error(error); process.exit(1); });
