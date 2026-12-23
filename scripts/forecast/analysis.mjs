import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { saturationHumidity, LATENT_HEAT } from '../../js/physics/moist.module.js';
import { CLOUD_OPACITY_PATH } from '../../js/frames.module.js';
import { FREEZING_POINT } from '../../js/physics/ice.module.js';

const plane = 181 * 360, rad = 180 / Math.PI;
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

export function readAnalysis(file) {
  const meta = JSON.parse(readFileSync(file));
  const bytes = readFileSync(join(dirname(file), 'fields.f32'));
  const levels = meta.levels.map(p => Math.log(p * 100));
  if (meta.schema !== 1 || levels.length < 2 || !levels.every((x, k) => Number.isFinite(x) && (!k || x > levels[k - 1]))) throw Error('Bad input schema');
  let offset = 0;
  const data = {};
  for (const key of meta.fields) {
    const count = plane * (['t','q','u','v','qc'].includes(key) ? levels.length : 1);
    data[key] = new Float32Array(bytes.buffer, bytes.byteOffset + offset, count);
    offset += count * 4;
  }
  if (offset !== bytes.length || !Number.isFinite(Date.parse(meta.date))) throw Error('Invalid analysis');
  return { meta, levels, data };
}

// WebGCM's zero is noon at Greenwich at the March equinox.
export function modelTime(date) {
  const t = Date.parse(date);
  let year = new Date(t).getUTCFullYear();
  if (t < Date.UTC(year, 2, 20, 12)) year--;
  return (t - Date.UTC(year, 2, 20, 12)) / 1000;
}

export function stencil(lat, lon) {
  const x = ((lon * rad) % 360 + 360) % 360, y = clamp(90 - lat * rad, 0, 180);
  const i = Math.floor(x), j = Math.min(179, Math.floor(y)), a = x - i, b = y - j;
  const s = j * 360 + i, t = j * 360 + (i + 1) % 360;
  return (v, k = 0) => {
    const l = k * plane + s, r = k * plane + t;
    return (1 - b) * ((1 - a) * v[l] + a * v[r]) + b * ((1 - a) * v[l + 360] + a * v[r + 360]);
  };
}

function profile(levels, sample, fields) {
  const column = fields.map(v => levels.map((_, k) => sample(v, k)));
  let j = 1;
  return p => {
    const x = Math.log(p);
    while (j < levels.length - 1 && levels[j] < x) j++;
    const w = clamp((x - levels[j - 1]) / (levels[j] - levels[j - 1]), 0, 1);
    return column.map(v => v[j - 1] + w * (v[j] - v[j - 1]));
  };
}

export function windProjection(lat, lon, n, i) {
  const x = n[3*i], y = n[3*i+1], z = n[3*i+2];
  return [y * Math.cos(lon) - x * Math.sin(lon),
    z * Math.cos(lat) - Math.sin(lat) * (x * Math.cos(lon) + y * Math.sin(lon))];
}

export function analyze(model, { data: d, levels }) {
  const { mesh, core, surfaceGeopotential, geography, state } = model;
  const { K, C, E, R, g, sigmaMid, exnerLayer } = core.diagnostics;
  const [pi, theta, u, ts, q, qc, ice] = state;
  const concentration = new Float64Array(C);
  for (let i = 0; i < C; i++) {
    const lat = mesh.latCell[i], lon = mesh.lonCell[i], at = stencil(lat, lon);
    const phis = surfaceGeopotential[i];
    pi[i] = at(d.msl) * Math.exp(-phis / (R * (at(d.air) + 0.00325 * phis / g)));
    if (!(pi[i] > 28000 && pi[i] < 113000)) throw Error('Check pressure units and terrain');
    const land = geography.land[i];
    concentration[i] = land ? 0 : clamp(at(d.ice), 0, 1);
    if (concentration[i] < 0.01) concentration[i] = 0;
    ice[i] = concentration[i] * (lat > 0 ? 1.5 : 0.7);
    ts[i] = land ? at(d.skin) : ice[i] ? FREEZING_POINT : clamp(at(d.skin), FREEZING_POINT, 310);
    const column = profile(levels, at, [d.t, d.q, d.qc]);
    core.diagnoseColumn(i, pi, theta);
    for (let k = 0; k < K; k++) {
      const n = k*C + i, p = pi[i] * sigmaMid[k];
      const [t, vapor, cloud] = column(p);
      theta[n] = t / exnerLayer[n];
      q[n] = clamp(vapor, 0, saturationHumidity(t, p));
      qc[n] = Math.max(0, cloud);
    }
  }
  for (let e = 0; e < E; e++) {
    const lat = mesh.latEdge[e], lon = Math.atan2(mesh.xEdge[3*e+1], mesh.xEdge[3*e]);
    const [east, north] = windProjection(lat, lon, mesh.nEdge, e);
    const column = profile(levels, stencil(lat, lon), [d.u, d.v]);
    const ps = (pi[mesh.cellsOnEdge[2*e]] + pi[mesh.cellsOnEdge[2*e+1]]) / 2;
    for (let k = 0; k < K; k++) {
      const [zonal, meridional] = column(ps * sigmaMid[k]);
      u[k*E + e] = east * zonal + north * meridional;
    }
  }
  model.seaIce.load(ice, concentration);
}

// Sample an equal-area square around the cell center. Missing views never count as clear.
export function coarseMask(mesh, cloud) {
  return Float32Array.from(mesh.latCell, (lat, i) => {
    if (Math.abs(lat * rad) > 75) return -1;
    const step = Math.sqrt(mesh.areaCell[i]) * rad / 6371000 / 5;
    let sum = 0, count = 0;
    for (let j = -2; j <= 2; j++) for (let k = -2; k <= 2; k++) {
      const y = Math.round(90 - lat * rad + j * step);
      const x = Math.round(mesh.lonCell[i] * rad + k * step / Math.cos(lat));
      const v = cloud[y * 360 + (x + 360) % 360];
      if (v >= 0 && v <= 1) { sum += v; count++; }
    }
    return count >= 13 ? sum / count : -1;
  });
}

// A cloud mask gives no vertical information. Use a moist background layer for
// condensation and existing cloudy layers for evaporation. Conserve q + qc and
// cp*T + Lv*q in each layer, with a 0.2 K limit on any increment.
export function nudgeCloud(model, mask, gain) {
  if (!(gain >= 0 && gain <= 1)) throw Error('Cloud gain outside [0,1]');
  const { core, state, mesh } = model;
  const [pi, theta,, ,q,qc] = state;
  const { C, K, dSigma, sigmaMid, cp, g, exnerLayer } = core.diagnostics;
  let area = 0, covered = 0, changed = 0, obs = 0, before = 0, after = 0, correct = 0, correctAfter = 0;
  const opacity = path => -Math.expm1(-path / CLOUD_OPACITY_PATH);
  for (let i=0; i<C; i++) {
    const f = mask[i];
    if (!(f >= 0 && f <= 1)) continue;
    core.diagnoseColumn(i, pi, theta);
    let path = 0, best = -1, humidity = 0.85;
    for (let k=0; k<K; k++) {
      const n = k*C + i, p = pi[i]*sigmaMid[k];
      path += Math.max(0,qc[n]) * dSigma[k]*pi[i]/g;
      if (p < 15000 || sigmaMid[k] > 0.98) continue;
      const rh = q[n] / saturationHumidity(theta[n]*exnerLayer[n], p);
      if (rh > humidity) { best = k; humidity = rh; }
    }
    const target = -CLOUD_OPACITY_PATH * Math.log(Math.max(0.05, 1 - f));
    const delta = clamp(gain * (target - path), -0.02, 0.02);
    let used = 0;
    for (let k=0; k<K; k++) {
      const n = k*C + i, mass = pi[i]*dSigma[k]/g;
      if (delta === 0 || (delta > 0 ? k !== best : qc[n] <= 0)) continue;
      const limit = 0.2 * cp / LATENT_HEAT;
      const dq = delta > 0 ? Math.min(delta/mass, 0.05*q[n], limit)
        : -Math.min(-delta*qc[n]/path, qc[n], limit);
      q[n] -= dq;
      qc[n] += dq;
      theta[n] += dq * LATENT_HEAT / (cp*exnerLayer[n]);
      used += dq * mass;
    }
    if (used) changed++;
    const a = mesh.areaCell[i], old = opacity(path), now = opacity(path + used);
    area += a;
    covered++;
    obs += a*f;
    before += a*Math.abs(old-f);
    after += a*Math.abs(now-f);
    if ((old >= 0.5) === (f >= 0.5)) correct += a;
    if ((now >= 0.5) === (f >= 0.5)) correctAfter += a;
  }
  return area ? {covered, changed, observedFraction:obs/area, maeBefore:before/area,
    maeAfter:after/area, agreementBefore:correct/area, agreementAfter:correctAfter/area} : null;
}
