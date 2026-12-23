import test from 'node:test';
import assert from 'node:assert/strict';
import { Grid } from '../js/grid.module.js';
import { buildMesh } from '../js/mesh.module.js';
import { createSigmaCore } from '../js/dynamics/sigmaCore.module.js';
import { saturationHumidity, LATENT_HEAT } from '../js/physics/moist.module.js';
import { modelTime, stencil, windProjection, coarseMask, nudgeCloud } from '../scripts/forecast/analysis.mjs';
import { chooseReplay, operatorId } from '../scripts/forecast/sigma.mjs';

test('Cloud operators cannot reuse each other’s saved corrections', () => {
  assert.equal(operatorId(), operatorId('opacity'));
  assert.equal(new Set(['opacity','random','adjacent'].map(operatorId)).size,3);
  assert.throws(() => operatorId('unrecognized'));
});

test('GPU replay rejects an atmospheric increment unless both image scores improve', () => {
  const control = {scale:0,before:0.4,after:0.3};
  const trials = [control,{scale:1,before:0.41,after:0.29},{scale:0.5,before:0.37,after:0.31}];
  assert.equal(chooseReplay(trials),control);
  trials.push({scale:0.25,before:0.35,after:0.289},{scale:0.125,before:0.37,after:0.291});
  assert.equal(chooseReplay(trials).scale,0.25);
  assert.throws(()=>chooseReplay([]));
});

test('UTC noon aligns with the model sun and the stencil wraps across Greenwich', () => {
  assert.equal(modelTime('2026-03-20T12:00:00Z'),0);
  assert.equal(modelTime('2026-12-22T00:00:00Z') % 86400,43200);
  const v = new Float32Array(181*360);
  v[359] = 8;
  assert.ok(Math.abs(stencil(Math.PI/2,-Math.PI/360)(v)-4)<1e-9);
  assert.equal(stencil(-Math.PI/2,0)(v),0);
});

test('C-grid east and north components have the signed edge orientation', () => {
  assert.deepEqual(windProjection(0,0,[0,1,0],0),[1,0]);
  assert.deepEqual(windProjection(0,0,[0,0,1],0),[0,1]);
  assert.deepEqual(windProjection(0,0,[0,-1,0],0),[-1,0]);
});

test('missing satellite views stay missing and a uniform cloud fraction survives coarsening', () => {
  const mesh={latCell:[0,0],lonCell:[0,Math.PI],areaCell:[5e10,5e10]};
  const v = new Float32Array(181*360).fill(-1);
  for(let y=0;y<181;y++) v.fill(0.75, y*360+170,y*360+190);
  assert.deepEqual([...coarseMask(mesh,v)],[-1,0.75]);
});

test('a cloud increment respects the local energy and water budgets and leaves masked cells alone', () => {
  const mesh=buildMesh(new Grid(16)), core=createSigmaCore(mesh);
  const {C,K,cp,sigmaMid,exnerLayer}=core.diagnostics;
  const pi=new Float64Array(C).fill(1e5), theta=new Float64Array(C*K);
  const q=theta.slice(), qc=theta.slice();
  const model={mesh,core,state:[pi,theta,null,null,q,qc]};
  for(let i=0;i<3;i++){
    core.diagnoseColumn(i,pi,theta);
    for(let k=0;k<K;k++){
      const n=k*C+i;
      theta[n]=280/exnerLayer[n];
      q[n]=0.91*saturationHumidity(280,pi[i]*sigmaMid[k]);
      if (i) qc[n]=2e-5;
    }
  }
  const mask=new Float32Array(C).fill(-1);
  mask[0]=1;mask[1]=0;
  const initial=[theta.slice(),q.slice(),qc.slice()];
  const d=nudgeCloud(model,mask,0.35);
  assert.equal(d.changed,2);
  assert.ok(d.maeAfter<d.maeBefore);
  for(let k=0;k<K;k++)for(let i=0;i<3;i++){
    const n=k*C+i;
    assert.ok(Math.abs(q[n]+qc[n]-initial[1][n]-initial[2][n])<1e-13);
    const heat=(theta[n]-initial[0][n])*exnerLayer[n];
    assert.ok(Math.abs(heat*cp+(q[n]-initial[1][n])*LATENT_HEAT)<1e-7);
    assert.ok(Math.abs(heat)<=0.200001 && qc[n]>=0 && q[n]>=0);
    if(i===2) assert.equal(qc[n],initial[2][n]);
  }
});
