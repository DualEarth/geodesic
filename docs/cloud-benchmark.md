# Matched CUDA and WebGPU cloud benchmark

These experiments keep the live forecast and its restart pointer unchanged. The Python driver prepares files and aggregates scores. The forward atmospheric trajectory, layer observation graph, transpose, vapor proposal, diagnostic reductions and image verification run on the GPU. The CPU reference and the independent archive audit are tests.

## Reproduce

Run from the source checkout. Use a fresh directory on D for the first command. The input experiment must contain the three December 18–20, 2026 cases from `benchmark_windows.py` with their original GOES masks. Use the same D-based CUDA cache and Julia depot as the local forecast launcher.

```powershell
$work = 'D:/hydrosphere/webgcm'
$src = "$work/window-comparison-20261222"
$dst = "$work/cloud-reproduction"
$py = "$work/venv/Scripts/python.exe"
$env:TEMP = "$work/tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:JULIA_DEPOT_PATH = "$work/julia-depot;"
$env:CUDA_CACHE_PATH = "$work/cache/cuda"
$env:XDG_CACHE_HOME = "$work/cache"
$jl = "$work/julia-1.13.5/bin/julia.exe"
$opts = @('--startup-file=no','--heap-size-hint=1800M',"--project=$work/julia-gpu")
& $py -B benchmark_cloud.py $src $dst
& $py -B test/cloud_products.py $dst
& $py -B benchmark_cloud.py $src $dst --stage window --method random
& $py -B test/cloud_products.py $dst random
& $jl @opts test/cloud_observation.jl
& $jl @opts test/cloud_budget.jl "$dst/18"
& $jl @opts test/gpu_multi_window.jl "$src/18/control/starts/6" adjacent --gpu
```

The driver can resume individual stages with `--stage webgpu`, `forecast`, `verify` or `summarize`. The optional `window` stage runs an additional pair of forecasts, and `window-scores` only verifies those outputs. GPU jobs run sequentially for meaningful timings. The driver expects the local N32 setup, 48 levels and the existing GOES-19 and GOES-18 archive.

## Experiment design

1. **Shared cutoff.** Restart WebGPU from each three-hour experiment's final analysis with no later adjustments. Check that the cloud frame at each lead is identical to the archived WebGPU frame. Compare serialized state, levels, cumulus memory, boundary fields and UTC before generating Julia inputs. At the cutoff both engines have identical common fields. The atmospheric timesteps are 337.5 s in Julia and 675 s in WebGPU. Use `test/physics_gpu.jl` with a matching `sigma.dat` reference fixture for the separate 300 s single-operation parity tests.
2. **Fixed-state observations.** Save layer fields from the same WebGPU frames. Apply the Julia operators to both trajectories at each lead. Each engine's dynamics is integrated just once. The model field in `summary.csv` names the engine, operator and components. `resolved` uses only grid condensate, `shared` includes cumulus water and cover, and `deck` includes the additional WebGPU deck path. Julia has no prognostic deck water yet. `legacy` reproduces the historical opacity score on the available full column. The nudge itself still uses resolved water. `cutoff-comparison.csv` reconciles its score with the other definitions.
3. **Verification.** Only after forecasting, verify scan timing, then reuse the original GOES masks. For each lead weight cells by native area over the intersection of the initial and verifying masks. Evaluate MAE, signed bias, RMSE, critical success index at 0.5, and spatial Pearson correlation. Average each image metric equally. The +0 h scores are diagnostics only. The 48 forecast pairs have 32 distinct valid times and overlap. These are development cases.
4. **Assimilation check.** The optional window pair starts three hours earlier from one common background for both arms. The corrected trajectory includes one bounded vapor redistribution using the selected differentiable operator. The control starts from the same state with no increment. Both rerun to the cutoff and use the same operator for each 48-hour free forecast. Do not compare this earlier start to the cutoff experiment as an isolated correction effect.

## Cloud observation model

The legacy opacity law uses a 0.040 kg/m² column scale. The differentiable opacity control smooths the positive part at 1e−10 kg/kg as in the original CUDA loss. The two layer methods compute the fraction of the existing uniform total-water distribution above saturation, using liquid-water temperature and the same critical humidity as saturation adjustment. A smooth bound replaces the hard clamp. Within a layer, the detected contribution is cover times one minus the exponential of negative in-cloud water path divided by 0.005 kg/m². The latter is a provisional sensitivity scale, chosen before scoring. It is not a calibrated instrument retrieval.

Resolved and cumulus detection are combined as independent fractions within a layer. `random` assumes independent cloudy areas between layers. `adjacent` uses a regularized Hamacher product for neighboring cloud fractions. For current fraction f and previous fraction p, the conditional cloudy fraction given preceding clear sky is f(f+ε)/(f+p−fp+ε), with ε = 1e−10. A clear gap restores random overlap. The additional WebGPU deck path, when present, attenuates the remaining clear fraction using the historical opacity scale. The single column program supplies forecast images, cost and Enzyme reverse derivatives.

The optional `--cloud-operator random` or `--cloud-operator adjacent` on `scripts/forecast/forecast.py` requires `--atmospheric-hours`. It selects the Julia atmospheric objective. The default remains opacity. The JS replay selection and the published transport/history blend retain their existing definitions. Discrete model decisions, operator selection, proposal backtracking, file I/O and thresholded verification metrics sit outside differentiation.

## Water and enthalpy accounting

`budget.csv` stores step-integrated tendencies between successive times, including the first individual timestep. The four groups cover the entire mesh, land, non-land and non-land within 10–30°S and 75–95°W. Budget groups are independent of the satellite footprint. `profiles.csv` contains mean profiles and three representative columns at initialization, after one step and every three hours. Water is in kg/m². Enthalpy uses cp T + Lv q in J/m² after mass weighting and excludes mechanical, ice-fusion and gravitational energy. Transport and regional exchange can change this quantity.

The water residual is the change in vapor plus resolved condensate minus evaporation plus surface precipitation and the signed internal convective transfer to the rain stream. `clipped_water` diagnoses unfilled negative tracer deficits at the lowest layer. It is reported separately so the physical residual stays visible. Cumulus memory is a diagnostic and does not add to the water inventory. The inventory transpose uses an explicit constant-memory column loop. Only benchmark builds request these inventories.
