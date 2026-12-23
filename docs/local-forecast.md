# Local GOES forecasts

This is a research forecast for fractional cloud cover. The local configuration uses the RTX 3090, a geodesic N=32 grid with 10,242 cells (about 223 km by area) and 48 atmospheric layers. Forecast output is three-hourly. The system uses the fixed-SST variant of WebGCM with active land. It does not initialize a three-dimensional ocean, and it does not predict individual ABI radiance channels. Rain, humidity and surface fields are experimental. Do not use them for warnings or flood operations.

## Running on this Windows machine

From the repository root in PowerShell, run a live update based on the last completed analysis.

```powershell
npm.cmd run forecast -- --resume --gpu --atmospheric
```

The Node/WebGPU weather solver always uses the GPU. The optional `--gpu` flag also runs Julia cloud transport on CUDA and checks it against Julia CPU results. `--atmospheric` adds a reverse-mode atmospheric solve over the final three hours when new GOES data are available. With both switches the driver uses the Julia CUDA atmosphere, including moist physics and stabilization. Without `--gpu` it retains the older inviscid CPU transport experiment. The driver enables atmospheric optimization at N=16 and 32. For a quick update omit `--atmospheric`. To poll for new cycles while the terminal stays open, append `--watch`. Stop with Ctrl+C. Run one writer at a time.

Polling retries missing scans and network errors every 15 minutes while retaining the last published checkpoint. A corrupt input or failed model check still stops the run. New GOES analyses use three-hour intervals. The initial ERA5 warm-up and the 48-hour free forecast are outside the atmospheric reverse pass.

### Longer atmospheric replays

For a 12-hour atmospheric adjoint ending at 2026-12-20 00 UTC, start at the December 19 00 UTC GFS analysis and replay 24 hours of satellite updates.

```powershell
npm.cmd run forecast -- --cycle 2026121900 --window-hours 24 --atmospheric-hours 12
```

`--window-hours` is the length of the satellite sequence after a historical GFS cycle. `--atmospheric-hours` selects its final 3, 6, 12 or 24 hours and enables both CUDA and atmospheric fitting. Use the same `--cycle` and `--window-hours` at all four lengths to keep the forecast start fixed. If the historical sequence length is omitted, it defaults to the requested atmospheric duration. Live updates still use the recent GFS cycle and the available interval since the last checkpoint. A request for more history than is available fails instead of silently using a shorter interval. Use explicit replays for the 12- and 24-hour experiments.

For a new warm start from ERA5T or a current cold start from GFS, use one of the following commands.

```powershell
npm.cmd run forecast -- --warmup 30 --gpu --atmospheric
npm.cmd run forecast -- --gpu
```

The default warm-up uses one ERA5 analysis at the beginning, daily satellite updates offset by 12 hours, and a new global GFS analysis at the end. The 30 days refer to elapsed model time. The `--daily` option adds daily ERA5 analyses through the archive cutoff and GFS for the gap. It can require more than 10 GB of extra transfers. Stored samples are reused. There is no automatic purge. `--no-goes` allows a GFS-only cold start. `--js` selects the JavaScript initialization and WebGPU baseline.

Use `--grid 16`, `32`, `64` or `128` for a new run. For a restart the grid must match the checkpoint. The N=32 and N=16 workflows are the ones exercised here. The model runs without a browser. Opening the exported map is optional.

## State and products

The launcher puts forecasts, input data, checkpoints and working files under `D:\hydrosphere\webgcm`. It uses `tmp` for temporary files and `cache` for application caches, including CUDA. The isolated Python environment is in `venv`. Julia 1.13.5 lives in `julia-1.13.5`. Projects `julia-env` and `julia-ad` support the original separate CUDA and Enzyme experiments. The atmospheric GPU project `julia-gpu` combines CUDA 6.6.0 with Enzyme 0.13.227. The depot is `julia-depot`. The existing source checkout and Node dependencies remain on C. To bypass npm's own startup logs, run the forecast entry point directly from the checkout.

```powershell
& D:/hydrosphere/webgcm/venv/Scripts/python.exe -B scripts/forecast/forecast.py --resume --gpu --atmospheric
```

- `raw` holds provider files. `analyses` holds normalized float32 fields with UTC metadata, pressure levels, satellite filenames and scan start/end times. Truncated downloads remain under a temporary name and are never used as complete samples.
- `latest-N32.json` points to the last published run and its analysis. `runs` keeps a separate directory per invocation. `job.json` records the inputs and restart path. `report.json` records analysis times, model diagnostics and the completion flag. The run start is a nominal UTC hour. The selected full-disk scan starts around that hour and completes about ten minutes later. Score only later scans.
- `analysis.bin` is the analyzed state to restart with. `end.bin` is the free forecast's terminal state. The two are not interchangeable for operational updates. Use `--restart PATH` for a particular state. These use WebGCM's GCMS layout with a forecast version and UTC timestamp. The live driver adds extra lead time so delayed input still covers at least 48 hours from issue. Explicit replay runs use exactly `--hours`.
- `forecast.nc` holds time and native geodesic cell coordinates, cell area, land indicator, GOES fraction, forecast cloud fraction, column vapor and condensate, pressure, lowest-layer temperature and speed, skin temperature, and precipitation in mm per preceding three hours. Rain has no value at lead zero. Temperatures are in kelvin and pressure in pascals. Cloud fraction is masked outside the GOES footprint. `map.html` is a standalone viewer. Its display grid uses the nearest model cell and adds no physical detail.
- `window/iterations.csv` records the inverse problem's cost and last-image errors. `control.f32` and `posterior.f32` contain successive time columns, cells contiguous. `atmospheric.csv` records the separate dynamical fit when requested. `fraction.f32` starts from the direct terminal image. `smoother-forecast.f32` preserves the parallel forecast from the fitted terminal image for verification.

## Physical and statistical assumptions

[ERA5 pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=overview) have a preliminary release delay of roughly five days. The reader uses [ARCO ERA5](https://github.com/google-research/arco-era5) and its stated ERA5T cutoff. The live bridge uses NOAA [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) one-degree lead-zero analyses. GOES-East and GOES-West supply [ABI cloud masks](https://registry.opendata.aws/noaa-goes/) in the ACMF product. ERA5 and GFS are reduced to a common one-degree grid. GOES retrievals use the product's ellipsoid and projection, good-quality pixels only, and a limb cutoff. Samples are binned to approximate one-degree fractions, then sampled across a square with the cell's area. The result is an approximation to the exact cell polygon integral.

The initial state uses bilinear horizontal interpolation, log-pressure interpolation to sigma midpoints, model layer Exner factors, and signed projection of zonal and meridional wind onto C-grid face normals. Surface pressure comes from sea-level pressure and a hydrostatic reduction using smoothed model terrain. Skin temperature initializes surface temperature. Ice concentration sets a proxy thickness, and the deep land state starts from WebGCM defaults. Model solar time uses March 20 at 12 UTC as its reference equinox. Global updates blend the previous atmosphere with the new analysis using weight 0.9 for the new data. This is an empirical update without ensemble error covariances.

A cloud mask has no unique atmospheric inverse. For cloud scoring the model proxy converts column condensate W to opacity using 1 − exp(−W/0.040), with W in kg/m². Image fit is separate from forecast verification. The three-band Julia predictor transports area fractions with fixed winds and combines the transported field with persistence and a trailing seven-day mean. The mean uses available past scans and two prior samples at 0.65. The sampling schedule and the prior affect the result. `history.json` lists the times used. No held-out targets are passed to the optimizer.

- `ji/Initialization.jl` implements the analysis remapping. `ji/CloudForecast.jl` and `ji/CloudCUDA.jl` provide the cloud forecast. The separation of geometry, prognostic fields and numerical operators follows the design emphasis of [ClimaCore](https://clima.github.io/ClimaCore.jl/stable/).
- `ji/Assimilation.jl` minimizes a regularized area-weighted error across the window, using the transpose of every advection step. Earlier cloud fractions and bounded formation/loss controls are adjusted by projected gradient descent with backtracking. The terminal image gets ten times the weight of the other images. Each trial reruns the trajectory. `ji/Sensitivities.jl` differentiates the background objective through pressure, condensate and edge winds at a fixed CFL count. The upwind derivative is piecewise.
- `ji/SigmaDynamics.jl`, `ji/SigmaAdjoint.jl`, `ji/SigmaWindow.jl` and `ji/AtmosphericAnalysis.jl` retain the CPU reference, including an inviscid donor-cell assimilation experiment. The CPU and CUDA solvers share the mixed-phase saturation functions in `ji/Condensation.jl`.

## Differentiable atmosphere

`ji/Atmosphere.jl` schedules the same numerical operations for CPU reference and CUDA execution. Each operation has a forward calculation and a reverse calculation. Enzyme generates the local reverse kernels. Explicit transposes handle column integrals, band means and mixing blocks. The following sequence runs with `--gpu --atmospheric`.

1. `GeodesicOperators.jl` advances the hydrostatic sigma C-grid equations using four RK stages and centered water transport. `Stabilization.jl` applies fourth-order scalar and vector diffusion, divergence damping and separate upper-level damping of eddies and the zonal mean.
2. `SurfaceExchange.jl` estimates sensible heat and evaporation over warm open water using the local wind and fixed skin temperature. It holds the checkpoint's land buoyancy flux, mixing depth, regime, mixing top and deck gate fixed. A missing mixing depth uses the initial thickness of the lowest 50 hPa.
3. `Microphysics.jl` adjusts saturation, forms rain, settles ice and fog, evaporates falling water and fills negative tracer values downward. `ShallowConvection.jl`, `DeepConvection.jl` and `PlumeTransport.jl` handle the inversion cap, deck suppression, entraining plumes, downdrafts, convective precipitation and momentum exchange. `CloudMemory.jl` carries cumulus fraction, grid-mean cumulus water and the previous subcloud virtual temperature. `ConvectiveAdjustment.jl` mixes statically unstable layers.
4. `GPUWindow.jl` minimizes the mean of the per-image area-weighted squared opacity errors. Each image has its own valid cells and normalized weights. Opacity includes resolved and cumulus condensate. The starting image has already entered the background. The atmospheric objective observes the trajectory every three hours thereafter. For a 24-hour window, the last eight masks each contribute one eighth. The GPU retains interval boundaries and one interval of detailed states. In reverse order, the solver recomputes each interval, adds that image's derivative to the incoming sensitivity from later images and propagates their sum to the preceding boundary. It uses the initial vapor gradient to move up to 0.02 kg/m² vertically within each column. This preserves column water and moist enthalpy. Backtracking halves the bound up to three times. A candidate must improve both mean squared error and mean MAE on a fresh trajectory. `window/atmospheric_scans.csv` records the fit at every image time.
5. WebGPU replays the chosen interval at five scales of the proposed increment, including zero. Each trial repeats all intermediate cloud updates and evaluates every scan. The driver selects the lowest final MAE among trials that improve both the background and adjusted MAE against the latest mask. Otherwise it selects zero. See `report.json` under `window.replay`. For an explicit replay, `--reuse-correction PATH` can reuse a trusted `window` directory if the operator version, serialized grid, state, boundary, memory and all masks match byte for byte. Omit this option when testing changes to Julia physics.

The published weather trajectory still uses JavaScript/WGSL. The [standalone CUDA benchmark](../benchmark_atmosphere.jl) runs the Julia atmosphere freely for 48 hours. The port still lacks interactive radiation and cloud-deck water, the full turbulent boundary layer and surface fluxes, aerosol forcing, and prognostic land, lake, sea ice and ocean coupling. It covers a selected sigma-grid configuration. Optional JS advection schemes, hybrid coordinates and gravity-wave drag are outside this comparison. Derivatives hold geometry, boundary data and discrete decisions fixed. Changes of cloud class, plume trigger, limiter branch or mixing block can introduce discontinuities. The WebGPU replays and the optimizer's step selection are outside the adjoint.

## Julia CUDA results on the RTX 3090

The operator tests use an N=16 GFS analysis valid 2026-12-22 00 UTC and 300-second steps. They compare the CPU and CUDA implementations with the corresponding JS equations, including a controlled boundary fixture with 1,112 active shallow columns and 10 deep columns. All 116 checks in `test/physics_gpu.jl` passed. They include water conservation through precipitation, column momentum, JS reference fields and finite differences. The maximum absolute JS difference in the deep-convection temperature field was below 6e-12 K. This agreement covers isolated operations with matching inputs.

The three-hour N=32 test starts at 2026-12-20 00 UTC. For the selected initial vapor perturbation the CUDA gradient was −0.152298496 and the central difference was −0.152298535. The rerun reduced the three-hour MAE from 0.47760 to 0.47625. The withheld six-hour MAE changed from 0.46390 to 0.46348. This single derivative and forecast check is local to the tested trajectory.

Four free forecasts started at 00 UTC on December 17, 19 and 20 and at 06 UTC on December 20. There were 4, 10, 13 and 13 later GOES scans available respectively. These forecast periods overlap. The table averages area-weighted cloud-fraction errors over 4,680 common cells per scan, giving each available forecast and lead pair equal weight. Positive bias means excess cloud.

| Free forecast | MAE over 40 pairs | Mean bias | MAE at 48 h, four cases |
| --- | ---: | ---: | ---: |
| Julia CUDA with deep convection and cumulus memory | 0.41591 | −0.39332 | 0.42825 |
| WebGCM column opacity | 0.27282 | −0.18721 | 0.26455 |
| Last image held fixed | 0.19520 | +0.00054 | 0.22214 |

Julia systematically underpredicts cloud. WebGCM had a lower MAE at all 40 pairs. A development run with layer condensate alone scored 0.48057. Adding cumulus memory and its contribution to opacity reduced this to 0.41538 before the final plume-speed, cloud-deck and mixing changes. The JS column diagnostic also includes deck water. These scores combine atmospheric evolution and differences in how each model represents the satellite observation. All four cases have been inspected during development. Reserve later cycles for independent evaluation.

The two 48-hour Julia integrations with no competing Julia GPU job took about 19 seconds each after compilation. The other two took 28 and 41 seconds during concurrent work. Julia used 512 steps of 337.5 seconds and Float64. WebGPU used 256 steps of 675 seconds and different physics. These timings exclude compilation, input preparation and scoring. Run benchmarks sequentially for timing comparisons.

## Published forecast comparison

One historical forecast began 2026-12-20 06 UTC after fitting the preceding six hours of GOES masks. This run predates the extra three-hour atmospheric optimization. The following errors use 4,680 common cells and the 13 available future scans through 2026-12-22 06 UTC. Each lead uses area-weighted mean absolute error in cloud fraction. The mean gives each available lead equal weight.

| Predictor | Mean over 13 leads | 48 h |
| --- | ---: | ---: |
| Latest image held fixed | 0.18267 | 0.20714 |
| Latest image blended with history, no transport | 0.16724 | 0.18082 |
| WebGCM column opacity | 0.26594 | 0.25978 |
| WebGCM with the Julia CUDA vapor correction | 0.26561 | 0.25873 |
| Julia transport and history, direct last image | 0.16627 | 0.18100 |
| Julia transport and history, direct last image with corrected weather | 0.16628 | 0.18100 |
| Julia transport and history, fitted last image | 0.16812 | 0.18163 |

The two corrected rows use a second replay with the same initial analysis, smoother output and 13 target masks. The Julia three-hour fit changed from 0.45666 to 0.45532. The full WebGPU replay selected the entire vapor increment, improving the latest-image fit from 0.42042 to 0.41899 before the final cloud update and from 0.29932 to 0.29830 afterward. WebGCM's opacity error fell on 9 of 13 future scans. The final blended cloud forecast changed negligibly. The end-to-end product test checks the serialized increment for fixed column water, unchanged temperature and condensate, and the 0.02 kg/m² limit.

The no-transport blend was marginally better at 48 hours. Most of the gain over persistence came from recent history. A single forecast used to choose the terminal input cannot establish general forecast skill. Keep later forecast cycles independent of that choice.

The separate N=32 run initialized from ERA5 at 2026-11-22 00 UTC and included 30 daily satellite updates before GFS at 2026-12-22 00 UTC. The cloud smoother fit three images ending at 06 UTC. The terminal mask MAE decreased from 0.1952 to 0.0212. For the last three hours the Julia atmospheric adjoint reduced its own opacity MAE from 0.2927 to 0.1815. The full WebGPU model rejected all four nonzero increments. Its zero-increment replay achieved MAE 0.4066 before and 0.2875 after the final cloud update. All of these are fits to observations used by the analysis.

On the RTX 3090 the 54-hour WebGPU integration took about six seconds after setup. GPU initialization took about 91 seconds and the older N=32 CPU atmospheric solve took about eight minutes. The compiled Julia cloud predictor took about 3 ms on CUDA and 9 ms on CPU. The CPU and GPU cloud fractions differed by at most 1.2e-7.

## Verification

Use the installed environment on this machine. The following example replays a historical forecast and scores only later scans that are already cached. A live run's skill cannot be measured until its verification scans arrive.

```powershell
$root = 'D:/hydrosphere/webgcm'
$env:JULIA_DEPOT_PATH = "$root/julia-depot;"
$env:TEMP = "$root/tmp"
$env:TMP = $env:TEMP
$julia = "$root/julia-1.13.5/bin/julia.exe"
npm.cmd run forecast -- --cycle 2026122000 --window-hours 6 --gpu --atmospheric
$case = (Get-ChildItem "$root/runs/2026122006-N32-*" -Directory | Sort-Object Name | Select-Object -Last 1).FullName
node scripts/forecast/bridge.mjs --verify $case
& $julia --startup-file=no --project="$root/julia-gpu" benchmark.jl --verify --gpu $case
& "$root/venv/Scripts/python.exe" -B test/forecast_products.py $case
```

`scores.csv` contains area-weighted MAE, RMSE, bias and a critical success index at 50% cloud cover. The JS comparator is an opacity proxy, so its score reflects both weather dynamics and the observation operator. Comparisons against persistence, the historical mean and a blend without transport help separate those effects. The direct mode and smoothed mode use the same forecast winds. GPU timings in the benchmark are for the small cloud predictor after compilation, not the complete WebGCM run.

```powershell
$analysis = "$root/analyses/2026122200/gfs-g19-g18/analysis.json"
$fixture = "$root/parity/sigma.dat"
node --test --test-concurrency=1 test/forecast.test.mjs
& "$root/venv/Scripts/python.exe" -B test/forecast_sources.py
node test/forecastParity.mjs $julia "$root/parity" $analysis "$root/analyses/2026112200/era5-g19-g18/analysis.json"
& $julia --startup-file=no test/forecast.jl $case
& $julia --startup-file=no test/adjoint.jl $case
node test/sigma_reference.mjs $analysis $fixture
& $julia --startup-file=no --project="$root/julia-ad" test/sigma_adjoint.jl $fixture
& $julia --startup-file=no --project="$root/julia-ad" test/condensation.jl $fixture
& $julia --startup-file=no --project="$root/julia-ad" test/sigma_window.jl $fixture
& $julia --startup-file=no --project="$root/julia-gpu" test/atmosphere_gpu.jl $fixture
& $julia --startup-file=no --project="$root/julia-gpu" test/physics_gpu.jl $fixture
$published = (Get-Content "$root/latest-N32.json" -Raw | ConvertFrom-Json).run
& "$root/venv/Scripts/python.exe" -B test/forecast_products.py $published
```

### Standalone GPU atmosphere and held-out images

The following directories contain the original WebGPU controls on this machine. Use the same initial state for both models. Refresh the fixtures after changing the checkpoint format. The fixture generator decodes the original analysis into sigma fields and coarsens cached scans to the native mesh. It writes the fixtures and scores under the case directories on D. The first case has both the three-hour fit image and the six-hour test image.

```powershell
$cases = @(
  "$root/hindcast-2026122000"
  "$root/runs/2026122006-N32-20261222T063852939779Z"
  "$root/hindcast-2026121900"
  "$root/hindcast-2026121700"
)
node test/forecast_fixture.mjs @cases
$physics = @('--memory', '--centered', '--deep', '--surface')
& $julia --startup-file=no --project="$root/julia-gpu" test/gpu_window.jl $cases[0] @physics
& $julia --startup-file=no --project="$root/julia-gpu" benchmark_atmosphere.jl @physics @cases
```

The short test differentiates an entire 32-step trajectory, checks the gradient against a central difference, reruns the corrected state and only then opens the six-hour target. The separate 48-hour benchmark starts from each unmodified control analysis. It scores available future scans at three-hour intervals, writes `atmosphere-deep-surface-memory-centered.csv` and reports aggregate MAE and bias. Use `--shallow` instead of `--deep` to isolate shallow convection. Omit both convection options and `--memory` for stratiform physics alone. Omitting `--centered` selects donor-cell water transport. Omitting `--surface` disables open-water fluxes.

### Paired 3, 6, 12 and 24 h experiment

[benchmark_windows.py](../benchmark_windows.py) reproduces all stages for the December 18–20, 2026 00 UTC forecast starts. Pass a fresh directory under the data root. On this machine the original results are in `D:/hydrosphere/webgcm/window-comparison-20261222`.

```powershell
$experiment = "$root/window-comparison-repeat"
& "$root/venv/Scripts/python.exe" -B benchmark_windows.py $experiment
& $julia --startup-file=no --project="$root/julia-gpu" test/gpu_multi_window.jl "$experiment/18/control/starts/6" --gpu
```

The optional `--stage` argument runs one of `controls`, `solve`, `replay`, `predict`, `score` or `summarize`. Run the stages sequentially. Use a fresh experiment after changing the solver or inputs. The six-hour test compares the segmented gradient with an independent sum of two full-history gradients and a centered finite difference. It also checks the original three-hour specialization and rejects empty images.

Each day begins with one GFS analysis 24 hours before cutoff. The cloud smoother uses the same nine three-hourly GOES-East and GOES-West composite masks in all four trials. Saved states from this common trajectory initialize the atmospheric window 3, 6, 12 or 24 hours before cutoff. The adjoint uses 32, 64, 128 or 256 model steps respectively. Each initial state already incorporates the mask at that time. There is no global analysis refresh inside the window. The samples are one composite per model observation time, using the full-disk scans starting close to each nominal hour.

The standalone Julia forecasts follow the free atmospheric trajectory from the earlier background. Changing window length therefore changes both the adjoint and how long the simplified physics runs. The hybrid WebGPU forecasts repeat the intermediate cloud nudges with the proposed vapor adjustment. Every hybrid trial has a paired zero-increment forecast from the exact same restart. The published blend starts from the same final GOES observation, so the atmospheric adjustment affects it only indirectly.

The verification set consists of leads +3 through +48 hours at a three-hour cadence. Each forecast checks that the targets begin after its final input scan has finished. The script requires byte-identical targets, common input masks, area weights, history and smoothed terminal masks across all durations. It checks the selected replay against the forecast and the paired zero replay against the uncorrected trial. A future scan for an earlier forecast can be a past input to a later forecast. The 48 pairs overlap in time, and represent only three forecast starts.

- `summary.csv` reports mean MAE, bias, the 48-hour MAE and paired changes. Negative changes indicate lower error. Window 0 denotes the original WebGPU trajectory without an atmospheric restart.
- `paired-leads.csv` contains each forecast and lead with the corresponding three-hour and zero-increment comparisons. The model labels `atmosphere`, `js` and `julia` identify the standalone atmosphere, WebGPU opacity and published Julia cloud blend respectively.
- `window-fits.csv` records in-window fit and the selected WebGPU scale. A zero scale means the uncorrected restart was selected. The per-image fits and trial details are in each run's `window/atmospheric_scans.csv` and `report.json`.

The [matched cloud benchmark](cloud-benchmark.md) repeats the forecast from a shared cutoff, compares layer overlap operators, and records the CUDA water budget. It also documents the optional atmospheric cloud operator for the live launcher.

For new observations, keep the native quality mask, spatial footprint, valid interval, publication time, provenance and units. Add a forward observation operator and its transpose or AD test before updating model fields. Hold out later scans and keep the same valid cells for each comparison. Hydrologic verification will additionally need basin intersections on the native mesh, precipitation references, snow storage and a runoff routing model.
