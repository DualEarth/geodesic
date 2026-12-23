# WebGCM

A global climate model that runs in the browser. The repository keeps the name of the geodesic grid the model is built on.

Live at https://gcm.echorelay.net/

- **[Climate model](https://gcm.echorelay.net/climate.html)** — a hydrostatic atmosphere on a geodesic C-grid with moist physics, a 47-layer ocean, sea ice, snow and real continents with terrain, integrated on the GPU through WebGPU. Design notes in [docs/c-grid-dynamical-core.md](docs/c-grid-dynamical-core.md), plans in [docs/roadmap.md](docs/roadmap.md).
- **[Forecasting](#forecasting)** — experimental 48-hour weather forecasts on a local GPU using global weather analyses and GOES satellite observations.
- **[Geodesic grid](https://gcm.echorelay.net/grid.html)** — the original geodesic polyhedron viewer (Three.js).
- **[Synoptic charts](https://gcm.echorelay.net/charts.html)** — pressure-level charts drawn from saved model states.

To run locally, serve the repository with `python3 httpd.py` and open http://localhost:8000/. The model needs the page cross-origin isolated (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`), which that server and the `_headers` file for Cloudflare or Netlify Pages both provide. `npm test` runs the test suite.

![The simulated Earth from space](screenshots/satellite.jpg)

## Forecasting

WebGCM can warm up for 30 days from ERA5 reanalysis, a reconstruction of past weather, or resume from a saved atmospheric state. A recent Global Forecast System (GFS) analysis updates the atmosphere worldwide. GOES-East and GOES-West satellite images show how much of each grid cell is cloudy across the Americas and surrounding oceans.

An optional assimilation step uses Julia to trace cloud errors backward through the simulation and estimate how to redistribute water vapor between atmospheric layers. WebGPU then reruns that period and keeps the adjustment only if it improves the match to the latest image.

WebGPU forecasts the atmosphere with sea surface temperatures held fixed. For the cloud-cover map, Julia moves the latest observed cloud pattern with winds at three heights and blends the result with the original image and the past week's average cloud cover.

### Example forecast · December 23, 2026

The left panel shows the GOES observations at 15 UTC. The other panels show cloud cover forecast for the same time one and two days later. Lighter colors indicate more cloud.

![GOES cloud cover over the Americas and nearby oceans on December 23 alongside the 24-hour and 48-hour forecasts for December 24 and 25](screenshots/forecast-20261223.png)

The [interactive forecast map](examples/forecast-20261223.html) shows all 54 hours of this run in three-hour steps. The extra lead time accounts for the delay between observation and forecast delivery. On GitHub, choose **Download raw file** and open the saved HTML in a browser. You can switch between cloud cover, precipitation, wind, temperature and pressure offline.

See the [local forecast guide](docs/local-forecast.md) for setup, NetCDF output and restart instructions, and the [cloud benchmark](docs/cloud-benchmark.md) for how forecasts are tested against later GOES images.
