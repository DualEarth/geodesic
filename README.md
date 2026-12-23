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

**[Open the interactive forecast][forecast-viewer]** · [Compare the 24- and 48-hour forecasts side by side](screenshots/forecast-20261223.png)

If the host shows an external content notice, choose **Open the page**. Drag the slider below the map to move in three-hour steps. Use the menu above the map to switch from cloud cover to precipitation, wind, temperature or pressure.

[![Open the interactive map. The GOES observation at 15 UTC on December 23 stays on the left while the cloud forecast advances through 48 hours on the right.](screenshots/forecast-20261223.gif)][forecast-viewer]

The animation pairs the initial GOES observation (left) with the next 48 hours of predicted cloud cover (right). Lighter colors indicate more cloud. The interactive map includes six extra hours to account for the delay between observation and forecast delivery.

To use the slider offline, open `examples/forecast-20261223.html` from a local copy of the repository in your browser.

[forecast-viewer]: https://rawcdn.githack.com/DualEarth/geodesic/da9cadad49d3189faeda205e0f1c091f0c3e525b/examples/forecast-20261223.html

See the [local forecast guide](docs/local-forecast.md) for setup, NetCDF output and restart instructions, and the [cloud benchmark](docs/cloud-benchmark.md) for how forecasts are tested against later GOES images.
