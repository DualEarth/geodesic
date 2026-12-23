"""Local analysis, warm-up, restart and free forecast driver."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import struct
import subprocess
import time

from requests import RequestException
from sources import ROOT, UTC, STAMP, PendingAnalysis, latest, arco_meta, prepare
from products import export

HERE = Path(__file__).resolve().parent
HOUR = timedelta(hours=1)


def checkpoint(path):
    with path.open("rb") as stream:
        magic, size = struct.unpack("<4sI", stream.read(8))
        if magic != b"GCMS" or size > 2**20:
            raise ValueError("Invalid WebGCM checkpoint")
        info = json.loads(stream.read(size))
    if info.get("forecastVersion") != 1:
        raise ValueError("Expected a local forecast checkpoint")
    global_utc = info.get("globalUtc")
    if not global_utc and path.with_name("report.json").exists():
        cycles = json.loads(path.with_name("report.json").read_text())["cycles"]
        global_utc = next((c["date"] for c in reversed(cycles) if c["source"] != "goes"), None)
    return info["N"], datetime.fromisoformat(info["validUtc"]), global_utc


def background_for_cycle(restart, cycle):
    """Roll back through the current run's ancestors if GFS arrived after GOES."""
    current = restart
    seen = set()
    while current and current not in seen:
        seen.add(current)
        _, t, _ = checkpoint(current)
        if t <= cycle:
            return current
        earlier = current.parent / ("cycle-" + cycle.strftime(STAMP) + ".bin")
        if earlier.exists() and checkpoint(earlier)[1] == cycle:
            return earlier
        job = current.with_name("job.json")
        if not job.is_file():
            break
        parent = json.loads(job.read_text()).get("restart")
        current = Path(parent) if parent else None
    raise ValueError("No background before this late GFS update. Run once without --resume.")


JULIA = ROOT / "julia-1.13.5/bin/julia.exe"


def environment():
    """Keep runtime scratch space and application caches with the data."""
    env = os.environ.copy()
    temp, cache = ROOT / "tmp", ROOT / "cache"
    for folder in (temp, cache / "cuda", cache / "python"):
        folder.mkdir(exist_ok=True, parents=True)
    env.update(JULIA_DEPOT_PATH=str(ROOT / "julia-depot") + os.pathsep,
               TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp),
               CUDA_CACHE_PATH=str(cache / "cuda"), XDG_CACHE_HOME=str(cache),
               PYTHONPYCACHEPREFIX=str(cache / "python"), PYTHONDONTWRITEBYTECODE="1",
               npm_config_cache=str(cache / "npm"))
    if "NODE_COMPILE_CACHE" in env:
        env["NODE_COMPILE_CACHE"] = str(cache / "node")
    return env


def julia_forecast(out, gpu=False):
    root = HERE.parents[1]
    subprocess.run(["node", str(HERE / "bridge.mjs"), str(out)], cwd=root, check=True)
    subprocess.run([str(JULIA), "--startup-file=no", f"--project={ROOT / 'julia-env'}",
                    "benchmark.jl", *(["--gpu"] if gpu else []), str(out)], cwd=root, env=environment(), check=True)


def plan(start, cycle, daily, stop, initialized):
    """With the lightweight schedule only the first and final analyses are global."""
    if not initialized:
        yield start, "era5" if start < cycle else "gfs"
    t = start
    while t < cycle:
        if daily:
            t = min(cycle, t + 12*HOUR)
            if t == cycle or t.hour == cycle.hour:
                yield t, "era5" if t.date() <= stop and t < cycle else "gfs"
            else:
                yield t, "goes"
        else:
            t = min(cycle, t + (12 if t == start and not initialized else 24)*HOUR)
            yield t, "goes" if t < cycle else "gfs"


def atmospheric_window(hours, window_start, last, gpu):
    """Count only observations later than the atmospheric background."""
    if hours not in (3, 6, 12, 24) or (hours > 3 and not gpu):
        raise ValueError("Use CUDA for 6, 12 or 24 hour atmospheric windows")
    if last - window_start < hours * HOUR:
        raise ValueError(f"Need {hours} h of consecutive GOES updates after the background")
    return hours


def run(args, restart):
    now = datetime.now(UTC)
    cycle = datetime.strptime(args.cycle, STAMP).replace(tzinfo=UTC) if args.cycle else latest(now)
    if cycle.hour % 6 or cycle > now:
        raise ValueError("Use a completed 00, 06, 12 or 18 UTC cycle")
    warm = args.warmup if not restart else 0
    start = cycle - timedelta(days=warm)
    N = args.grid or 32
    if restart:
        saved_n, start, global_utc = checkpoint(restart)
        if start > cycle and global_utc and datetime.fromisoformat(global_utc) < cycle:
            restart = background_for_cycle(restart, cycle)
            saved_n, start, global_utc = checkpoint(restart)
        if args.grid and args.grid != saved_n:
            raise ValueError("Restart grid does not match --grid")
        N = saved_n
    satellite = not args.no_goes
    last = cycle
    if satellite:
        elapsed = (now - cycle - timedelta(minutes=20)) / HOUR
        offset = (args.window_hours if args.cycle else min(9, 3 * int(elapsed // 3)))
        if offset > 0 and offset > elapsed:
            raise ValueError("The requested GOES window is not complete")
        last += max(0, offset) * HOUR
    if start > last:
        raise ValueError("Checkpoint comes after requested update")
    refresh = restart and start == cycle and (not global_utc or datetime.fromisoformat(global_utc) < cycle)
    if restart and start == last and args.watch and not refresh:
        return restart
    cached = ROOT / "analyses" / start.strftime(STAMP) / "era5-g19-g18" / "analysis.json"
    meta = arco_meta() if (warm and not cached.exists()) or (args.daily and start < cycle) else None
    stop = datetime.fromisoformat(meta[".zattrs"]["valid_time_stop_era5t"]).date() if meta else None
    if warm and stop and start.date() > stop:
        raise ValueError(f"ERA5T only available through {stop}. Choose an earlier start.")
    updates = list(plan(start, cycle, args.daily, stop, bool(restart)))
    if refresh:
        updates.insert(0, (cycle, "gfs"))
    window_start = max(start,cycle)
    if args.atmospheric_hours is not None:
        atmospheric_window(args.atmospheric_hours, window_start, last, args.gpu)
    for h in range(3, int((last-window_start)/HOUR)+1, 3):
        updates.append((window_start + h*HOUR, "goes"))
    if not satellite and any(s == "goes" for _, s in updates):
        raise ValueError("Satellite updates require GOES")
    inputs = [str(prepare(t, s, (19, 18) if satellite else (), meta)) for t, s in updates]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs" / f"{last:{STAMP}}-N{N}-{stamp}"
    out.mkdir(parents=True)
    # Cover the requested horizon from wall clock, including data latency and compilation.
    hours = args.hours
    if not args.cycle:
        lag = (datetime.now(UTC) - last) / HOUR
        if lag > 12:
            raise RuntimeError("Initialization went stale during preparation. Rerun with cached data.")
        hours += 3 * (1 + int(lag / 3)) + 3
    job = dict(N=N, hours=hours, gain=args.gain, weight=args.weight, analyses=inputs, julia=None if args.js else str(JULIA),
               restart=str(restart) if restart else None, out=str(out))
    if not args.js and not args.direct and args.gain > 0 and last > window_start:
        directory = ROOT / "analyses" / window_start.strftime(STAMP)
        if not any(directory.glob("*-g19-g18/analysis.json")):
            prepare(window_start, "goes")
        job["windowStart"] = window_start.isoformat()
    if args.atmospheric and "windowStart" in job:
        if N > 32:
            raise ValueError("The atmospheric adjoint uses N <= 32 for the checkpoint memory budget")
        job["atmospheric"] = str(ROOT / ("julia-gpu" if args.gpu else "julia-ad"))
        job["cudaAdjoint"] = args.gpu
        job["cloudOperator"] = args.cloud_operator
        job["atmosphericHours"] = args.atmospheric_hours or 3
        if args.reuse_correction:
            job["reuse"] = str(args.reuse_correction.resolve())
    elif args.atmospheric:
        print("No new GOES window. Skipping the atmospheric adjoint.", flush=True)
    (out / "job.json").write_text(json.dumps(job, indent=2))
    print(f"Output {out}", flush=True)
    subprocess.run(["node", str(HERE / "run.mjs"), str(out / "job.json")], cwd=HERE.parents[1], env=environment(), check=True)
    if satellite and not args.js:
        julia_forecast(out, args.gpu)
    export(out)
    state = out / "analysis.bin" if inputs else restart
    latest_path = ROOT / f"latest-N{N}.json"
    if not latest_path.exists() or datetime.fromisoformat(json.loads(latest_path.read_text())["valid"]) <= last:
        temp = latest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(run=str(out), checkpoint=str(state), valid=last.isoformat()), indent=2))
        temp.replace(latest_path)
    print(f"Forecast {out / 'forecast.nc'}\nMap {out / 'map.html'}\nRestart {state}", flush=True)
    return state


def update(args, restart):
    try:
        return run(args, restart)
    except (RequestException, PendingAnalysis) as error:
        if not args.watch:
            raise
        print(f"Waiting for input. Retrying in 15 minutes. {error}", flush=True)
        return restart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, choices=(16, 32, 64, 128))
    parser.add_argument("--cycle", help="Explicit UTC GFS cycle YYYYMMDDHH for a replay")
    parser.add_argument("--window-hours", type=int, choices=range(0,25,3), default=0,
                        help="Hours of GOES observations after the specified replay cycle")
    parser.add_argument("--direct", action="store_true", help="Use the latest mask without backward assimilation")
    parser.add_argument("--atmospheric", action="store_true", help="Reverse Julia atmospheric dynamics for 3 h by default")
    parser.add_argument("--cloud-operator", choices=("opacity", "random", "adjacent"), default="opacity",
                        help="CUDA atmospheric loss. Experimental operators require --atmospheric-hours.")
    parser.add_argument("--atmospheric-hours", type=int, choices=(3,6,12,24),
                        help="Fit every three-hourly image in the final N hours. Implies --gpu and --atmospheric.")
    parser.add_argument("--reuse-correction", type=Path, help="Replay a previous window directory with identical adjoint inputs")
    parser.add_argument("--hours", type=int, default=48)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--warmup", type=int, default=0, help="Days from the initial ERA5 analysis")
    initial.add_argument("--restart", type=Path)
    initial.add_argument("--resume", action="store_true", help="Use the last successful analysis at --grid")
    parser.add_argument("--daily", action="store_true", help="Add daily ERA5/GFS analyses during warm-up")
    parser.add_argument("--no-goes", action="store_true", help="Start directly from GFS without satellite data")
    parser.add_argument("--gain", type=float, default=0.35, help="Cloud adjustment strength, zero for a control")
    parser.add_argument("--weight", type=float, default=0.9, help="New global analysis weight after initialization")
    parser.add_argument("--watch", action="store_true", help="Poll every 15 minutes until interrupted")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA for cloud transport and the optional moist atmospheric adjoint")
    parser.add_argument("--js", action="store_true", help="Run the JavaScript/WebGPU baseline alone")
    args = parser.parse_args()
    if args.cloud_operator != "opacity" and args.atmospheric_hours is None:
        parser.error("Select --atmospheric-hours for an experimental cloud operator")
    if args.atmospheric_hours is not None:
        if args.direct or args.js or args.no_goes or not args.gain:
            parser.error("Atmospheric windows require GOES, Julia and a nonzero gain")
        args.atmospheric = True
        args.gpu = True
        if args.cycle and not args.window_hours:
            args.window_hours = args.atmospheric_hours
    if args.warmup < 0 or args.hours < 3 or args.hours % 3 or not all(0 <= w <= 1 for w in [args.gain, args.weight]):
        parser.error("Use nonnegative warm-up, 3-hour multiples and weights in [0,1]")
    if args.cycle and args.watch:
        parser.error("Watch is for live runs only")
    if args.reuse_correction and not (args.atmospheric and args.cycle and args.window_hours):
        parser.error("Reusing a correction requires --atmospheric and an explicit replay cycle and window")
    restart = args.restart.resolve() if args.restart else None
    if args.resume:
        restart = Path(json.loads((ROOT / f"latest-N{args.grid or 32}.json").read_text())["checkpoint"])
    while True:
        restart = update(args, restart)
        if not args.watch:
            break
        time.sleep(900)


if __name__ == "__main__":
    os.environ.update(environment())
    main()
