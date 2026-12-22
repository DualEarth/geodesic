"""Reproduce the paired GOES window experiment on the local Windows GPU.

The subcommands run in order. A solve uses only its background and in-window
masks. Only the score stage opens subsequent images. No stage publishes a
new live forecast or modifies the live restart pointer.
"""
import argparse
import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "scripts/forecast"))
from forecast import ROOT, UTC, STAMP, JULIA, environment, export, prepare

WINDOWS = (3, 6, 12, 24)
LEADS = tuple(range(3, 49, 3))
CASES = (18, 19, 20)
PROJECT = ROOT / "julia-gpu"


def cutoff(day):
    return datetime(2026, 12, day, tzinfo=UTC)


def run(*args):
    subprocess.run([str(a) for a in args], env=environment(), cwd=REPO, check=True)


def julia(*args):
    run(JULIA, "--startup-file=no", "--heap-size-hint=1800M", f"--project={PROJECT}", *args)


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2))


def controls(root):
    for day in CASES:
        start = cutoff(day) - timedelta(days=1)
        folder = root / str(day) / "control"
        if (folder / "job.json").exists():
            raise FileExistsError(f"Choose a fresh output directory for {folder}")
        inputs = [prepare(start + timedelta(hours=h), "goes" if h else "gfs") for h in range(0,25,3)]
        job = dict(N=32, analyses=list(map(str, inputs)), restart=None, hours=48, out=str(folder),
                   julia=str(JULIA), windowStart=start.isoformat(), captureHours=WINDOWS)
        write_json(folder / "job.json", job)
        run("node", "scripts/forecast/run.mjs", folder / "job.json")


def solve(root):
    # Limit the lifetime of CUDA and Enzyme caches to one forecast date.
    for day in CASES:
        folders = [root / str(day) / "control" / "starts" / str(h) for h in WINDOWS]
        for folder in folders:
            hours = int(folder.name)
            if (folder / "observed.f32").stat().st_size != (hours // 3) * 10242 * 4:
                raise ValueError(f"Incorrect observation count in {folder}")
        # The 256-step solve has the highest peak memory demand. Give it
        # a fresh process instead of retaining the shorter runs' caches.
        for batch in (folders[:-1], folders[-1:]):
            julia("scripts/forecast/atmospheric.jl", "--gpu", "--free", *batch)


def prepare_jobs(root):
    jobs = []
    for day in CASES:
        base = root / str(day) / "control"
        control = json.loads((base / "job.json").read_text())
        for h in WINDOWS:
            out = base.parent / f"{h}h"
            source = base / "starts" / str(h)
            job = dict(N=control["N"], hours=48, julia=str(JULIA), out=str(out),
                       windowStart=control["windowStart"], analyses=control["analyses"][-(h//3):],
                       restart=str(source / "background.bin"), prepared=str(base),
                       atmospheric=str(PROJECT), cudaAdjoint=True, atmosphericHours=h)
            write_json(out / "job.json", job)
            jobs.append(job)
            # The same serialized restart, posterior and nudges, with no
            # atmospheric increment. This controls for restart sensitivity.
            zero = dict(job, atmospheric=None, out=str(out / "zero"))
            write_json(out / "zero" / "job.json", zero)
            jobs.append(zero)
    write_json(root / "replay.json", jobs)
    return jobs


def replay(root):
    jobs = prepare_jobs(root)
    for job in jobs:
        folder = Path(job["restart"]).parent
        for name in ("adjusted.f64", "atmospheric_scans.csv", "julia-free.f32"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        if (folder / "julia-free.f32").stat().st_size != 16*4*(10*job["N"]**2+2):
            raise ValueError(f"Incomplete Julia forecast in {folder}")
    run("node", "scripts/forecast/run.mjs", root / "replay.json")


def paths(root):
    for day in CASES:
        for h in (0, *WINDOWS):
            yield day, h, root / str(day) / (f"{h}h" if h else "control")


def forecast_dirs(root):
    for _, h, folder in paths(root):
        yield folder
        if h:
            yield folder / "zero"


def predict(root):
    folders = list(forecast_dirs(root))
    for day, h, folder in paths(root):
        report = json.loads((folder / "report.json").read_text())
        if not report.get("complete") or datetime.fromisoformat(report["start"]) != cutoff(day):
            raise ValueError(f"Wrong forecast start in {folder}")
        if h:
            source = folder.parent / "control" / "starts" / str(h)
            shutil.copyfile(source / "julia-free.f32", folder / "julia-free.f32")
            zero = json.loads((folder / "zero/report.json").read_text())
            if (not zero.get("complete") or zero["start"] != report["start"]
                    or zero["restart"] != report["restart"]):
                raise ValueError(f"Different replay controls in {folder}")
    run("node", "scripts/forecast/bridge.mjs", *folders)
    julia("benchmark.jl", "--gpu", *folders)
    for folder in folders:
        if folder.name == "zero":
            continue
        export(folder)
        run(sys.executable, "-B", "test/forecast_products.py", folder)


def scan(t):
    base = ROOT / "analyses" / t.strftime(STAMP)
    for name in ("goes","gfs","era5"):
        header = base / f"{name}-g19-g18" / "analysis.json"
        if header.is_file():
            break
    else:
        header = prepare(t, "goes")
    meta = json.loads(header.read_text())
    if datetime.fromisoformat(meta["date"]) != t or len(meta["observations"]) != 2:
        raise ValueError(f"Invalid GOES pair at {t}")
    return meta["observations"]


def score(root):
    folders = list(forecast_dirs(root))
    for day in CASES:
        end = cutoff(day)
        last_input = max(datetime.fromisoformat(o["end"]) for o in scan(end))
        for lead in LEADS:
            target = scan(end+timedelta(hours=lead))
            if min(datetime.fromisoformat(o["start"]) for o in target) <= last_input:
                raise ValueError("A held-out scan overlaps the analysis window")
    run("node", "scripts/forecast/bridge.mjs", "--verify", *folders)
    julia("benchmark.jl", "--verify", *folders)
    summarize(root)

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def csv_output(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(root):
    """The unit of comparison is one cutoff and one forecast lead."""
    all_scores = {}
    fits = []
    for day,h,folder in paths(root):
        control = folder.parent / "control"
        same = ["goes.f32", "smoothed.f32", "history.json", "area.f32"]
        same.extend(f"verify-{lead}.f32" for lead in LEADS)
        for name in same:
            if (control / name).read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"Mismatched {name} in {folder}")
            if h and (folder / "zero" / name).read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"Mismatched zero-control {name} in {folder}")
        if h:
            report = json.loads((folder / "report.json").read_text())
            window = report["window"]
            selected = window["replay"]["selected"]
            baseline = window["replay"]["trials"][0]
            zero = json.loads((folder / "zero/report.json").read_text())
            if abs(zero["cycles"][-1]["comparison"]["maeAfter"]-baseline["after"]) > 1e-6:
                raise ValueError(f"Zero replay changed on rerun in {folder}")
            for r in rows(folder / "zero/scores.csv"):
                all_scores[r["model"]+"_zero",h,day,int(r["hours"])] = r
            diagnostics = rows(folder / "window" / "atmospheric_scans.csv")
            expected = list(range(3-h,1,3))
            if [int(r["hours_from_cutoff"]) for r in diagnostics] != expected:
                raise ValueError(f"Missing or unordered observations in {folder}")
            if len(selected["scans"]) != h//3 or len(report["cycles"]) != h//3:
                raise ValueError("Incomplete WebGPU replay")
            source_masks = (control / "window/masks.f32").read_bytes()
            atmospheric_masks = (folder / "window/observed.f32").read_bytes()
            if atmospheric_masks != source_masks[-report["cells"]*4*(h//3):]:
                raise ValueError("The two assimilation passes used different masks")
            for cycle,trial,offset in zip(report["cycles"],selected["scans"],expected):
                t = cutoff(day)+timedelta(hours=offset)
                if datetime.fromisoformat(cycle["date"]) != t or datetime.fromisoformat(trial["utc"]) != t:
                    raise ValueError("Replay timestamps differ")
                if abs(cycle["comparison"]["maeAfter"]-trial["after"]) > 1e-6:
                    raise ValueError(f"Selected replay changed on rerun in {folder}")
            fit = rows(folder / "window/atmospheric.csv")[0]
            fits.append(dict(cutoff=cutoff(day).isoformat(), window_hours=h, images=h//3,
                             **fit, latest_before=diagnostics[-1]["mae_before"],
                             latest_after=diagnostics[-1]["mae_after"], scale=selected["scale"],
                             replay_zero=baseline["after"], replay_selected=selected["after"]))
        table = rows(folder / "scores.csv")
        for r in table:
            key = (r["model"],h,day,int(r["hours"]))
            if key in all_scores:
                raise ValueError(f"Duplicate row {key}")
            all_scores[key] = r
    summary,paired = [],[]
    for model in ("atmosphere", "js", "julia", "persistence", "stationary"):
        for h in ((0, *WINDOWS) if model in ("js","julia") else WINDOWS if model=="atmosphere" else (3,)):
            samples = []
            for day in CASES:
                for lead in LEADS:
                    row = all_scores[model,h,day,lead]
                    ref = all_scores[model,3,day,lead]
                    if row["cells"] != ref["cells"]:
                        raise ValueError("Different verification footprints")
                    delta = float(row["mae"]) - float(ref["mae"])
                    zero = all_scores.get((model+"_zero",h,day,lead)) if model in ("js","julia") else None
                    item = dict(cutoff=cutoff(day).isoformat(),window_hours=h,model=model,lead_hours=lead,
                                cells=int(row["cells"]),mae=float(row["mae"]),mae_change_vs_3h=delta,
                                zero_mae=float(zero["mae"]) if zero else "",
                                change_vs_zero=float(row["mae"])-float(zero["mae"]) if zero else "",
                                rmse=float(row["rmse"]),bias=float(row["bias"]),csi=float(row["csi"]))
                    samples.append(item)
                    paired.append(item)
            mean = statistics.fmean
            last = [r for r in samples if r["lead_hours"]==48]
            paired_zero = [r["change_vs_zero"] for r in samples if r["change_vs_zero"]!=""]
            entry = dict(model=model,window_hours=h,pairs=len(samples),
                         mae=mean(r["mae"] for r in samples),change_vs_3h=mean(r["mae_change_vs_3h"] for r in samples),
                         change_vs_zero=mean(paired_zero) if paired_zero else "",
                         mae_48h=mean(r["mae"] for r in last),bias=mean(r["bias"] for r in samples),
                         better_pairs=sum(r["mae_change_vs_3h"]<0 for r in samples))
            summary.append(entry)
            print(model,h,round(entry["mae"],7),round(entry["mae_48h"],7),entry["better_pairs"])
    csv_output(root / "window-fits.csv", fits)
    csv_output(root / "paired-leads.csv", paired)
    csv_output(root / "summary.csv", summary)


if __name__ == "__main__":
    os.environ.update(environment())
    parser = argparse.ArgumentParser(description=__doc__)
    stages = dict(controls=controls, solve=solve, replay=replay, predict=predict, score=score)
    parser.add_argument("folder", type=Path, help="New experiment directory under D:/hydrosphere/webgcm")
    parser.add_argument("--stage", choices=[*stages, "summarize"])
    args = parser.parse_args()
    root = args.folder.resolve()
    if ROOT.resolve() not in root.parents:
        parser.error(f"Use a directory inside {ROOT}")
    if args.stage == "summarize":
        summarize(root)
    else:
        for stage, action in stages.items():
            if not args.stage or args.stage == stage:
                action(root)
