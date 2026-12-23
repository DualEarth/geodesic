"""Paired N32 cloud benchmark. Run each stage in order, all files under D."""
import argparse
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import statistics

from benchmark_windows import (CASES, LEADS, ROOT,
                               csv_output, cutoff, environment, julia, rows, run, scan, write_json)
from forecast import checkpoint


def folders(root):
    return [root / str(day) for day in CASES]


def webgpu(source, root):
    jobs = []
    for day, folder in zip(CASES, folders(root)):
        src = source / str(day) / "3h" / "analysis.bin"
        if checkpoint(src)[:2] != (32, cutoff(day)):
            raise ValueError(f"Wrong restart {src}")
        if folder.exists():
            raise FileExistsError(f"Use a fresh directory for {folder}")
        jobs.append(dict(N=32, analyses=[], restart=str(src), hours=48,
                         out=str(folder), cloudDiagnostics=True))
    write_json(root / "jobs.json", jobs)
    run("node", "scripts/forecast/run.mjs", root / "jobs.json")
    run("node", "test/forecast_fixture.mjs", "--inputs-only", *folders(root))


def check_restarts(source, root):
    for day, folder in zip(CASES, folders(root)):
        base = source / str(day) / "3h"
        info = json.loads((folder / "report.json").read_text())
        if (not info["complete"] or info["cycles"] or
                Path(info["restart"]).resolve() != (base / "analysis.bin").resolve() or
                checkpoint(folder / "analysis.bin")[:2] != (32, cutoff(day))):
            raise ValueError(f"Incorrect shared start {folder}")
        if [f["h"] for f in info["frames"]] != [0, *LEADS]:
            raise ValueError("Incomplete WebGPU trajectory")
        for frame in info["frames"]:
            h = frame["h"]
            if datetime.fromisoformat(frame["utc"]) != cutoff(day)+timedelta(hours=h):
                raise ValueError("Wrong frame time")
            name = f"cloud-{h}.f32"
            if (base / name).read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"WebGPU restart changed {day} +{h}")
    run("node", "test/cloud_restart.mjs", *folders(root))


def verify(source, root):
    check_restarts(source, root)
    for day, folder in zip(CASES, folders(root)):
        base = source / str(day) / "3h"
        start = cutoff(day)
        end = max(datetime.fromisoformat(o["end"]) for o in scan(start))
        for lead in LEADS:
            target = scan(start + timedelta(hours=lead))
            if min(datetime.fromisoformat(o["start"]) for o in target) <= end:
                raise ValueError("Scan overlaps initialization")
            for model in ("js_legacy", "julia_legacy", "julia_random_shared", "julia_adjacent_shared"):
                if (folder / f"image-{model}-{lead}.f32").stat().st_size != 4*10242:
                    raise ValueError("Finish all forecasts before verification")
        # Reuse the exact masks already verified by the window experiment.
        for name in ["goes.f32", *(f"verify-{h}.f32" for h in LEADS)]:
            data = (base / name).read_bytes()
            if len(data) != 4*10242:
                raise ValueError(f"Truncated mask {name}")
            (folder / name).write_bytes(data)
    julia("benchmark_cloud.jl", "--verify", *folders(root))
    summarize(root)


def window_scores(source, root, method):
    """Same earlier restart in both arms, distinct from the cutoff experiment."""
    for day, folder in zip(CASES, folders(root)):
        masks = source / str(day) / "control" / "starts" / "3" / "observed.f32"
        if masks.read_bytes() != (folder / "goes.f32").read_bytes():
            raise ValueError("The last GOES image differs between experiments")
        for h in LEADS:
            truth = f"verify-{h}.f32"
            if (folder / truth).read_bytes() != (source / str(day) / "3h" / truth).read_bytes():
                raise ValueError(f"Different target for {day} +{h}")
    julia("benchmark_cloud.jl", "--verify", f"--window={method}", *folders(root))
    table, fits = [], []
    for day, folder in zip(CASES, folders(root)):
        path = folder / f"window-{method}"
        fit, = rows(path / "fit.csv")
        if fit["method"] != method or float(fit["after"]) > float(fit["before"]):
            raise ValueError("Incorrect fitted operator")
        fits.append(dict(cutoff=cutoff(day).isoformat(), **fit))
        scores = rows(path / "cloud-scores.csv")
        by_key = {(r["region"], int(r["lead_hours"]),r["model"]):r for r in scores}
        if len(by_key) != 16*4*3:
            raise ValueError("Incomplete corrected forecast")
        for region in ("global_grid","water","land","pacific"):
            for h in LEADS:
                a,b = (by_key[region,h,arm] for arm in ("zero","corrected"))
                delta = float(b["mae"])-float(a["mae"])
                table.append(dict(cutoff=cutoff(day).isoformat(), region="GOES" if region=="global_grid" else region,
                                  lead_hours=h, zero_mae=a["mae"], corrected_mae=b["mae"], change=delta))
    csv_output(root/f"window-{method}-fits.csv", fits)
    csv_output(root/f"window-{method}-pairs.csv", table)
    for key in ("zero_mae","corrected_mae","change"):
        print(key, statistics.fmean(float(r[key]) for r in table if r["region"]=="GOES"))


def summarize(root):
    detail, budgets = [], []
    for day, folder in zip(CASES, folders(root)):
        entries = rows(folder / "cloud-scores.csv")
        if len(entries) != 17*4*18 or len({(r["lead_hours"],r["region"],r["model"]) for r in entries}) != len(entries):
            raise ValueError("Incomplete or duplicate score grid")
        for r in entries:
            if r["region"] == "global_grid":
                r["region"] = "GOES"
                if int(r["cells"]) != 4680:
                    raise ValueError("Verification footprint changed")
            detail.append(dict(cutoff=cutoff(day).isoformat(), **r))
        budget = rows(folder / "budget.csv")
        if len(budget) != 17*4*8:
            raise ValueError("Missing budget intervals")
        budgets.extend(dict(cutoff=cutoff(day).isoformat(), **r) for r in budget)
    groups = {}
    for row in detail:
        if int(row["lead_hours"]):
            groups.setdefault((row["region"],row["model"]),[]).append(row)
    summary = []
    for (region,model), sample in groups.items():
        if len(sample) != 48:
            raise ValueError("Unpaired leads")
        def mean(key, h=None):
            return statistics.fmean(float(r[key]) for r in sample if h is None or int(r["lead_hours"])==h)
        item = dict(region=region,model=model,pairs=len(sample),mae=mean("mae"),bias=mean("bias"),
                    mean_image_rmse=mean("rmse"),csi=mean("csi"),spatial_correlation=mean("spatial_correlation"),
                    observed=mean("observed"),predicted=mean("predicted"),mae_3h=mean("mae",3),
                    mae_24h=mean("mae",24),mae_48h=mean("mae",48))
        if not all(math.isfinite(x) for x in item.values() if isinstance(x,float)):
            raise ValueError("Invalid scores")
        summary.append(item)
        if region=="GOES":
            print(model,round(item["mae"],6),round(item["bias"],6),round(item["mae_48h"],6))
    # JS nudging uses resolved condensate. The frame includes cumulus and deck.
    # Preserve the original metric and show how the component choice affects it.
    comparison = []
    for day,folder in zip(CASES,folders(root)):
        job = json.loads((folder/"report.json").read_text())
        original = Path(job["restart"]).with_name("report.json")
        mae = json.loads(original.read_text())["cycles"][-1]["comparison"]["maeAfter"]
        at_zero = {row["model"]:float(row["mae"]) for row in detail if row["region"]=="GOES"
                   and row["cutoff"]==cutoff(day).isoformat() and row["lead_hours"]=="0"}
        if abs(at_zero["js_opacity_resolved"]-mae)>2e-5:
            raise ValueError("The JS resolved-only nudge disagrees with its reconstructed opacity")
        comparison.append(dict(cutoff=cutoff(day).isoformat(),js_nudge=mae,
                               resolved_smooth=at_zero["js_opacity_resolved"],
                               with_cumulus=at_zero["js_opacity_shared"],
                               full_frame=at_zero["js_legacy"],
                               random_shared=at_zero["js_random_shared"]))
    csv_output(root/"cutoff-comparison.csv",comparison)
    csv_output(root/"summary.csv",summary)
    csv_output(root/"paired-leads.csv",detail)
    csv_output(root/"budgets.csv",budgets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Original window experiment")
    parser.add_argument("root",type=Path,help="New experiment directory")
    parser.add_argument("--stage",choices=("webgpu","forecast","verify","summarize","window","window-scores"))
    parser.add_argument("--method",choices=("random","adjacent","opacity"),default="random")
    args = parser.parse_args()
    os.environ.update(environment())
    source,root = args.source.resolve(),args.root.resolve()
    if any(ROOT.resolve() not in p.parents for p in (source,root)) or source==root:
        parser.error("Supply two distinct directories under D:/hydrosphere/webgcm")
    if args.stage in (None,"webgpu"):
        webgpu(source,root)
    if args.stage in (None,"forecast"):
        check_restarts(source,root)
        julia("benchmark_cloud.jl",*folders(root))
    if args.stage in (None,"verify"):
        verify(source,root)
    if args.stage=="summarize":
        summarize(root)
    if args.stage=="window":
        julia("benchmark_cloud_window.jl",source,root,args.method,"--gpu")
    if args.stage in ("window","window-scores"):
        window_scores(source,root,args.method)
