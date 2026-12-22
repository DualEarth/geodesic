"""Check a completed live GOES forecast and its two different checkpoints."""
from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/forecast"))
from forecast import checkpoint


def verify_cuda_increment(folder):
    """Check the actual serialized proposal that crosses into WebGPU."""
    with (folder / "atmosphere.dat").open("rb") as f:
        c, e, v, k = map(int, np.fromfile(f, "<i4", 4))
        # Skip the ten connectivity arrays from writeGrid in sigma.mjs.
        f.seek(4 * (15 * e + 13 * c + 9 * v), 1)
        ds = np.diff(np.fromfile(f, "<f8", k + 1))
        assert (ds > 0).all() and np.isclose(ds.sum(), 1)
        f.seek(-8 * (c + (3 * c + e) * k), 2)
        ps = np.fromfile(f, "<f8", c)
        theta = np.fromfile(f, "<f8", k * c).reshape(k, c)
        f.seek(8 * k * e, 1)
        q, qc = np.fromfile(f, "<f8").reshape(2, k, c)
    t1, q1, qc1 = np.fromfile(folder / "adjusted.f64", "<f8").reshape(3, k, c)
    np.testing.assert_array_equal(t1, theta)
    np.testing.assert_array_equal(qc1, qc)
    assert np.isfinite(q1).all() and (q1 >= 0).all()
    before, after, bound = np.loadtxt(folder / "atmospheric.csv", delimiter=",", skiprows=1)
    assert after <= before and 0 <= bound <= 0.02
    water = (q1 - q) * ds[:, None] * ps / 9.806
    np.testing.assert_allclose(water.sum(axis=0), 0, atol=1e-10)
    assert np.max(np.maximum(water, 0).sum(axis=0)) <= bound + 1e-10


def verify(run):
    report = json.loads((run / "report.json").read_text())
    assert report["complete"]
    replay = report.get("window",{}).get("replay")
    if replay:
        control = next(t for t in replay["trials"] if t["scale"] == 0)
        chosen = replay["selected"]
        final = report["cycles"][-1]["comparison"]
        assert chosen["before"] <= control["before"] and chosen["after"] <= control["after"]
        np.testing.assert_allclose([chosen["before"],chosen["after"]],
                                   [final["maeBefore"],final["maeAfter"]],atol=1e-6)
        if report["window"].get("adjoint", "").startswith("CUDA"):
            verify_cuda_increment(run / "window")
    frames = report["frames"]
    first, last = (datetime.fromisoformat(f["utc"]) for f in (frames[0],frames[-1]))
    assert checkpoint(run / "analysis.bin")[:2] == (report["N"],first)
    assert checkpoint(run / "end.bin")[:2] == (report["N"],last)
    assert (last - first).total_seconds() == (len(frames) - 1) * 10800
    with Dataset(run / "forecast.nc") as data:
        times = data["time"][:]
        np.testing.assert_array_equal(times, first.timestamp() + np.arange(len(frames))*10800)
        cloud = data["cloud_fraction"][:]
        assert cloud.shape == (len(frames),report["cells"])
        assert 0 < cloud[0].count() < report["cells"]
        observed = data["goes_cloud_fraction"][:]
        np.testing.assert_array_equal(cloud.mask,np.broadcast_to(observed.mask,cloud.shape))
        np.testing.assert_allclose(cloud[0].compressed(),observed.compressed(),atol=1e-6)
        assert 0 <= cloud.min() and cloud.max() <= 1
        rain = data["rain"][:]
        assert rain[0].count() == 0 and not rain[1:].mask.any()
        mean = np.average(rain[1:],axis=1,weights=data["area"][:].astype(np.float64))
        np.testing.assert_allclose(mean,[f["meanRainMm"] for f in frames[1:]],atol=1e-6)
        print(first, last, len(frames), "frames,",cloud[0].count(),"observed cells")
    assert "/*DATA*/null" not in (run / "map.html").read_text(encoding="utf8")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
