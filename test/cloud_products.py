"""Independent host audit of archived fields. No model is run by this test."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np


def read(folder, name):
    a = np.fromfile(folder/f"{name}.f32", "<f4").astype(float)
    assert len(a) == 10242 and np.isfinite(a).all(), name
    return a


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(root, method=None):
    targets = {}
    count = 0
    prefix = "" if not method else "window-"+method
    for job in json.loads((root/"jobs.json").read_text()):
        folder = Path(job["out"])
        source = Path(job["restart"]).parent
        obs = read(folder,"goes")
        # Use the native Float64 areas. The WebGPU export rounds to Float32.
        with (folder/"sigma.dat").open("rb") as stream:
            c,e,v,k = map(int,np.fromfile(stream,"<i4",4))
            stream.seek(4*(15*e+13*c+9*v)+8*(k+1+c),1)
            area = np.fromfile(stream,"<f8",c)
        np.testing.assert_array_equal(area.astype("<f4"),read(folder,"area"))
        land = read(folder,"land").astype(bool)
        lat = read(folder,"latitude")
        lon = (read(folder,"longitude")+180)%360-180
        regions = dict(global_grid=area>0, land=land, water=~land,
                       pacific=~land & (lat>=-30) & (lat<=-10) & (lon>=-95) & (lon<=-75))
        info = json.loads((folder/"report.json").read_text())
        assert info["complete"] and not info["cycles"]
        for frame in info["frames"]:
            h = frame["h"]
            fields = [read(folder,f"cloud{name}-{h}") for name in ("Low","Mid","High","Cumulus","Deck")]
            np.testing.assert_allclose(sum(fields), read(folder,f"cloud-{h}"), atol=2e-6,rtol=1e-6)
            if h:
                t = datetime.fromisoformat(frame["utc"])
                target = read(folder,f"verify-{h}")
                np.testing.assert_array_equal(target,targets.setdefault(t,target))
            else:
                # Compare the resolved-only, post-nudge JS diagnostic at the cutoff.
                a = -np.expm1(-np.maximum(0,sum(fields[:3]))/0.04)
                err = np.average(abs(a-obs),weights=area*(obs>=0))
                ref = json.loads((source/"report.json").read_text())["cycles"][-1]["comparison"]["maeAfter"]
                assert abs(err-ref)<1e-6
                for op in ("opacity","random","adjacent"):
                    for component in ("resolved","shared"):
                        np.testing.assert_allclose(read(folder,f"image-julia_{op}_{component}-0"),
                            read(folder,f"image-js_{op}_{component}-0"),atol=1e-7)
        scores = rows(folder/prefix/"cloud-scores.csv")
        for row in scores:
            h,model = int(row["lead_hours"]), row["model"]
            truth = read(folder,f"verify-{h}") if h else obs
            valid = regions[row["region"]] & (obs>=0) & (truth>=0)
            assert valid.sum()==int(row["cells"])
            key = f"{model}-{h}" if method else f"image-{model}-{h}"
            x = obs if model=="persistence" else read(folder/prefix,key)
            assert np.all((x[valid]>=0)&(x[valid]<=1))
            d = x[valid]-truth[valid]
            w = area[valid]
            for metric,expected in [("mae",np.average(abs(d),weights=w)),("bias",np.average(d,weights=w)),
                                    ("rmse",np.sqrt(np.average(d*d,weights=w)))]:
                assert abs(float(row[metric])-expected)<1e-9,(metric,model,h)
            count += 1
        budgets = rows(folder/"budget.csv")
        assert len(budgets)==17*8*4
        for row in budgets:
            if row["region"]=="global_grid" and row["stage"]!="transport":
                assert abs(float(row["water_residual"])-float(row["clipped_water"]))<1e-10
            if row["stage"] in ("saturation","surface"):
                assert abs(float(row["enthalpy_residual"]))<1e-4
        assert len(rows(folder/"profiles.csv"))==18*7*48
    assert len(targets)==32
    assert count==(576 if method else 3672)
    print(f"{count} score rows independently checked on {len(targets)} unique verifying times")


if __name__ == "__main__":
    audit(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
