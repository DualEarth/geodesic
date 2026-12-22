"""Publish the native-cell fields and a standalone local map."""
from base64 import b64encode
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from netCDF4 import Dataset

FIELDS = {
    "temperature": ("Lowest-layer air temperature", "K"),
    "speed": ("Lowest-layer wind speed", "m s-1"),
    "mslp": ("Mean sea level pressure", "Pa"),
    "rain": ("Precipitation over preceding three hours", "mm"),
    "water": ("Column water vapor", "kg m-2"),
    "cloud": ("Cloud condensate path", "kg m-2"),
    "surfaceT": ("Surface skin temperature", "K"),
}


def lookup(lat, lon):
    # Nearest centers on the unit sphere, limiting the search to latitude bands.
    def vectors(y, x):
        y, x = np.deg2rad(y), np.deg2rad(x)
        return np.column_stack((np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)))
    center = vectors(lat, lon)
    y, x = np.mgrid[89.75:-90:-0.5, -179.75:180:0.5]
    result = np.empty(y.shape, dtype="<u4")
    width = 240 / np.sqrt(len(lat))
    for j in range(0, len(y), 4):
        r = slice(j, j+4)
        subset = np.flatnonzero(np.abs(lat - y[r].mean()) < width + 1)
        dots = vectors(y[r].ravel(), x[r].ravel()) @ center[subset].T
        result[r] = subset[dots.argmax(axis=1)].reshape(4, -1)
    return result


def export(out):
    report = json.loads((out / "report.json").read_text())
    if not report.get("complete"):
        raise ValueError("Incomplete integration")
    def read(key):
        a = np.fromfile(out / f"{key}.f32", dtype="<f4")
        if len(a) != report["cells"] or not np.isfinite(a).all():
            raise ValueError(f"Invalid data: {key}")
        return a
    frames = report["frames"]
    lat, lon = read("latitude"), read("longitude")
    payload = dict(N=report["N"], cells=len(lat), times=[f["utc"] for f in frames])
    def pack(a):
        return b64encode(a.tobytes()).decode("ascii")
    payload["index"] = pack(lookup(lat, lon))
    payload["land"] = pack(read("land"))
    with Dataset(out / "forecast.tmp", "w", format="NETCDF4") as ds:
        ds.title = "Experimental WebGCM fixed-SST forecast"
        ds.source = "Local GPU simulation. See report.json for observation provenance."
        ds.createDimension("time", len(frames))
        ds.createDimension("cell", len(lat))
        time = ds.createVariable("time", "f8", ("time",))
        time.units = "seconds since 1970-01-01 00:00:00 UTC"
        time[:] = [datetime.fromisoformat(f["utc"]).timestamp() for f in frames]
        for key, units in (("latitude","degrees_north"), ("longitude","degrees_east"), ("area","m2"), ("land","1")):
            v = ds.createVariable(key, "f4", ("cell",))
            v.units = units
            v[:] = read(key)
        if (out / "goes.f32").exists():
            v = ds.createVariable("goes_cloud_fraction", "f4", ("cell",), fill_value=-1.)
            v.units = "1"
            v.long_name = "GOES observed cloud fraction near initialization"
            v.coordinates = "latitude longitude"
            v[:] = read("goes")
            if (out / "fraction.f32").exists():
                frac = np.fromfile(out / "fraction.f32", "<f4").reshape(len(frames),len(lat))
                if not np.isfinite(frac).all() or frac.min() < -1e-5 or frac.max() > 1.00001:
                    raise ValueError("Invalid cloud forecast")
                frac[:, read("goes") < 0] = np.nan
                v = ds.createVariable("cloud_fraction", "f4", ("time","cell"),
                                      compression="zlib", fill_value=np.float32(np.nan))
                v.long_name = "Julia cloud fraction forecast over the initial GOES footprint"
                v.units = "1"
                v.coordinates = "latitude longitude"
                v[:] = frac
                payload["fraction"] = pack(frac)
        for key, (title, units) in FIELDS.items():
            data = np.stack([read(f"{key}-{f['h']}") if key != "rain" or f["h"]
                             else np.full(len(lat), np.nan, "<f4") for f in frames])
            var = ds.createVariable(key, "f4", ("time", "cell"), compression="zlib", complevel=1, fill_value=np.float32(np.nan))
            var.long_name, var.units, var.coordinates = title, units, "latitude longitude"
            var[:] = data
            payload[key] = pack(data)
    (out / "forecast.tmp").replace(out / "forecast.nc")
    template = Path(__file__).with_name("map.html").read_text(encoding="utf8")
    (out / "map.html").write_text(template.replace("/*DATA*/null", json.dumps(payload)), encoding="utf8")
