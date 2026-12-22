"""Fetch analyses into a single pressure-level interchange format on D:."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import eccodes as grib
import netCDF4
import numcodecs
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("D:/hydrosphere/webgcm")
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
UTC = timezone.utc
STAMP = "%Y%m%d%H"
LEVELS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 250, 300,
          350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 925, 950, 975, 1000]
PROFILE = ("t", "q", "u", "v", "qc")
SURFACE = ("msl", "skin", "air", "ice")
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


class PendingAnalysis(RuntimeError):
    """The provider has not yet published the required observation."""


def get(url, **kwargs):
    response = SESSION.get(url, timeout=(15, 100), **kwargs)
    response.raise_for_status()
    return response


def fetch(url, path, size=None):
    if not path.exists() or (size and path.stat().st_size != size):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with get(url, stream=True) as r, tmp.open("wb") as dest:
            for block in r.iter_content(1024 * 1024):
                dest.write(block)
            expected = size or int(r.headers.get("Content-Length", 0))
        if expected and tmp.stat().st_size != expected:
            raise ValueError(f"Truncated download {url}")
        tmp.replace(path)
    return path


def gfs_url(date):
    return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{date:%Y%m%d}/{date:%H}/atmos/gfs.t{date:%H}z.pgrb2.1p00.f000"


def latest(now):
    cycle = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for lag in (0, 6, 12):
        date = cycle - timedelta(hours=lag)
        r = SESSION.head(gfs_url(date), timeout=20)
        if r.status_code == 200:
            return date
        if r.status_code not in (403, 404):
            r.raise_for_status()
    raise PendingAnalysis("No recent NOAA analysis found. Refusing stale initialization.")


def gfs(date, folder):
    url = gfs_url(date)
    names = {"prmsl": "msl", "t": "skin", "2t": "air", "ci": "ice"}
    data = {}
    with fetch(url, folder / "gfs.grib2").open("rb") as stream:
        while (msg := grib.codes_grib_new_from_file(stream)) is not None:
            try:
                def key(k):
                    return grib.codes_get(msg, k)
                name, kind, level = key("shortName"), key("typeOfLevel"), key("level")
                if kind == "isobaricInhPa" and level in LEVELS and name in ("t", "q", "u", "v", "clwmr", "icmr"):
                    field = (name, level)
                elif (kind == "surface" and name in ("t", "ci")) or (kind == "heightAboveGround" and name == "2t") or (kind == "meanSea" and name == "prmsl"):
                    field = names[name]
                else:
                    continue
                if (key("validityDate"), key("validityTime"), key("forecastTime")) != (int(date.strftime("%Y%m%d")), date.hour * 100, 0):
                    raise ValueError("Wrong GFS cycle or forecast lead")
                if (key("Ni"), key("Nj"), key("latitudeOfFirstGridPointInDegrees"), key("longitudeOfFirstGridPointInDegrees"), key("scanningMode")) != (360, 181, 90, 0, 0):
                    raise ValueError("Unexpected GFS grid")
                a = grib.codes_get_values(msg).reshape(181, 360)
                if key("bitmapPresent"):
                    a[a == key("missingValue")] = np.nan
                data[field] = a
            finally:
                grib.codes_release(msg)
    result = {k: data[k] for k in SURFACE}
    for name in PROFILE[:-1]:
        result[name] = np.stack([data[name, p] for p in LEVELS])
    result["qc"] = np.stack([data["clwmr", p] + data["icmr", p] if p >= 100 or p == 50
                             else np.zeros_like(data["msl"]) for p in LEVELS])
    return result, url


def arco_meta():
    meta = get(ARCO + "/.zmetadata").json()["metadata"]
    if meta["time/.zattrs"]["units"] != "hours since 1900-01-01 00:00:00":
        raise ValueError("ARCO time origin changed")
    return meta


def era5(date, folder, meta):
    hour = int((date - datetime(1900, 1, 1, tzinfo=UTC)).total_seconds() / 3600)
    def chunk(name, index):
        spec = meta[name + "/.zarray"]
        path = fetch(f"{ARCO}/{name}/{index}", folder / f"{name}.{index}.blosc")
        raw = numcodecs.get_codec(spec["compressor"]).decode(path.read_bytes())
        return np.frombuffer(raw, spec["dtype"]).reshape(spec["chunks"])
    if not (np.array_equal(chunk("latitude", "0"), np.arange(90, -90.1, -0.25)) and
            np.array_equal(chunk("longitude", "0"), np.arange(0, 360, 0.25))):
        raise ValueError("Unexpected ARCO coordinates")
    time_size = meta["time/.zarray"]["chunks"][0]
    if chunk("time", str(hour // time_size))[hour % time_size] != hour:
        raise ValueError("Wrong ARCO time")
    levels = list(chunk("level", "0"))
    idx = [levels.index(p) for p in LEVELS if p in levels]
    fields = dict(msl="mean_sea_level_pressure", skin="skin_temperature", air="2m_temperature",
                  ice="sea_ice_cover", t="temperature", q="specific_humidity",
                  u="u_component_of_wind", v="v_component_of_wind",
                  liquid="specific_cloud_liquid_water_content", frozen="specific_cloud_ice_water_content")
    def read(item):
        key, name = item
        if key in SURFACE:
            return key, chunk(name, f"{hour}.0.0")[0, ::4, ::4].copy()
        return key, chunk(name, f"{hour}.0.0.0")[0, idx, ::4, ::4].copy()
    with ThreadPoolExecutor(max_workers=3) as workers:
        result = dict(workers.map(read, fields.items()))
    result["qc"] = result.pop("liquid") + result.pop("frozen")
    return result, ARCO


def goes_file(date, folder, satellite):
    base = f"https://noaa-goes{satellite}.s3.amazonaws.com/"
    prefix = f"ABI-L2-ACMF/{date:%Y/%j/%H}/"
    listing = ET.fromstring(get(base, params={"list-type": "2", "prefix": prefix}).content)
    for entry in listing.findall("{*}Contents"):
        key = entry.findtext("{*}Key")
        if re.search(f"_G{satellite}_s{date:%Y%j%H}00", key):
            return fetch(base + key, folder / Path(key).name, int(entry.findtext("{*}Size")))
    raise PendingAnalysis(f"No GOES-{satellite} cloud mask near {date}")


def cloud_mask(file):
    # Forward geostationary projection onto ABI's x-sweep fixed grid.
    with netCDF4.Dataset(file) as ds:
        p = ds["goes_imager_projection"]
        a, b = p.semi_major_axis, p.semi_minor_axis
        h = p.perspective_point_height + a
        lat = np.deg2rad(np.linspace(90, -90, 721))[:, None]
        lon = np.deg2rad(np.arange(1440) / 4 - p.longitude_of_projection_origin)
        r = a / np.sqrt(1 - (1 - (b / a)**2) * np.sin(lat)**2)
        x = r * np.cos(lat) * np.cos(lon)
        y = r * np.cos(lat) * np.sin(lon)
        z = r * (b / a)**2 * np.sin(lat)
        sx = np.arctan2(y, np.hypot(h - x, z))
        sy = np.arctan2(z, h - x)
        def pixel(axis, angles):
            v = ds[axis]
            return np.rint((angles - v.add_offset) / v.scale_factor).astype(int).clip(0, len(v)-1)
        ij = pixel("y", sy), pixel("x", sx)
        ds.set_auto_maskandscale(False)
        bcm = ds["BCM"][:][ij]
        good = (ds["DQF"][:][ij] == 0) & (bcm <= 1) & (x > a * 0.4)
        # Average 16 samples per one-degree box and leave missing coverage explicit.
        def bins(v):
            v = np.roll(v[:-1], (2, 2), axis=(0, 1))
            return v.reshape(180, 4, 360, 4).sum(axis=(1, 3))
        count = bins(good)
        out = np.full((181, 360), -1., dtype="f4")
        np.divide(bins(bcm * good), count, out=out[:-1], where=count >= 8)
        return out, ds.time_coverage_start, ds.time_coverage_end


def prepare(date, source="gfs", satellites=(19, 18), meta=None):
    stamp = date.strftime(STAMP)
    folder = ROOT / "raw" / stamp
    name = source + "".join(f"-g{s}" for s in satellites)
    dest = ROOT / "analyses" / stamp / name
    header = dest / "analysis.json"
    if header.exists() and (dest / "fields.f32").exists():
        return header
    print(f"Preparing {stamp} {name}", flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    if source == "goes":
        data, url = {}, "ABI-L2-ACMF"
    else:
        data, url = gfs(date, folder) if source == "gfs" else era5(date, folder, meta)
        data["ice"] = np.nan_to_num(data["ice"], nan=0.)
    data["cloud"] = np.full((181, 360), -1., dtype="f4")
    observations = []
    for sat in satellites:
        file = goes_file(date, folder, sat)
        mask, start, end = cloud_mask(file)
        if abs((datetime.fromisoformat(start) - date).total_seconds()) > 120 or not (mask >= 0).any():
            raise ValueError(f"Invalid satellite input {file}")
        # Prefer the view closer to its sub-satellite longitude.
        use = (mask >= 0) & ((data["cloud"] < 0) | ((sat == 18) & (np.arange(360) < 254)))
        data["cloud"][use] = mask[use]
        observations.append(dict(file=file.name, start=start, end=end))
    fields = ["cloud"] if source == "goes" else [*SURFACE, *PROFILE, "cloud"]
    levels = LEVELS if source == "gfs" else [p for p in LEVELS if p not in (15, 40)]
    with (dest / "fields.f32.part").open("wb") as out:
        for k in fields:
            a = data[k]
            if a.shape != ((len(levels), 181, 360) if k in PROFILE else (181, 360)) or not np.isfinite(a).all():
                raise ValueError(f"Missing or malformed {k} at {date}")
            a.astype("<f4").tofile(out)
    (dest / "fields.f32.part").replace(dest / "fields.f32")
    header.write_text(json.dumps(dict(schema=1, date=date.isoformat(), source=source, url=url,
                                     observations=observations, levels=levels, fields=fields), indent=2))
    return header
