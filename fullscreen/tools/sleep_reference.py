"""Verified v35 offline data. Never look up species remotely or through a team roster."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

VERSION = "202612152018-v35"
RELATIVE = "patrol_data/datasets/pokemon_reference/v35/runtime"
SHA256 = {
    "textures.json": "744505b180d7a6a0536aeecfecaa27f02ffb5b14e3b5a7b28b0d354e5f3e71b1",
    "poses.json": "e2d73b01f0116b4341ccc48d0910448949a6b6c0fca7bee8c92eb2478589b57c",
    "drop_model.json": "f6e123f68a206e3423b2178ef10b382f1ae3c0533a00f5482e9d6bea69719e57",
    "field_poses.json": "465e77bcae5b2b35cebfb7afb3e6f5e25bbeee9ad0547ad01233c2ec391c5eb9",
    "gallery.json": "94b6d225df7faeceac8ef2a7d3b41899b30e809b1d179fcbfd553e6921f7b140",
    "species_index.json": "d8bc818d26c5732368d604f18882668400e6dbb9f221b9f4855d969cbec2b45c",
}
BUNDLE = hashlib.sha256(json.dumps(SHA256,sort_keys=True,separators=(",",":")).encode()).hexdigest()
HOME = Path(__file__).resolve().parents[1] / RELATIVE


def _verified(folder, name):
    p = Path(folder) / name
    if p.resolve() != p.absolute() or not p.is_file():
        raise ValueError("辨識資料缺檔或路徑不符 " + name)
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[name]:
        raise ValueError("辨識資料指紋不符 " + name)
    return raw


def check(folder):
    for name in SHA256:
        _verified(folder,name)
    return {"version":VERSION,"sha256":BUNDLE}


def freeze(source, destination):
    src, dest = Path(source)/RELATIVE, Path(destination)/RELATIVE
    if dest.resolve() != dest.absolute():
        raise ValueError("辨識資料快照路徑異常")
    dest.mkdir(exist_ok=False,parents=True)
    for name in SHA256:
        raw = _verified(src,name)
        with (dest/name).open("xb") as h:
            h.write(raw)
    check(src)
    return check(dest)


@lru_cache(maxsize=1)
def pack():
    # In a service job HOME is strictly relative to this snapshot. Read
    # verified bytes once. External changes cannot change an active payload.
    data = {name:json.loads(_verified(HOME,name)) for name in SHA256}
    if any(data[n]["data_version"]!=VERSION for n in ("gallery.json","species_index.json")):
        raise ValueError("外觀資料版本不符")
    return data


def index():
    return pack()["species_index.json"]["keys"]


def drop_rules():
    return pack()["drop_model.json"]


def identity():
    pack()
    return {"version":VERSION,"sha256":BUNDLE}


def prediction(key, pose, zoom, viewport=(3840,2400)):
    """World units to the chosen viewport. No fixed native width, no double scaling."""
    import math
    spec = index().get(key)
    w,h = viewport
    if (not spec or w <= 0 or h <= 0 or w*10 != h*16 or isinstance(zoom,bool)
            or not isinstance(zoom,(int,float)) or not math.isfinite(zoom) or zoom <= 0):
        return None
    px = h * zoom / 36
    size = (spec["width_u"],spec["height_u"])
    mode = spec["geometry_source"]
    if not all(size):
        size = spec["estimate_u"]
        if not all(size):
            return None
    def scale(dim,area):
        return {"width":round(px*dim[0],2),"height":round(px*dim[1],2),
                "contour":None if area is None else round(px*px*area,2)}
    pred = scale(size,spec["contour_u2"])
    pred.update(source=mode,ppu=round(px,5))
    obs = spec["pose"].get(pose)
    if obs:
        pred["pose"] = dict(scale((obs["w"],obs["h"]),obs["area"]),n=obs["n"],source=obs["source"])
    return pred
