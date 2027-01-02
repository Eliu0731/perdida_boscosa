"""Altura de un punto leída del DEM (AWS Terrain Tiles, formato Terrarium, ~36 m)."""
import io, math, urllib.request
from functools import lru_cache
import numpy as np
from PIL import Image

Z = 12


@lru_cache(maxsize=256)
def _tile(x, y):
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png"
    with urllib.request.urlopen(url, timeout=60) as r:
        a = np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB"), dtype=float)
    return a[:, :, 0] * 256 + a[:, :, 1] + a[:, :, 2] / 256 - 32768


def altura(lon, lat, radio=4):
    """Máximo del DEM en un radio de unos 150 m (el punto de GeoNames no cae exacto en la cima)."""
    n = 2 ** Z
    px = (lon + 180) / 360 * n * 256
    py = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n * 256
    vals = [_tile(int(i // 256), int(j // 256))[int(j % 256), int(i % 256)]
            for i in np.arange(px - radio, px + radio + 1)
            for j in np.arange(py - radio, py + radio + 1)]
    return float(max(vals))
