"""
procesar.py – Pérdida boscosa por provincia de RD
Fuente: Hansen/UMD Global Forest Change v1.13 (2001-2025)
Unidades: m² y km²
"""
import os, sys, json, warnings
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import mapping

warnings.filterwarnings("ignore")

AQUI = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(AQUI, "datos")
PROV_GPK = os.path.join(AQUI, "provincias.gpkg")

# Hansen v1.13, pérdida hasta 2025
VERSION = "GFC-2025-v1.13"
TILES = ["20N_080W", "20N_070W"]
EPSG_UTM = 32619  # UTM 19N para RD

# ─── utilidades ─────────────────────────────────────────────

def _ruta(capa, tile):
    return os.path.join(DATOS, f"Hansen_{VERSION}_{capa}_{tile}.tif")


def recortar(geom_utm):
    """Une los dos tiles sobre el recuadro de la provincia.
    Devuelve (lossyear, treecover, area_m2) como arrays 2D; fuera de la
    provincia el área es 0. El área de cada pixel depende de su latitud."""
    g = geom_utm.to_crs(epsg=4326)
    res = 0.00025  # grados por pixel (Hansen)
    o, s, e, n = g.total_bounds
    o, s = np.floor(o / res) * res, np.floor(s / res) * res
    e, n = np.ceil(e / res) * res, np.ceil(n / res) * res
    ancho, alto = int(round((e - o) / res)), int(round((n - s) / res))
    transform = from_origin(o, n, res, res)
    capas = {}
    for capa in ("lossyear", "treecover2000"):
        total = np.zeros((alto, ancho), dtype=np.uint8)
        for tile in TILES:
            with rasterio.open(_ruta(capa, tile)) as src:
                ventana = from_bounds(o, s, e, n, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=ventana, boundless=True, fill_value=0,
                               out_shape=(alto, ancho))
            total = np.maximum(total, arr)
        capas[capa] = total
    dentro = geometry_mask([mapping(x) for x in g.geometry], (alto, ancho),
                           transform, invert=True)
    lat = np.radians(n - res * (np.arange(alto) + 0.5))
    m_lat = 111132.92 - 559.82 * np.cos(2 * lat) + 1.175 * np.cos(4 * lat)
    m_lon = 111412.84 * np.cos(lat) - 93.5 * np.cos(3 * lat)
    area = (m_lat * res * m_lon * res)[:, None] * dentro
    return (np.where(dentro, capas["lossyear"], 0),
            np.where(dentro, capas["treecover2000"], 0), area)


def bosque_en(lossyear, treecover, anio):
    """Bosque que queda al final de `anio` (2000-2025): bosque de 2000
    (cobertura >= 25%) menos lo perdido hasta ese año. No suma rebrote."""
    return (treecover >= 25) & ((lossyear == 0) | (lossyear > anio - 2000))


def provincias():
    """Lee las provincias de RD."""
    gdf = gpd.read_file(PROV_GPK)
    if gdf.crs.to_epsg() != EPSG_UTM:
        gdf = gdf.to_crs(epsg=EPSG_UTM)
    # Normalizar nombre de columna
    col = None
    for c in gdf.columns:
        if c.upper() == "TOPONIMIA":
            col = c
            break
    if col is None:
        for c in gdf.columns:
            if "nombre" in c.lower() or "name" in c.lower():
                col = c
                break
    if col is None:
        col = gdf.columns[0]
    gdf = gdf.rename(columns={col: "PROVINCIA"})
    return gdf


def estadisticas_provincia(lossyear, treecover, area_m2, nombre):
    """Estadísticas de pérdida boscosa (áreas en km² y m²)."""
    bosque = treecover >= 25
    area_bosque = float(area_m2[bosque].sum())
    por_pix = np.bincount(lossyear[bosque], weights=area_m2[bosque], minlength=26)
    por_anio = {2000 + a: {"km2": round(float(por_pix[a]) / 1e6, 4),
                           "m2": int(round(por_pix[a]))} for a in range(1, 26)}
    total = float(por_pix[1:26].sum())
    return {
        "provincia": nombre,
        "bosque_2000_km2": round(area_bosque / 1e6, 4),
        "perdida_total_km2": round(total / 1e6, 4),
        "perdida_total_m2": int(round(total)),
        "pct_bosque_perdido": round(total / area_bosque * 100, 2) if area_bosque else 0,
        "por_anio": por_anio,
    }
