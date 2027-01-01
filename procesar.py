"""
procesar.py – Pérdida boscosa por provincia de RD
Fuente: Hansen/UMD Global Forest Change v1.13 (2001-2025)
Unidades: m² y km²
"""
import os, sys, json, warnings
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping, box

warnings.filterwarnings("ignore")

AQUI = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(AQUI, "datos")
PROV_GPK = os.path.join(AQUI, "provincias.gpkg")

# Hansen v1.13, pérdida hasta 2025
VERSION = "GFC-2025-v1.13"
TILES = ["20N_080W", "20N_070W"]
EPSG_UTM = 32619  # UTM 19N para RD

# Resolución nativa ~30 m → tamaño de pixel en UTM
PIXEL_M = 30  # metros por lado
PIXEL_KM2 = (PIXEL_M ** 2) / 1e6  # km² por pixel
PIXEL_M2 = PIXEL_M ** 2  # m² por pixel

# ─── utilidades ─────────────────────────────────────────────

def _ruta(capa, tile):
    return os.path.join(DATOS, f"Hansen_{VERSION}_{capa}_{tile}.tif")


def recortar_provincia_tile(capa, tile, geom_4326):
    """Recorta un tile por la geometría (en EPSG:4326).
    Devuelve array 2D recortado, o None si no hay intersección."""
    ruta = _ruta(capa, tile)
    with rasterio.open(ruta) as src:
        # Verificar si la geometría intersecta el tile
        tile_bounds = box(*src.bounds)
        geom_bounds = box(*geom_4326.total_bounds)
        if not tile_bounds.intersects(geom_bounds):
            return None
        try:
            geoms = [mapping(g) for g in geom_4326.geometry]
            out_arr, out_transform = rio_mask(src, geoms, crop=True, nodata=0)
            return out_arr[0]
        except ValueError:
            return None


def recortar_provincia(capa, geom_utm):
    """Recorta una capa Hansen para una provincia, probando ambos tiles.
    Concatena resultados si la provincia cruza dos tiles."""
    prov_4326 = geom_utm.to_crs(epsg=4326)

    arrays = []
    for tile in TILES:
        arr = recortar_provincia_tile(capa, tile, prov_4326)
        if arr is not None and arr.size > 0:
            arrays.append(arr)

    if not arrays:
        return np.zeros((1, 1), dtype=np.uint8)

    # Si hay más de un tile, apilar las estadísticas pixel a pixel
    # Para estadísticas, solo necesitamos los píxeles, no su posición espacial
    return np.concatenate([a.ravel() for a in arrays])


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


def estadisticas_provincia(lossyear, treecover, nombre):
    """Calcula estadísticas de pérdida boscosa para una provincia.
    lossyear: array 1D con valores 1-25 (año de pérdida, 0 = sin pérdida)
    treecover: array 1D con % de cobertura arbórea en 2000
    """
    # Máscara de bosque en 2000 (cobertura ≥ 25%)
    bosque_2000 = treecover >= 25
    area_bosque_2000_km2 = float(np.sum(bosque_2000) * PIXEL_KM2)

    # Pérdida por año (solo en pixeles que eran bosque)
    perdida_en_bosque = lossyear.copy()
    perdida_en_bosque[~bosque_2000] = 0

    anios = list(range(1, 26))  # 1=2001 ... 25=2025
    perdida_por_anio = {}
    for a in anios:
        n = int(np.sum(perdida_en_bosque == a))
        perdida_por_anio[2000 + a] = {
            "pixeles": n,
            "km2": round(n * PIXEL_KM2, 4),
            "m2": n * PIXEL_M2,
        }

    total_perdida_px = sum(v["pixeles"] for v in perdida_por_anio.values())
    total_perdida_km2 = round(total_perdida_px * PIXEL_KM2, 4)
    pct = round(total_perdida_km2 / area_bosque_2000_km2 * 100, 2) if area_bosque_2000_km2 > 0 else 0

    return {
        "provincia": nombre,
        "bosque_2000_km2": round(area_bosque_2000_km2, 4),
        "perdida_total_km2": total_perdida_km2,
        "perdida_total_m2": total_perdida_px * PIXEL_M2,
        "pct_bosque_perdido": pct,
        "por_anio": perdida_por_anio,
    }


def recortar_para_mapa(geom_utm):
    """Recorta lossyear como array 2D para visualización (solo primer tile que tenga datos)."""
    prov_4326 = geom_utm.to_crs(epsg=4326)
    for tile in TILES:
        arr = recortar_provincia_tile("lossyear", tile, prov_4326)
        if arr is not None and arr.size > 0 and np.any(arr > 0):
            return arr
    # Fallback: primer tile con datos
    for tile in TILES:
        arr = recortar_provincia_tile("lossyear", tile, prov_4326)
        if arr is not None and arr.size > 0:
            return arr
    return np.zeros((10, 10), dtype=np.uint8)


def recortar_treecover_mapa(geom_utm):
    """Recorta treecover2000 como array 2D para visualización."""
    prov_4326 = geom_utm.to_crs(epsg=4326)
    for tile in TILES:
        arr = recortar_provincia_tile("treecover2000", tile, prov_4326)
        if arr is not None and arr.size > 0:
            return arr
    return np.zeros((10, 10), dtype=np.uint8)


def procesar_todas():
    """Procesa todas las provincias y devuelve estadísticas."""
    print("Leyendo provincias...")
    gdf = provincias()

    resultados = []
    for idx, row in gdf.iterrows():
        nombre = row["PROVINCIA"]
        print(f"  {nombre}...")
        geom = gpd.GeoDataFrame([row], crs=gdf.crs)

        ly_flat = recortar_provincia("lossyear", geom)
        tc_flat = recortar_provincia("treecover2000", geom)

        # Asegurar misma longitud (puede diferir ligeramente por recorte)
        min_len = min(len(ly_flat), len(tc_flat))
        ly_flat = ly_flat[:min_len]
        tc_flat = tc_flat[:min_len]

        stats = estadisticas_provincia(ly_flat, tc_flat, nombre)
        resultados.append(stats)

    return resultados, gdf


def generar_mapa(lossyear_2d, nombre, ax=None):
    """Genera un mapa de pérdida boscosa coloreado por año."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    else:
        fig = ax.figure

    data = lossyear_2d.astype(float)
    data[data == 0] = np.nan

    cmap = plt.cm.YlOrRd
    colors = [cmap(i / 25) for i in range(25)]
    cmap_custom = ListedColormap(colors)
    bounds = list(range(1, 27))
    norm = BoundaryNorm(bounds, cmap_custom.N)

    ax.imshow(data, cmap=cmap_custom, norm=norm, interpolation="nearest")
    ax.set_title(f"Pérdida boscosa – {nombre}\n(2001–2025)", fontsize=14, fontweight="bold")
    ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap_custom, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02,
                        ticks=[1, 5, 10, 15, 20, 25])
    cbar.ax.set_yticklabels(["2001", "2005", "2010", "2015", "2020", "2025"])
    cbar.set_label("Año de pérdida")

    return fig, ax


def generar_grafico_barras(stats, ax=None):
    """Gráfico de barras de pérdida por año en km²."""
    import matplotlib.pyplot as plt

    anios = sorted(stats["por_anio"].keys())
    valores = [stats["por_anio"][a]["km2"] for a in anios]

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    else:
        fig = ax.figure

    cmap = plt.cm.YlOrRd
    colors = [cmap(i / len(anios)) for i in range(len(anios))]

    ax.bar([str(a) for a in anios], valores, color=colors, edgecolor="none")
    ax.set_xlabel("Año")
    ax.set_ylabel("Pérdida (km²)")
    ax.set_title(f"Pérdida boscosa anual – {stats['provincia']}", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)

    ax.text(0.98, 0.95,
            f"Total: {stats['perdida_total_km2']:.2f} km²\n"
            f"Bosque 2000: {stats['bosque_2000_km2']:.2f} km²\n"
            f"Perdido: {stats['pct_bosque_perdido']:.1f}%",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    fig.tight_layout()
    return fig, ax


def generar_panel_comparativo(resultados, top_n=10, ax=None):
    """Gráfico de barras horizontales comparando provincias (top N por pérdida)."""
    import matplotlib.pyplot as plt

    ordenados = sorted(resultados, key=lambda x: x["perdida_total_km2"], reverse=True)[:top_n]
    nombres = [r["provincia"] for r in ordenados]
    valores = [r["perdida_total_km2"] for r in ordenados]

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    else:
        fig = ax.figure

    cmap = plt.cm.Reds
    colors = [cmap(0.3 + 0.7 * i / len(nombres)) for i in range(len(nombres))]
    colors.reverse()

    ax.barh(nombres[::-1], valores[::-1], color=colors, edgecolor="none")
    ax.set_xlabel("Pérdida total (km²)")
    ax.set_title(f"Top {top_n} provincias con mayor pérdida boscosa (2001–2025)",
                 fontsize=13, fontweight="bold")

    for i, (n, v) in enumerate(zip(nombres[::-1], valores[::-1])):
        ax.text(v + max(valores) * 0.01, i, f"{v:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    resultados, gdf = procesar_todas()

    # Guardar estadísticas
    out = os.path.join(AQUI, "estadisticas.json")
    def clean(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj

    with open(out, "w") as f:
        json.dump(clean(resultados), f, ensure_ascii=False, indent=2)
    print(f"\nEstadísticas guardadas en {out}")
