"""
panel_perdida.py – Panel interactivo (ipywidgets) para Colab
Pérdida boscosa por provincia de República Dominicana
Hansen/UMD Global Forest Change v1.13 (2001–2025)
"""
import os, sys, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import ipywidgets as widgets
from IPython.display import display, clear_output, Image as IPImage

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from procesar import provincias, recortar, bosque_en, estadisticas_provincia
import capas_geo
from alturas import altura

# ─── datos globales ─────────────────────────────────────────

print("Cargando provincias...")
GDF = provincias()
NOMBRES = sorted(GDF["PROVINCIA"].unique())
print(f"  {len(NOMBRES)} provincias listas.\n")

# ─── paleta ─────────────────────────────────────────────────

CMAP = plt.cm.YlOrRd
COLORS_25 = [CMAP(i / 25) for i in range(25)]
CMAP_CUSTOM = ListedColormap(COLORS_25)
BOUNDS = list(range(1, 27))
NORM = BoundaryNorm(BOUNDS, CMAP_CUSTOM.N)


def _nf(v):
    """Formato numérico con separador de miles."""
    if v >= 1:
        return f"{v:,.2f}"
    return f"{v:,.4f}"


# ─── capas ──────────────────────────────────────────────────

DATOS_CAPAS = os.path.join(AQUI, "datos_capas")
CREDITO = "@elisaurysuárez"


def leer_capas(geom_utm, nombre, pueblos=0, picos=0, montanas=0, rios=False):
    """Devuelve las capas pedidas en lon/lat. Las alturas de los picos salen del DEM."""
    from pyproj import Transformer
    T = Transformer.from_crs(32619, 4326, always_xy=True)
    poli = geom_utm.geometry.union_all()
    c = dict(pueblos=[], picos=[], montanas=[], rios=[])
    if pueblos:
        c["pueblos"] = [(n, *T.transform(x, y)) for n, _, x, y in
                        capas_geo.pueblos(poli, DATOS_CAPAS, pueblos)]
    if picos:
        cand = []
        try:
            # todos los candidatos, y se ordenan por la altura del DEM
            for n, _, x, y in capas_geo.cimas(poli, DATOS_CAPAS, 50):
                lon, lat = T.transform(x, y)
                cand.append((altura(lon, lat), n, lon, lat))
        except Exception as e:
            print("  (DEM no disponible, sin picos:", repr(e)[:90], ")")
        c["picos"] = [(n, lon, lat, h) for h, n, lon, lat in sorted(cand, reverse=True)[:picos]]
    if montanas:
        c["montanas"] = [(n, *T.transform(x, y)) for n, x, y in
                         capas_geo.montanas(poli, DATOS_CAPAS, montanas)]
    if rios:
        c["rios"] = [np.column_stack(T.transform(l[:, 0], l[:, 1])) for l in
                     capas_geo.rios(poli, DATOS_CAPAS, nombre)]
    return c


def dibujar_capas(ax, c):
    from matplotlib import patheffects as pe
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]

    def rotulo(x, y, texto, **kw):
        ax.annotate(texto, (x, y), xytext=(4, 3), textcoords="offset points",
                    fontsize=8, path_effects=halo, zorder=6, **kw)

    for l in c["rios"]:
        ax.plot(l[:, 0], l[:, 1], color="#2b7bba", linewidth=0.9, zorder=3)
    for n, x, y in c["pueblos"]:
        ax.plot(x, y, "o", color="black", markersize=4, zorder=5)
        rotulo(x, y, n)
    for n, x, y, h in c["picos"]:
        ax.plot(x, y, "^", color="#6b3e26", markersize=7, zorder=5)
        rotulo(x, y, f"{n}\n{h:,.0f} m", color="#6b3e26")
    for n, x, y in c["montanas"]:
        ax.text(x, y, n, fontsize=9, style="italic", ha="center", color="#333",
                path_effects=halo, zorder=6)


# ─── panel ──────────────────────────────────────────────────

def _ver(fig, ruta=None):
    """Guarda la figura y la enseña como imagen (plt.show() no muestra nada con Agg)."""
    ruta = ruta or os.path.join(tempfile.gettempdir(), "perdida_vista.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(IPImage(filename=ruta, width=1100))


def mostrar_provincia(provincia, anio=2025, pueblos=0, picos=0, montanas=0, rios=False,
                      titulo="", autor=CREDITO, salida=None, progreso=None):
    """Genera mapa + gráfico + estadísticas de una provincia."""
    import geopandas as gpd

    row = GDF[GDF["PROVINCIA"] == provincia]
    geom = row.copy()

    P = progreso or (lambda f, t="": None)
    print(f"Procesando {provincia}...")
    P(0.15, "Recortando los datos de bosque…")

    ly_2d, tc_2d, area = recortar(geom)
    stats = estadisticas_provincia(ly_2d, tc_2d, area, provincia)
    queda = bosque_en(ly_2d, tc_2d, anio)
    queda_km2 = float(area[queda].sum()) / 1e6

    P(0.45, "Leyendo las capas…")
    capas = leer_capas(geom, provincia, pueblos, picos, montanas, rios)
    P(0.7, "Dibujando…")

    # Límite de la provincia, en las mismas coordenadas que los rásteres
    limite = geom.to_crs(epsg=4326)
    res = 0.00025
    o, s, e, n = limite.total_bounds
    ext = (np.floor(o / res) * res, np.ceil(e / res) * res,
           np.floor(s / res) * res, np.ceil(n / res) * res)
    aspecto = 1 / np.cos(np.radians((s + n) / 2))

    def dibujar_limite(ax):
        limite.boundary.plot(ax=ax, color="black", linewidth=1.1, aspect=None)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect(aspecto)

    # ── figura con 3 paneles ──
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.3, wspace=0.3)

    # 1) Mapa de pérdida
    ax_mapa = fig.add_subplot(gs[0, 0])
    data = ly_2d.astype(float)
    data[data == 0] = np.nan
    ax_mapa.imshow(data, cmap=CMAP_CUSTOM, norm=NORM, interpolation="nearest",
                   extent=ext)
    dibujar_limite(ax_mapa)
    dibujar_capas(ax_mapa, capas)
    ax_mapa.set_title(f"Pérdida boscosa – {provincia}\n(2001–2025)",
                      fontsize=14, fontweight="bold")
    ax_mapa.axis("off")
    sm = plt.cm.ScalarMappable(cmap=CMAP_CUSTOM, norm=NORM)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_mapa, fraction=0.03, pad=0.02,
                        ticks=[1, 5, 10, 15, 20, 25])
    cbar.ax.set_yticklabels(["2001", "2005", "2010", "2015", "2020", "2025"])
    cbar.set_label("Año de pérdida")

    # 2) Bosque que queda en el año elegido
    ax_cob = fig.add_subplot(gs[0, 1])
    tc_vis = np.where(queda, tc_2d.astype(float), np.nan)
    ax_cob.imshow(tc_vis, cmap="Greens", vmin=0, vmax=100, interpolation="nearest",
                  extent=ext)
    dibujar_limite(ax_cob)
    dibujar_capas(ax_cob, capas)
    ax_cob.set_title(f"Bosque en {anio}: {_nf(queda_km2)} km²\n{provincia}",
                     fontsize=14, fontweight="bold")
    ax_cob.axis("off")
    sm2 = plt.cm.ScalarMappable(cmap=plt.cm.Greens,
                                norm=plt.Normalize(0, 100))
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, ax=ax_cob, fraction=0.03, pad=0.02)
    cbar2.set_label("Cobertura en 2000 (%)")

    # 3) Gráfico de barras
    ax_bar = fig.add_subplot(gs[1, :])
    anios = sorted(stats["por_anio"].keys())
    valores = [stats["por_anio"][a]["km2"] for a in anios]
    colors = [CMAP(i / len(anios)) for i in range(len(anios))]
    ax_bar.bar([str(a) for a in anios], valores, color=colors, edgecolor="none")
    ax_bar.set_xlabel("Año", fontsize=12)
    ax_bar.set_ylabel("Pérdida (km²)", fontsize=12)
    ax_bar.set_title(f"Pérdida boscosa anual – {provincia}", fontsize=13, fontweight="bold",
                     pad=40)
    ax_bar.tick_params(axis="x", rotation=45)

    # Caja de estadísticas: fuera del gráfico, entre el título y las barras
    txt = (f"Bosque en 2000: {_nf(stats['bosque_2000_km2'])} km²   |   "
           f"Pérdida total: {_nf(stats['perdida_total_km2'])} km² "
           f"({stats['perdida_total_m2']:,} m²)   |   "
           f"Perdido: {stats['pct_bosque_perdido']:.1f}%")
    ax_bar.text(0.5, 1.03, txt, transform=ax_bar.transAxes,
                ha="center", va="bottom", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", ec="gray"))

    if titulo:
        fig.suptitle(titulo, fontsize=18, fontweight="bold", y=0.96)

    # Créditos
    fuentes = "Datos: Hansen/UMD/Google/USGS/NASA – Global Forest Change v1.13 (2001–2025)"
    if pueblos or picos or montanas:
        fuentes += " · GeoNames"
    if rios:
        fuentes += " · OpenStreetMap"
    if picos:
        fuentes += " · AWS Terrain Tiles"
    fig.text(0.5, 0.01, fuentes + (f"  |  {autor}" if autor else ""),
             ha="center", fontsize=9, color="gray")

    _ver(fig, salida)

    # Tabla resumen
    print(f"\n{'─'*50}")
    print(f"  {provincia}")
    print(f"{'─'*50}")
    print(f"  Bosque en 2000:      {_nf(stats['bosque_2000_km2'])} km²")
    print(f"  Bosque en {anio}:      {_nf(queda_km2)} km²")
    print(f"  Pérdida total:       {_nf(stats['perdida_total_km2'])} km²")
    print(f"                       {_nf(stats['perdida_total_m2'])} m²")
    print(f"  Porcentaje perdido:  {stats['pct_bosque_perdido']:.1f}%")
    print(f"{'─'*50}")

    # Top 5 años con más pérdida
    top5 = sorted(stats["por_anio"].items(), key=lambda x: x[1]["km2"], reverse=True)[:5]
    print("  Top 5 años con más pérdida:")
    for a, v in top5:
        print(f"    {a}: {_nf(v['km2'])} km² ({_nf(v['m2'])} m²)")
    print()


def comparar_provincias():
    """Genera comparación entre todas las provincias."""
    import geopandas as gpd

    print("Procesando todas las provincias para comparación...")
    resultados = []

    for nombre in NOMBRES:
        row = GDF[GDF["PROVINCIA"] == nombre]
        geom = row.copy()

        stats = estadisticas_provincia(*recortar(geom), nombre)
        resultados.append(stats)
        print(f"  {nombre}: {stats['perdida_total_km2']:.2f} km²")

    # Top 10 por pérdida absoluta
    ordenados = sorted(resultados, key=lambda x: x["perdida_total_km2"], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # Panel izquierdo: top 10 por km²
    top10 = ordenados[:10]
    nombres = [r["provincia"] for r in top10]
    vals = [r["perdida_total_km2"] for r in top10]
    colors = [plt.cm.Reds(0.3 + 0.7 * i / 10) for i in range(10)]
    colors.reverse()
    ax1.barh(nombres[::-1], vals[::-1], color=colors)
    ax1.set_xlabel("Pérdida total (km²)")
    ax1.set_title("Top 10 – Mayor pérdida boscosa (km²)", fontweight="bold")
    for i, v in enumerate(vals[::-1]):
        ax1.text(v + max(vals) * 0.01, i, f"{v:.2f}", va="center", fontsize=9)

    # Panel derecho: top 10 por %
    ord_pct = sorted(resultados, key=lambda x: x["pct_bosque_perdido"], reverse=True)[:10]
    nombres_p = [r["provincia"] for r in ord_pct]
    vals_p = [r["pct_bosque_perdido"] for r in ord_pct]
    colors_p = [plt.cm.Oranges(0.3 + 0.7 * i / 10) for i in range(10)]
    colors_p.reverse()
    ax2.barh(nombres_p[::-1], vals_p[::-1], color=colors_p)
    ax2.set_xlabel("% de bosque perdido")
    ax2.set_title("Top 10 – Mayor % de bosque perdido", fontweight="bold")
    for i, v in enumerate(vals_p[::-1]):
        ax2.text(v + max(vals_p) * 0.01, i, f"{v:.1f}%", va="center", fontsize=9)

    fig.suptitle("Comparación de pérdida boscosa entre provincias (2001–2025)",
                 fontsize=15, fontweight="bold", y=1.02)
    fig.text(0.5, -0.02,
             "Datos: Hansen/UMD/Google/USGS/NASA – Global Forest Change v1.13  |  @elisaurysuárez",
             ha="center", fontsize=9, color="gray")
    fig.tight_layout()
    _ver(fig)

    # Tabla completa
    print(f"\n{'─'*80}")
    print(f"  {'Provincia':<30} {'Bosque 2000 (km²)':>18} {'Pérdida (km²)':>15} {'%':>8}")
    print(f"{'─'*80}")
    for r in ordenados:
        print(f"  {r['provincia']:<30} {_nf(r['bosque_2000_km2']):>18} "
              f"{_nf(r['perdida_total_km2']):>15} {r['pct_bosque_perdido']:>7.1f}%")
    print(f"{'─'*80}")

    total_bosque = sum(r["bosque_2000_km2"] for r in resultados)
    total_perd = sum(r["perdida_total_km2"] for r in resultados)
    pct_total = total_perd / total_bosque * 100 if total_bosque > 0 else 0
    print(f"  {'TOTAL NACIONAL':<30} {_nf(total_bosque):>18} "
          f"{_nf(total_perd):>15} {pct_total:>7.1f}%")
    print()


def crear_panel(carpeta="salidas_perdida"):
    """Panel interactivo: elegir provincia, año y capas, y pulsar «Generar mapa»."""
    import traceback
    os.makedirs(carpeta, exist_ok=True)
    est = {"description_width": "120px"}
    ancho = lambda: widgets.Layout(width="440px")
    opciones = [(n.title().replace(" De ", " de "), n) for n in NOMBRES]

    dd = widgets.Dropdown(options=opciones, description="Provincia", layout=ancho(), style=est)
    anio = widgets.IntSlider(value=2025, min=2000, max=2025, description="Bosque en",
                             layout=ancho(), style=est)
    t_tit = widgets.Text(description="Título", placeholder="opcional", layout=ancho(), style=est)
    t_aut = widgets.Text(value=CREDITO, description="Elaboración", layout=ancho(), style=est)

    casilla = lambda n: widgets.Checkbox(value=False, description=n, indent=False,
                                         layout=widgets.Layout(width="120px"))
    cuantos = lambda v, m: widgets.BoundedIntText(value=v, min=1, max=m, description="cuántos",
                                                  layout=widgets.Layout(width="140px"),
                                                  style={"description_width": "60px"})
    cb_pue, cb_pic, cb_mon, cb_rio = (casilla(n) for n in ("Pueblos", "Picos", "Montañas", "Ríos"))
    n_pue, n_pic = cuantos(6, 20), cuantos(4, 15)
    capas = widgets.VBox([
        widgets.HTML("<span style='color:#555'>Capas opcionales:</span>"),
        widgets.HBox([cb_pue, n_pue, cb_pic, n_pic]),
        widgets.HBox([cb_mon, cb_rio])])

    cb_desc = widgets.Checkbox(value=True, description="Descargar al terminar", indent=False)
    b_gen = widgets.Button(description="Generar mapa", button_style="primary", icon="map",
                           layout=widgets.Layout(width="200px"))
    b_comp = widgets.Button(description="Comparar todas", button_style="info", icon="bar-chart",
                            layout=widgets.Layout(width="200px"))
    barra = widgets.FloatProgress(value=0, min=0, max=1, description="Progreso",
                                  layout=widgets.Layout(width="520px"), style=est)
    etq = widgets.HTML("En espera")
    out = widgets.Output()
    hist = widgets.Dropdown(options=[], description="Ya generados",
                            layout=widgets.Layout(width="520px"), style=est)
    b_desc = widgets.Button(description="Descargar", icon="download")

    def prog(f, t=""):
        barra.value = f
        etq.value = f"<b>{int(f * 100)} %</b> · {t}"

    def descargar(ruta):
        try:
            from google.colab import files
            files.download(ruta)
        except ImportError:
            print("El archivo queda en", os.path.abspath(ruta))

    def refrescar():
        hist.options = sorted(f for f in os.listdir(carpeta) if f.endswith(".png"))

    def ejecutar(tarea):
        b_gen.disabled = b_comp.disabled = True
        barra.bar_style = "info"
        prog(0.05, "Iniciando…")
        with out:
            clear_output(wait=True)
            try:
                tarea()
                barra.bar_style = "success"
                prog(1.0, "Listo")
            except Exception:
                barra.bar_style = "danger"
                etq.value = "Falló (ver el detalle abajo)"
                traceback.print_exc()
        b_gen.disabled = b_comp.disabled = False

    def una():
        nombre = f"perdida_{dd.value}_{anio.value}.png".replace(" ", "_").lower()
        salida = os.path.join(carpeta, nombre)
        mostrar_provincia(dd.value, anio.value,
                          pueblos=n_pue.value if cb_pue.value else 0,
                          picos=n_pic.value if cb_pic.value else 0,
                          montanas=3 if cb_mon.value else 0,
                          rios=cb_rio.value, titulo=t_tit.value.strip(),
                          autor=t_aut.value.strip(), salida=salida, progreso=prog)
        refrescar()
        hist.value = nombre
        if cb_desc.value:
            descargar(salida)

    b_gen.on_click(lambda _: ejecutar(una))
    b_comp.on_click(lambda _: ejecutar(comparar_provincias))

    def redescargar(_):
        with out:
            if hist.value:
                descargar(os.path.join(carpeta, hist.value))
    b_desc.on_click(redescargar)
    refrescar()

    cabecera = widgets.HTML(
        "<h3>Pérdida boscosa por provincia</h3><div style='color:#555'>Elige la provincia, "
        "el año y las capas, y pulsa <b>Generar mapa</b>.</div>")
    display(widgets.VBox([cabecera, dd, anio, t_tit, t_aut, capas, cb_desc,
                          widgets.HBox([b_gen, b_comp]), barra, etq, out,
                          widgets.HBox([hist, b_desc])]))
