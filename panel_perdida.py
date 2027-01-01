"""
panel_perdida.py – Panel interactivo (ipywidgets) para Colab
Pérdida boscosa por provincia de República Dominicana
Hansen/UMD Global Forest Change v1.13 (2001–2025)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import ipywidgets as widgets
from IPython.display import display, clear_output

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from procesar import (provincias, recortar_provincia, estadisticas_provincia,
                      recortar_para_mapa, recortar_treecover_mapa,
                      PIXEL_KM2, PIXEL_M2)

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


# ─── panel ──────────────────────────────────────────────────

def mostrar_provincia(provincia):
    """Genera mapa + gráfico + estadísticas de una provincia."""
    import geopandas as gpd

    row = GDF[GDF["PROVINCIA"] == provincia]
    geom = row.copy()

    print(f"Procesando {provincia}...")

    # Recortar datos (1D para estadísticas)
    ly_flat = recortar_provincia("lossyear", geom)
    tc_flat = recortar_provincia("treecover2000", geom)
    min_len = min(len(ly_flat), len(tc_flat))
    ly_flat = ly_flat[:min_len]
    tc_flat = tc_flat[:min_len]

    stats = estadisticas_provincia(ly_flat, tc_flat, provincia)

    # Recortar datos (2D para mapas)
    ly_2d = recortar_para_mapa(geom)
    tc_2d = recortar_treecover_mapa(geom)

    # ── figura con 3 paneles ──
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.3, wspace=0.3)

    # 1) Mapa de pérdida
    ax_mapa = fig.add_subplot(gs[0, 0])
    data = ly_2d.astype(float)
    data[data == 0] = np.nan
    ax_mapa.imshow(data, cmap=CMAP_CUSTOM, norm=NORM, interpolation="nearest")
    ax_mapa.set_title(f"Pérdida boscosa – {provincia}\n(2001–2025)",
                      fontsize=14, fontweight="bold")
    ax_mapa.axis("off")
    sm = plt.cm.ScalarMappable(cmap=CMAP_CUSTOM, norm=NORM)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_mapa, fraction=0.03, pad=0.02,
                        ticks=[1, 5, 10, 15, 20, 25])
    cbar.ax.set_yticklabels(["2001", "2005", "2010", "2015", "2020", "2025"])
    cbar.set_label("Año de pérdida")

    # 2) Mapa de cobertura 2000
    ax_cob = fig.add_subplot(gs[0, 1])
    tc_vis = tc_2d.astype(float)
    tc_vis[tc_vis == 0] = np.nan
    ax_cob.imshow(tc_vis, cmap="Greens", vmin=0, vmax=100, interpolation="nearest")
    ax_cob.set_title(f"Cobertura arbórea 2000 – {provincia}",
                     fontsize=14, fontweight="bold")
    ax_cob.axis("off")
    sm2 = plt.cm.ScalarMappable(cmap=plt.cm.Greens,
                                norm=plt.Normalize(0, 100))
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, ax=ax_cob, fraction=0.03, pad=0.02)
    cbar2.set_label("Cobertura (%)")

    # 3) Gráfico de barras
    ax_bar = fig.add_subplot(gs[1, :])
    anios = sorted(stats["por_anio"].keys())
    valores = [stats["por_anio"][a]["km2"] for a in anios]
    colors = [CMAP(i / len(anios)) for i in range(len(anios))]
    ax_bar.bar([str(a) for a in anios], valores, color=colors, edgecolor="none")
    ax_bar.set_xlabel("Año", fontsize=12)
    ax_bar.set_ylabel("Pérdida (km²)", fontsize=12)
    ax_bar.set_title(f"Pérdida boscosa anual – {provincia}", fontsize=13, fontweight="bold")
    ax_bar.tick_params(axis="x", rotation=45)

    # Caja de estadísticas
    txt = (f"Bosque en 2000: {_nf(stats['bosque_2000_km2'])} km²\n"
           f"Pérdida total: {_nf(stats['perdida_total_km2'])} km²\n"
           f"  ({_nf(stats['perdida_total_m2'])} m²)\n"
           f"Porcentaje perdido: {stats['pct_bosque_perdido']:.1f}%")
    ax_bar.text(0.98, 0.95, txt, transform=ax_bar.transAxes,
                ha="right", va="top", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", alpha=0.9))

    # Créditos
    fig.text(0.5, 0.01,
             "Datos: Hansen/UMD/Google/USGS/NASA – Global Forest Change v1.13 (2001–2025)  |  @elisaurysuárez",
             ha="center", fontsize=9, color="gray")

    plt.show()

    # Tabla resumen
    print(f"\n{'─'*50}")
    print(f"  {provincia}")
    print(f"{'─'*50}")
    print(f"  Bosque en 2000:      {_nf(stats['bosque_2000_km2'])} km²")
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

        ly_flat = recortar_provincia("lossyear", geom)
        tc_flat = recortar_provincia("treecover2000", geom)
        min_len = min(len(ly_flat), len(tc_flat))

        stats = estadisticas_provincia(ly_flat[:min_len], tc_flat[:min_len], nombre)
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
    plt.show()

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


def crear_panel():
    """Crea el panel interactivo con ipywidgets."""
    dd = widgets.Dropdown(
        options=NOMBRES,
        value=NOMBRES[0],
        description="Provincia:",
        style={"description_width": "80px"},
        layout=widgets.Layout(width="350px"),
    )

    btn = widgets.Button(description="📊 Ver provincia",
                         button_style="primary",
                         layout=widgets.Layout(width="180px"))

    btn_comp = widgets.Button(description="📈 Comparar todas",
                              button_style="info",
                              layout=widgets.Layout(width="180px"))

    out = widgets.Output()

    def on_click(_):
        with out:
            clear_output(wait=True)
            mostrar_provincia(dd.value)

    def on_comp(_):
        with out:
            clear_output(wait=True)
            comparar_provincias()

    btn.on_click(on_click)
    btn_comp.on_click(on_comp)

    titulo = widgets.HTML(
        "<h2 style='color:#2d5016'>🌳 Pérdida Boscosa por Provincia – República Dominicana</h2>"
        "<p style='color:gray'>Hansen/UMD Global Forest Change v1.13 (2001–2025) · 30 m</p>"
    )

    controles = widgets.HBox([dd, btn, btn_comp])
    panel = widgets.VBox([titulo, controles, out])
    display(panel)

    # Mostrar primera provincia automáticamente
    with out:
        mostrar_provincia(dd.value)
