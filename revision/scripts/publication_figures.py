"""Publication figures F1-F10 and supplementary figures S1-S3 from verified outputs only (read-only on the campaign).
F10: cross-method tranche maps (VGAE medoid, k-means, tie-aware cost bins) at K = 8 with one ordinal palette.

  <python with matplotlib + geopandas> revision/scripts/publication_figures.py
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_figures_<UTC time>/
  <fig>.pdf (vector; raster layers 500 dpi) and <fig>.png (500 dpi); data_<fig>*.csv (the exact plotted values); FIGURES.json (captions, sources with
  SHA-256, sample sizes, weighting, units, licences).
Colours: blue VGAE R6, orange REDCAP, green SKATER (the three slots of the reference palette that pass all-pairs colour-vision
checks); every other series is neutral and identified by marker shape and label; F1 cohorts use purple / ochre, not method colours.
No electricity network is drawn.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
from pyproj import Transformer
from sklearn.metrics import adjusted_rand_score

from revision.analysis import independent as I
from revision.scripts import figure_layout_audit as LAYOUT

O = Path(os.environ.get("ZVR_OUT", ROOT / "outputs"))
AN = O / "stage4_2" / "analysis"
RES = AN / "R1-matrix_results_20261105T215344Z"
AUD = AN / "R1-matrix_audit_20261106T043136Z"
S7 = sorted(AN.glob("R1-matrix_s7_*"))[-1]
RUN = O / "matrix_runs" / "R1-matrix"
LAY = O / "external_layers"
NE0 = ROOT / "data" / "external" / "natural_earth" / "ne_10m_admin_0_countries.shp"
MEDOID = "neural__vgae__R6__primary_union8__vgae_R624"
U483 = {m: f"utb__{m}__R6__primary_union8__U483" for m in ("redcap", "skater")}

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
COL = {"vgae": "#2a78d6", "redcap": "#eb6834", "skater": "#1baf7a", "node": INK2, "other": MUTED}
SHADES = {"redcap": ("#eb6834", "#a8401a", "#f4a27f"), "skater": ("#1baf7a", "#0d7a52", "#7fd6b5")}   # base, darker, lighter
BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE)
SEQ_PTS = LinearSegmentedColormap.from_list("blue_pts", BLUE[3:])     # points start at step 250 (visible on white)
ORD8 = ListedColormap(["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#256abf", "#1c5cab", "#104281", "#0d366b"])
NEUTRAL_SEQ = LinearSegmentedColormap.from_list("neutral_seq", ["#f4f3f0", "#c3c2b7", "#898781", "#52514e", "#2a2927"])   # heatmaps not tied to one method
COH = {"C1": "#54278f", "C2": "#bf812d"}                          # F1 cohorts: purple / ochre, kept apart from the three method colours
LAB = {"vgae": "VGAE R6", "vgae_medoid": "VGAE R6 (medoid, seed 24)", "redcap": "REDCAP", "skater": "SKATER", "node_level": "GEP cluster level (no aggregation)"}
EXT_TITLE = "Lower population-\nweighted median\nextent (km)"              # exact statistic: lower FE-population-weighted median unit extent (defined in captions)
TECH = {"Grid": "grid", "MG_PV_Hybrid": "PV mini-grid", "MG_Hydro": "hydro mini-grid", "SA_PV": "stand-alone PV"}
PLAN = {"grid_favourable": "grid-favourable", "mini_grid_candidate": "mini-grid candidate", "offgrid_solar_favourable": "off-grid solar-favourable",
        "mixed_transition": "mixed transition"}            # planning-label wording, lower case in sentences
# Ordinal tranche palette (rank 1 = lowest FE-weighted mean LCOE): perceptually ordered multi-hue ramp, OKLCH
# L 0.775 -> 0.195 with hue turning yellow-green -> dark purple (110 -> 330 deg), so ranks 6-8 separate on the maps (adjacent OKLab dE x100 >= 9.6
# normal, >= 8.2 under protan/deutan/tritan simulation; was 7.3 / 5.7 with the one-hue ramp); ordinal checks pass.
TR8 = ["#bcbd34", "#32b774", "#289590", "#1f768f", "#145590", "#3117a1", "#38095a", "#270325"]
# technology and planning-label colours restore the submitted figures' hues (grid blue, stand-alone PV orange, mini-grid green,
# hydro red, mixed grey) with lightness adjusted so every pair used on maps separates under protan/deutan/tritan simulation (OKLab x100 >= 10; hydro, 18
# clusters, also gets its own marker). Method colours (COL) are not used in figures that show technology or label colours.
TECHCOL = {"Grid": "#5E8FD0", "SA_PV": "#F0A350", "MG_PV_Hybrid": "#2C7A4B", "MG_Hydro": "#B5394A"}
TECHNAME = {"Grid": "Grid extension", "SA_PV": "Stand-alone PV", "MG_PV_Hybrid": "PV hybrid mini-grid", "MG_Hydro": "Hydro mini-grid"}
LABCOL = {"grid_favourable": TECHCOL["Grid"], "mini_grid_candidate": TECHCOL["MG_PV_Hybrid"], "offgrid_solar_favourable": TECHCOL["SA_PV"], "mixed_transition": "#A8A8A8"}
LABNAME = {"grid_favourable": "Grid-favourable", "mini_grid_candidate": "Mini-grid candidate", "offgrid_solar_favourable": "Off-grid solar-favourable",
           "mixed_transition": "Mixed transition"}         # planning-label wording
LABORD = ["grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"]
HATCH = {"vgae_medoid": "", "redcap": "////", "skater": "...."}       # methods in label/technology-coloured panels: hatching, not method colours
GREYS = ("#1f1f1d", "#8f8e88", "#4f4e4a")                            # comparator units in the local windows (alternate between units)
KMEANS0 = "btu__kmeans__R6__primary_union8__kmeans_features00"
TIEBINS = "btu__costbins_tie_aware__fe-lcoe__primary_union8"
MM = 1 / 25.4; W1C, W15, W2C = 90 * MM, 140 * MM, 190 * MM
# ordinary text about 8 pt and annotations at least 7 pt at the print width (190 mm; abstract 130 mm)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True, "lines.linewidth": 1.2, "legend.frameon": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 500, "figure.facecolor": "white", "axes.facecolor": "white"})
PAD_IN = 0.03   # crop margin (inches) around the artwork
LAYOUT_STRICT = {"F7_illustrative_units", "F12_planning_units"}   # no text collision allowed (figure_layout_audit)
DPI = 500   # PNG and the rasterised point layers of the vector PDF; Elsevier artwork guidance: combination art 500 dpi
CRS = "ESRI:102022"                                             # Africa Albers equal-area (revision config)
TO = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Book:
    def __init__(self, out: Path):
        self.out, self.meta = out, {}

    def save(self, fig, name, caption, sources, data: dict, print_mm=190.0, **facts):
        # every figure's layout is audited on the PDF itself (text against text, lines, points, patches, gridlines, axes);
        # findings are recorded in FIGURES.json, and figures in LAYOUT_STRICT must have none (the render stops otherwise)
        lay = LAYOUT.audit(fig, pad_inches=PAD_IN)
        assert not (name in LAYOUT_STRICT and lay), (name, lay)
        facts = facts | {"layout_audit": {"findings": len(lay), "strict": name in LAYOUT_STRICT, "items": lay}}
        # the cropped figure is placed at print_mm (190 mm full width; abstract 130 mm), so the raster layers are written at a resolution
        # that stays at least DPI (500) at that width, rendered natively from the data (never upscaled); text and lines stay vector.
        bb = fig.get_tightbbox(fig.canvas.get_renderer()); w_mm = (bb.width + 2 * PAD_IN) * 25.4
        dpi = int(np.ceil(DPI * max(1.0, print_mm / w_mm) / 50) * 50)
        for ext in ("pdf", "png"):
            fig.savefig(self.out / f"{name}.{ext}", bbox_inches="tight", pad_inches=PAD_IN, dpi=dpi)
        plt.close(fig)
        from PIL import Image
        with Image.open(self.out / f"{name}.png") as im_:
            px = list(im_.size)
        facts = facts | {"print_width_mm": print_mm, "raster_dpi": dpi, "png_px": px} | ({"size_px": px} if "size_px" in facts else {})
        files = {}
        for k, df in data.items():
            p = self.out / f"data_{name}_{k}.csv"; df.to_csv(p, index=False); files[p.name] = sha(p)
        self.meta[name] = {"caption": caption, "sources": {str(Path(s).relative_to(O) if O in Path(s).parents else s): sha(s) for s in sources},
                           "plotted_data": files, "pdf_sha256": sha(self.out / f"{name}.pdf"), "png_sha256": sha(self.out / f"{name}.png")} | facts


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left")


def proj(lon, lat):
    x, y = TO.transform(np.asarray(lon, float), np.asarray(lat, float)); return np.asarray(x) / 1e3, np.asarray(y) / 1e3


def gproj(g):
    return g.to_crs(CRS).assign(geometry=lambda d: d.geometry.scale(1e-3, 1e-3, origin=(0, 0)))


def scalebar(ax, km=200, loc=(0.05, 0.05), lw=1.4, fs=6, zorder=None, clip=True):     # optional lw/fs/zorder (defaults unchanged)
    # clip=False draws the bar outside the axes (Fig 5 windows: below the frame, clear of the data)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); x = x0 + loc[0] * (x1 - x0); y = y0 + loc[1] * (y1 - y0); z = {} if zorder is None else {"zorder": zorder}
    z = z | ({} if clip else {"clip_on": False})
    ax.plot([x, x + km], [y, y], color=INK, lw=lw, solid_capstyle="butt", **z); ax.plot([x, x + km / 2], [y, y], color="white", lw=0.6 * lw / 1.4, solid_capstyle="butt", **z)
    ax.text(x + km / 2, y + 0.015 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=fs, color=INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4), **z)


def north(ax, loc=(0.94, 0.88), offset_pt=None, bg=False):
    """North arrow. bg: white halo behind the arrow and the letter, for arrows drawn over dense map data."""
    kw = dict(bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.3)) if bg else {}
    if offset_pt is not None:      # fixed arrow length in points, so a very flat map axes cannot collapse the arrow (Fig 8, row 2)
        a_ = ax.annotate("N", xy=loc, xytext=(0, -offset_pt), xycoords="axes fraction", textcoords="offset points", ha="center", va="center", fontsize=7.5,
                         fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8), color=INK, annotation_clip=False, zorder=9, **kw)
    else:
        a_ = ax.annotate("N", xy=loc, xytext=(loc[0], loc[1] - 0.09), xycoords="axes fraction", ha="center", va="center", fontsize=7.5, fontweight="bold",
                         arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8), color=INK, zorder=9, **kw)
    if bg:
        a_.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=2.6, foreground="white")])


def plainlog(ax, axis="x"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5))); a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.set_minor_formatter(NullFormatter())


def mapaxes(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_xlabel(""); ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------------------------------------------------ data
def load():
    n = pd.read_parquet(O / "data" / "fq2_nodes.parquet")
    act = n[n.active].sort_values("gep_id").reset_index(drop=True)
    adm1, adm2 = (gproj(gpd.read_file(next((LAY / f"geoboundaries_ZMB_{l}").glob("*.geojson")))) for l in ("ADM1", "ADM2"))
    places = gpd.read_file("zip://" + str(next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))))
    places = places[places.ADM0_A3 == "ZMB"]
    part = lambda j: pd.read_parquet(RUN / "jobs" / j / "partitions.parquet")
    for j in [MEDOID, *U483.values()]:
        assert (part(j).gep_id.to_numpy() == act.gep_id.to_numpy()).all()
    return n, act, adm1, adm2, places, part


def unit_mean(units, act):
    u = I.canonical(units); w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    return (np.bincount(u, w * l) / np.bincount(u, w))[u]


# ------------------------------------------------------------------------------------------------------------ F1
def mv_layer():
    """The ZESCO MV-line layer, only if registered and content-validated (PROVENANCE.json content_validation.passed); otherwise None."""
    d = LAY / "zesco_mv_overhead_lines"; pf = d / "PROVENANCE.json"
    if not pf.exists():
        return None
    prov = json.loads(pf.read_text(encoding="utf-8"))
    if not prov.get("content_validation", {}).get("passed"):
        return None
    (fn,) = prov["files"]
    return gpd.read_file(f"zip://{d / fn}" if fn.lower().endswith(".zip") else str(d / fn))


TOWN_OFF = {"Kitwe": (-14, 10, "right"), "Ndola": (14, -22, "left"), "Chinsali": (12, 14, "left")}


def f1_stage13(B, n, adm1, adm2, places):          # earlier layout; superseded by f1 below, not used for the article figures
    ex = pd.read_parquet(O / "data" / "fq2_exclusions.parquet")
    gep = pd.read_csv(os.environ["ZVR_GEP_CSV"], usecols=["id", "X_deg", "Y_deg"])
    res = ex[ex.cohort.isin(["C1", "C2"])].merge(gep, left_on="gep_id", right_on="id")
    cov = pd.read_csv(O / "data" / "fq2_coverage.csv")
    fig = plt.figure(figsize=(W2C, 132 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[0.8, 1.2], wspace=0.12, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0]); mapaxes(ax)
    rx, ry = proj(res.X_deg, res.Y_deg)
    hb = ax.hexbin(rx, ry, gridsize=95, mincnt=1, bins="log", cmap=LinearSegmentedColormap.from_list("g", ["#f0efec", "#c3c2b7"]), linewidths=0, zorder=1, rasterized=True)
    adm2.boundary.plot(ax=ax, color=MUTED, lw=0.2, zorder=2); adm1.boundary.plot(ax=ax, color=INK2, lw=0.6, zorder=4)   # districts visible but subordinate
    for coh, col, s, lab in (("C0", MUTED, 0.25, "C0: electrified at the 2020 start (in F; not analysed)"), ("C1", COH["C1"], 0.35, "C1: first electrified in the 2025 step"),
                             ("C2", COH["C2"], 0.35, "C2: first electrified in the 2030 step")):
        m = n.cohort == coh; x, y = proj(n.lon_deg[m], n.lat_deg[m])
        ax.scatter(x, y, s=s, c=col, lw=0, zorder=3, rasterized=True, label=f"{lab} (n = {int(m.sum()):,})")
    keep = ["Lusaka", "Kitwe", "Ndola", "Kabwe", "Kasama", "Chipata", "Livingstone", "Choma", "Solwezi", "Mongu", "Mansa", "Chinsali", "Mpika"]
    pl = places[places.NAME.isin(keep)]
    px, py = proj(pl.LONGITUDE, pl.LATITUDE)
    for x, y, nm in zip(px, py, pl.NAME):
        ax.plot(x, y, marker="*" if nm == "Lusaka" else "o", ms=5 if nm == "Lusaka" else 2.6, mfc="white", mec=INK, mew=0.6, zorder=6)
        dx, dy, ha = TOWN_OFF.get(nm, (12, 8, "left"))
        ax.text(x + dx, y + dy, nm, fontsize=5.8, color=INK, zorder=7, ha=ha, bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.3))
    off = {"Northern": (-70, 60), "Central": (-110, -60), "Lusaka": (60, -70), "Eastern": (40, 50), "Luapula": (-25, 40), "Copperbelt": (-95, -75), "Southern": (-30, 40),
           "Muchinga": (110, 20), "North-Western": (0, 0), "Western": (0, 0)}
    for _, r in adm1.iterrows():
        c = r.geometry.representative_point(); dx, dy = off.get(r.shapeName, (0, 0))
        ax.text(c.x + dx, c.y + dy, r.shapeName.upper(), fontsize=6, color=INK2, ha="center", zorder=5, alpha=0.9,
                path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")])
    mv = mv_layer()                                              # drawn only if registered and content-validated (fetch_map_layers --validate)
    if mv is not None:
        gproj(mv).plot(ax=ax, color=INK2, lw=0.3, alpha=0.7, zorder=2.5)
    mapaxes(ax); scalebar(ax); north(ax, loc=(0.08, 0.88))       # upper left: clear of the cluster points and of panel (c)
    handles = [Line2D([], [], ls="", marker="o", ms=3, mfc=c, mec="none", label=l) for c, l in
               ((COH["C1"], f"C1 cluster, first electrified in the 2025 step (n = {int((n.cohort == 'C1').sum()):,})"),
                (COH["C2"], f"C2 cluster, first electrified in the 2030 step (n = {int((n.cohort == 'C2').sum()):,})"),
                (MUTED, f"C0 cluster in F, electrified at the 2020 start (n = {int((n.cohort == 'C0').sum()):,}; not analysed)"))]
    handles += [Line2D([], [], ls="", marker="h", ms=6, mfc="#d9d8d1", mec="none", label=f"GEP C1/C2 clusters outside F (log density, darker = more clusters; n = {len(res):,})"),
                Line2D([], [], color=INK2, lw=0.6, label="Province boundary (2020)"), Line2D([], [], color=MUTED, lw=0.4, label="District boundary (2020)"),
                Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=INK, label="Town")]
    if mv is not None:
        handles.append(Line2D([], [], color=INK2, lw=0.6, alpha=0.7, label="Observed overhead MV lines (ZESCO, 2020-2022)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=1, fontsize=5.8, handletextpad=0.3)
    panel(ax, "a", "Analytical universe F and 2020 provinces")
    a2 = fig.add_subplot(gs[0, 1]); mapaxes(a2)
    af = gpd.read_file(NE0); af = af[af.CONTINENT == "Africa"].to_crs(CRS)
    af.plot(ax=a2, color="#f0efec", edgecolor=AXIS, lw=0.25); af[af.ADM0_A3 == "ZMB"].plot(ax=a2, color=INK2, edgecolor=INK, lw=0.3); mapaxes(a2)
    panel(a2, "b", "Location")
    a3 = fig.add_subplot(gs[1, 1]); c = cov.set_index("fe_tech").loc[["Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV", "All"]]
    names = ["Grid", "PV mini-grid", "Hydro mini-grid", "Stand-alone PV", "All"]; yy = np.arange(len(c))[::-1]
    a3.barh(yy, c.national_fe_population / 1e6, color="#e1e0d9", height=0.62, label="National (all GEP clusters)")
    a3.barh(yy, c.F_fe_population / 1e6, color=INK2, height=0.62, label="In F")
    for y, (nat, f, s) in zip(yy, c[["national_fe_population", "F_fe_population", "F_share_of_national_fe_population"]].to_numpy()):
        a3.text(nat / 1e6 + 0.15, y, f"{100 * s:.1f}%", va="center", fontsize=6, color=INK)
    a3.set_yticks(yy, names); a3.set_xlabel("First-electrification population (million)"); a3.grid(axis="y", visible=False)
    a3.set_xlim(0, 15.5); a3.legend(loc="center right", fontsize=6)
    panel(a3, "c", "First-electrification population:\nshare in F")
    srcs = [O / "data" / "fq2_nodes.parquet", O / "data" / "fq2_exclusions.parquet", O / "data" / "fq2_coverage.csv", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")),
            next((LAY / "geoboundaries_ZMB_ADM2").glob("*.geojson")), next((LAY / "naturalearth_10m_populated_places").glob("*.zip")), NE0]
    B.save(fig, "F1_study_area",
           "Study area and analytical universe F (GEP v2 zm-2 clusters whose polygons intersect a World Bank DRE Atlas settlement polygon). "
           "(a) F clusters by cohort; GEP C1/C2 clusters outside F shown as a log-density layer (cluster counts, not population). Boundaries: geoBoundaries gbOpen "
           "ZMB ADM1 (Zambia Data Hub, 2020) and ADM2 (GRID3 / Office of the Surveyor General, 2020), CC BY 4.0 (Runfola et al. 2020). Towns: Natural Earth 5.1.2 "
           "populated places (public domain); capital status is not implied except for Lusaka (star). "
           + ("Grey lines: overhead MV distribution lines mapped by ZESCO (World Bank Group, energydata.info, CC0 1.0; data period 2020-2022), observed published "
              "infrastructure; neither the network GEP used as input nor a planned network. " if mv is not None else
              "No electricity network is shown. ") +
           "(b) Location (Natural Earth admin-0, public domain). (c) First-electrification population in F against all GEP "
           "clusters, by technology; F holds 41.0% of the national total. Projection: Africa Albers equal-area.",
           srcs, {"coverage": c.reset_index(), "cohort_counts": n.cohort.value_counts().rename_axis("cohort").reset_index(name="clusters")},
           n_F=int(len(n)), n_active=int(n.active.sum()), n_residual_C1C2=int(len(res)), weighting="counts on the map; FE population in (c)", units="km; million people")


# ------------------------------------------------------------------------------------------------------------ F2
def f2(B, act, adm1, part):
    d = pd.read_csv(RES / "F2_band_map.csv"); assert (d.gep_id.to_numpy() == act.gep_id.to_numpy()).all()
    x, y = proj(d.lon, d.lat); l = act.fe_lcoe_usd_per_kwh.to_numpy(float); w = act.fe_weight_people.to_numpy(float)
    bl = pd.Series(l * w).groupby(d.band_lcoe_rank).sum() / pd.Series(w).groupby(d.band_lcoe_rank).sum()
    parts = {"vgae_medoid": d.unit.to_numpy(), "redcap": part(U483["redcap"])["unit"].to_numpy(), "skater": part(U483["skater"])["unit"].to_numpy()}
    um = {k: unit_mean(v, act) for k, v in parts.items()}
    vmax = float(np.quantile(np.concatenate(list(um.values())), 0.995))
    fig, axs = plt.subplots(2, 2, figsize=(W2C, 150 * MM)); axs = axs.ravel()
    sc = axs[0].scatter(x, y, c=d.band_lcoe_rank, cmap=ORD8, s=0.5, lw=0, rasterized=True, vmin=0.5, vmax=8.5)
    cb = fig.colorbar(sc, ax=axs[0], ticks=range(1, 9), fraction=0.035, pad=0.01); cb.ax.set_yticklabels([f"{i}: {bl[i]:.4f}" for i in range(1, 9)], fontsize=5.6)
    cb.set_label("Tranche (FE-weighted mean LCOE, USD/kWh)", fontsize=6); cb.outline.set_visible(False)
    panel(axs[0], "a", "VGAE R6 tranches, K = 8 (medoid realisation)")
    for ax, k, let in zip(axs[1:], ("vgae_medoid", "redcap", "skater"), "bcd"):
        sc = ax.scatter(x, y, c=um[k], cmap=SEQ_PTS, s=0.5, lw=0, rasterized=True, vmin=0, vmax=vmax)
        panel(ax, let, f"{LAB[k]} units ({len(np.unique(parts[k]))} units)")
    cb = fig.colorbar(sc, ax=axs[1:].tolist(), fraction=0.025, pad=0.01, extend="max"); cb.set_label("Unit FE-weighted mean LCOE (USD/kWh)", fontsize=6); cb.outline.set_visible(False)
    for ax in axs:
        adm1.boundary.plot(ax=ax, color=INK2, lw=0.35); mapaxes(ax)
    for ax in axs:                                               # scale bar and north arrow on every map panel
        scalebar(ax); north(ax, loc=(0.08, 0.92))
    B.save(fig, "F2_band_unit_maps",
           "Optional supplementary figure (S8). Thematic tranches and graph-connected units at K = 8 for the medoid VGAE R6 realisation (seed 24, 440 units; highest "
           "mean unit ARI to the other 29 seeds, 0.598, next 0.596) and for REDCAP and SKATER at 483 units, the median VGAE R6 native count over 30 seeds (individual "
           "seeds 382-543). (a) Tranches numbered by FE-weighted mean LCOE (1 = lowest); this panel duplicates Fig. 3(a). (b-d) Each cluster coloured by the "
           "FE-weighted mean LCOE of its unit; colour scale capped at the 99.5th percentile. Between-seed unit ARI of VGAE R6 has median 0.55 (range 0.34-0.81), so "
           "(a-b) show one of many weakly agreeing realisations. Tranches 6 and 7 have near-identical means, so their shades are hard to tell apart. Units are "
           "connected on the k-NN graph; the maps show unit mean LCOE, not unit boundaries. Province boundaries: geoBoundaries ADM1 (CC BY 4.0). "
           "Projection: Africa Albers equal-area.",
           [RES / "F2_band_map.csv", O / "data" / "fq2_nodes.parquet", RUN / "jobs" / U483["redcap"] / "partitions.parquet", RUN / "jobs" / U483["skater"] / "partitions.parquet"],
           {"band_means": bl.rename_axis("band").reset_index(name="fe_weighted_mean_lcoe"),
            "unit_counts": pd.DataFrame({"partition": list(parts), "units": [len(np.unique(v)) for v in parts.values()]})},
           n_nodes=int(len(d)), weighting="FE population (band and unit means)", units="USD/kWh")


# ------------------------------------------------------------------------------------------------------------ F3
def f3_stage13(B):                                   # earlier layout; superseded by f3 below, not used for the article figures
    d = pd.read_csv(RES / "F3_supply_curves.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2C, 62 * MM), sharey=True)
    titles = {"all": "All F clusters:\npooled unit means", "C1": "C1: 2025 step, 11-year LCOE\ncohort-specific unit means", "C2": "C2: 2030 step, 6-year LCOE\ncohort-specific unit means"}
    order = [("node_level", COL["node"], 0.7, "-"), ("vgae_medoid", COL["vgae"], 1.1, "-"), ("redcap", COL["redcap"], 1.1, "--"), ("skater", COL["skater"], 1.1, ":")]
    nun = d[d.cohort == "all"].groupby("method").size()                # one row per unit in the pooled curves
    leg = {"node_level": LAB["node_level"], "vgae_medoid": f"VGAE R6 (medoid, {nun['vgae_medoid']} units)", "redcap": f"REDCAP ({nun['redcap']} units)",
           "skater": f"SKATER ({nun['skater']} units)"}
    for ax, coh, let in zip(axs, ("all", "C1", "C2"), "abc"):
        for m, col, lw, ls in order:
            g = d[(d.cohort == coh) & (d.method == m)]
            ax.step(g.cum_fe_pop / 1e6, g.lcoe, where="post", color=col, lw=lw, ls=ls, label=leg[m])
        ax.set_xlabel("Cumulative FE population (million)"); panel(ax, let, titles[coh])
    axs[0].set_ylabel("LCOE (USD/kWh)"); axs[0].set_ylim(0, None)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=6.5)  # below the panels, clear of the curves
    B.save(fig, "F3_supply_curves",
           "Population-weighted access-cost curves (LCOE against cumulative first-electrification population; not energy supply curves): the GEP cluster level "
           "(no aggregation) against the unit level at K = 8 (medoid VGAE R6, seed 24, 440 units; REDCAP and SKATER at 483 units). Units are ordered by "
           "FE-weighted mean LCOE; the horizontal axis is cumulative first-electrification (FE) population. (a) All F active clusters with pooled unit means; this "
           "pools C1 and C2 LCOEs computed over different horizons, as the headline metrics do. (b, c) C1 and C2 separately, each unit represented by the "
           "FE-weighted mean of that cohort's clusters (only units holding clusters of that cohort); these are the cohort-consistent comparison. C1 (2025 step) "
           "and C2 (2030 step) LCOEs are computed over different horizons (11 and 6 years) and start years and are not on a common basis.",
           [RES / "F3_supply_curves.csv"], {"curves": d}, weighting="FE population", units="USD/kWh; million people",
           cohort_definition="C1: first electrified in the 2025 step (11-year LCOE, 2020 start); C2: 2030 step (6-year LCOE, 2025 start)")


# ------------------------------------------------------------------------------------------------------------ F4
def f4_stage14(B):                                   # earlier layout; superseded by f4 below, not used for the article figures
    d = pd.read_csv(RES / "F4_budget_curves.csv"); f5 = pd.read_csv(RES / "F5_k_tradeoff.csv")
    met = [("unit_wRMSE", "Weighted RMSE\n(USD/kWh)"), ("unit_W1", "Wasserstein-1\n(USD/kWh)"), ("unit_extent_km_median", "Median unit\nextent (km)"),
           ("unit_extent_km_popw_median", EXT_TITLE)]
    ub = d[d.kind == "utb_budget"]; nb, b0, b1 = ub.groupby("method").units.nunique().max(), int(ub.units.min()), int(ub.units.max())
    others = [("gae", "R6", "s", "GAE R6"), ("smoothing_h2", "R6", "^", "Neighbourhood averaging (no training)"), ("kmeans", "R6", "D", "k-means R6"), ("costbins_tie_aware", "fe_lcoe", "X", "Cost bins (tie-aware)")]
    fig, axs = plt.subplots(1, 4, figsize=(W2C, 62 * MM)); fig.subplots_adjust(wspace=0.38)
    v = f5[(f5.method == "vgae") & (f5.features == "R6") & (f5.family == "neural")].sort_values("K")
    for ax, (m, lab), let in zip(axs, met, "abcd"):
        for meth, ls, mk in (("redcap", "--", "o"), ("skater", ":", "s")):
            g = d[(d.kind == "utb_budget") & (d.method == meth)].sort_values("units")
            ax.plot(g.units, g[m], color=COL[meth], ls=ls, marker=mk, ms=2.2, lw=0.9, label=LAB[meth])
        ax.errorbar(v.units_median, v[f"{m}_median"], yerr=[v[f"{m}_median"] - v[f"{m}_min"], v[f"{m}_max"] - v[f"{m}_median"]],
                    xerr=[v.units_median - v.units_min, v.units_max - v.units_median], fmt="o", color=COL["vgae"], ms=3, lw=0.7, capsize=0, label="VGAE R6, K = 4-16 (median, seed range)")
        for meth, feat, mk, lb in others:
            g = d[(d.kind == "btu_median_over_seeds") & (d.method == meth) & (d.features == feat) & (d.K == 8)]
            ax.plot(g.units, g[m], ls="", marker=mk, ms=3.6, mfc="white", mec=INK2, mew=0.7, label=f"{lb}, K = 8")
        ax.set_xscale("log"); plainlog(ax); ax.xaxis.set_major_locator(FixedLocator([300, 1000, 3000])); ax.set_xlabel("Graph-connected\nunits (log scale)")
        panel(ax, let, lab)
        if "extent" in m:
            ax.set_yscale("log"); plainlog(ax, "y")
    for _, r in v[v.K.isin([4, 8, 16])].iterrows():               # which VGAE point is which K (K = 8 is the one compared at 483 units); 6 and 12 lie between
        if r.K == 16:                                             # right of its unit-count bar, clear of the K = 12 point
            axs[0].annotate("K = 16", (r.units_max, r.unit_wRMSE_median), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6, color=COL["vgae"], zorder=6)
        else:
            axs[0].annotate(f"K = {int(r.K)}", (r.units_median, r.unit_wRMSE_median), xytext=(3, 4), textcoords="offset points", fontsize=6, color=COL["vgae"], zorder=6)
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.33), ncol=4, fontsize=6)    # below the two-line x labels
    B.save(fig, "F4_budget_curves",
           "Unit-level information loss for graph-connected units against the number of units: B, set in advance, for REDCAP and SKATER; for VGAE and the other "
           f"two-stage configurations an outcome of the tranche assignments and the graph, not of K alone, so it varies between seeds at the same K. REDCAP and SKATER at every predetermined and matched R6 budget on the primary graph ({nb} counts, {b0:,}-{b1:,} "
           "units; lines join budgets and are not interpolated for any claim). VGAE R6: median over 30 seeds at K = 4, 6, 8, 12 and 16 (left to right; K = 4, 8 "
           "and 16 labelled in a) with the seed range in both "
           "unit count and metric. Neutral markers: other bottom-up configurations at K = 8 (median over seeds; untrained Â²X: two-hop feature propagation without "
           "training). wRMSE: FE-population-weighted root-mean-square difference between cluster LCOE and its unit mean. W1: Wasserstein-1 distance between the "
           "FE-weighted distributions of cluster LCOE and unit-mean LCOE (the area between the cluster-level and unit-level access-cost curves). Extent panels use "
           "log scales; tie-aware cost bins (median extent 0 km, most units singletons) cannot appear in (c). (d) Lower FE-population-weighted median unit extent: "
           "the lower FE-population-weighted median of unit extents (bounding-box diagonal of member cluster centroids, km); half of the FE population lives in "
           "units at most this wide. FE: first electrification.",
           [RES / "F4_budget_curves.csv", RES / "F5_k_tradeoff.csv"], {"budget_curves": d, "vgae_by_K": v}, n_seeds_vgae=30, weighting="FE population for wRMSE, W1 and weighted extent",
           units="USD/kWh; km; units")


# ------------------------------------------------------------------------------------------------------------ F5
def f5(B):
    """Fig S4 (SI K figure). 2 x 3 panels, adding the tranche-level mean number of connected parts
    per tranche against K (the panel of Fig S2b, same data) beside the native number of connected planning units, so that the figure carries both
    the tranche-level fragmentation and the unit-count evidence."""
    d = pd.read_csv(RES / "F5_k_tradeoff.csv")
    sel = [("neural", "vgae", "R6", COL["vgae"], "o", "-", "VGAE (median and range over 30 runs)"), ("neural", "gae", "R6", INK2, "s", "--", "GAE (no probabilistic term)"),
           ("btu", "smoothing_h2", "R6", INK2, "^", ":", "Neighbourhood averaging (no training)"), ("btu", "kmeans", "R6", INK2, "D", "-.", "k-means")]
    e2 = pd.read_csv(S7 / "E2_band_vs_unit_summary.csv"); br = pd.read_csv(S7 / "E2_band_unit_rows.csv")
    vb = br[(br.family == "neural") & (br.method == "vgae") & (br.features == "R6") & (br.graph == "primary_union8")]
    cfg = {("neural", "vgae", "R6"): "vgae|R6", ("neural", "gae", "R6"): "gae|R6", ("btu", "smoothing_h2", "R6"): "smoothing_h2|R6", ("btu", "kmeans", "R6"): "kmeans|R6"}
    panels = [("unit_wRMSE", "Weighted RMSE\n(USD/kWh)", False), ("unit_extent_km_popw_median", "Lower population-weighted\nmedian extent (km)", True),
              ("unit_extent_km_median", "Median unit\nextent (km)", True), ("band_mean_components", "Connected parts per\ntranche (tranche level)", True),
              ("units", "Connected planning\nunits (unit level)", True), ("between_seed_ARI_median_unit", "Agreement between\nruns (adj. Rand index)", False)]
    fig, axs = plt.subplots(2, 3, figsize=(W2C, 128 * MM)); fig.subplots_adjust(wspace=0.36, hspace=0.62, bottom=0.2, top=0.92, left=0.075, right=0.985); axs = axs.ravel()
    rows_t = []
    for ax, (m, lab, logy), let in zip(axs, panels, "abcdef"):
        if m == "band_mean_components":                                 # tranche level (Fig S2b data; E2 evidence, unchanged)
            for fam, meth, feat, col, mk, ls, lb in sel:
                g = e2[e2.config == cfg[(fam, meth, feat)]].sort_values("K")
                ax.plot(g.K, g[m], color=col, marker=mk, ms=2.8, ls=ls, lw=1.0 if col == COL["vgae"] else 0.8, mfc=col if col == COL["vgae"] else "white")
                rows_t.append(g[["config", "K", m]].assign(series=lb))
            rng = vb.groupby("K")[m].agg(["min", "max"]); ax.fill_between(rng.index, rng["min"], rng["max"], color=COL["vgae"], alpha=0.15, lw=0)
            g = e2[e2.config == "costbins_historical|fe_lcoe"].sort_values("K")
            ax.plot(g.K, g[m], color=INK2, marker="X", ms=3.2, ls=(0, (1, 1)), lw=0.8, mfc="white", label="Cost bins, equal count (d only)")
            rows_t.append(g[["config", "K", m]].assign(series="Cost bins (equal count)"))
            for c_, mk, lb in (("coordinate|-", "P", "Location only, K = 8 (d only)"), ("random|-", "*", "Random grouping, K = 8 (d only)")):   # controls, not bounds
                g = e2[(e2.config == c_) & (e2.K == 8)]
                ax.plot(g.K, g[m], ls="", marker=mk, ms=4.5, mfc="white", mec=INK, mew=0.7, label=lb); rows_t.append(g[["config", "K", m]].assign(series=lb))
        else:
            for fam, meth, feat, col, mk, ls, lb in sel:
                g = d[(d.family == fam) & (d.method == meth) & (d.features == feat)].sort_values("K")
                yv = g[m] if m.startswith("between") else g[f"{m}_median"]
                ax.plot(g.K, yv, color=col, marker=mk, ms=2.8, ls=ls, lw=1.0 if col == COL["vgae"] else 0.8, mfc=col if col == COL["vgae"] else "white", label=lb)
                if col == COL["vgae"] and not m.startswith("between"):
                    ax.fill_between(g.K, g[f"{m}_min"], g[f"{m}_max"], color=col, alpha=0.15, lw=0)
        ax.axvline(8, color=MUTED, lw=0.6, ls=(0, (2, 2))); ax.set_xticks([4, 6, 8, 12, 16]); ax.set_xlabel("K (number of tranches)"); panel(ax, let, lab)
        if logy:
            ax.set_yscale("log"); plainlog(ax, "y")
    h, l_ = axs[0].get_legend_handles_labels(); h2, l2 = axs[3].get_legend_handles_labels()
    fig.legend(h + h2, l_ + l2, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
    km = d[(d.family == "btu") & (d.method == "kmeans") & (d.features == "R6")].units_median
    vg = d[(d.family == "neural") & (d.method == "vgae") & (d.features == "R6")].units_median
    t11 = pd.read_csv(RES / "T11_seed_stability.csv")
    a8 = t11[(t11.family == "neural") & (t11.method == "vgae") & (t11.features == "R6") & (t11.graph == "primary_union8") & (t11.K == 8) & (t11.partition == "unit")].iloc[0]
    v8 = e2[(e2.config == "vgae|R6") & (e2.K == 8)].band_mean_components.iat[0]
    assert abs(v8 - vb[vb.K == 8].band_mean_components.median()) < 1e-9                # the plotted VGAE value is the median of the 30 runs
    B.save(fig, "F5_k_tradeoff",
           "K (the number of tranches) as a resolution parameter: information loss, unit size, tranche fragmentation, number of connected planning units "
           "and agreement between training runs, with no score or optimum. VGAE: median and range over 30 training runs in (a-e); GAE (no probabilistic "
           "term): 10 runs; neighbourhood averaging (no training) and k-means: 5 runs (medians). (d) Mean number of connected parts per tranche on the "
           "8-nearest-neighbour graph, at the tranche level, with cost bins of equal cluster count and the location-only and random "
           "grouping controls at K = 8 (5 runs each; diagnostic controls, not bounds). (e) Number of connected planning units: at equal K the methods "
           f"form very different numbers of units (k-means {int(km.min()):,}-{int(km.max()):,}, VGAE {int(round(vg.min())):,}-{int(round(vg.max())):,}), so "
           "(a-c) are not unit-count-matched; Fig. 6 compares methods at matched unit counts. (f) Median pairwise adjusted Rand index of units between "
           f"runs; no range is shown (at K = 8 the VGAE range is {a8.ARI_min:.2f}-{a8.ARI_max:.2f}). Dotted line: K = 8, the reference setting, not an optimum.",
           [RES / "F5_k_tradeoff.csv", RES / "T11_seed_stability.csv", S7 / "E2_band_vs_unit_summary.csv", S7 / "E2_band_unit_rows.csv"],
           {"k_tradeoff": d, "tranche_fragmentation": pd.concat(rows_t, ignore_index=True)},
           n_seeds={"VGAE R6": 30, "GAE R6": 10, "smoothing_h2": 5, "kmeans R6": 5}, units="USD/kWh; km; connected parts; units; ARI",
           weighting="newly electrified population for wRMSE and weighted extent; unweighted over units for median extent and unit counts; unweighted over tranches for "
                     "connected parts; ARI over clusters")


# ------------------------------------------------------------------------------------------------------------ F6
def f6(B):
    fg, lg = pd.read_csv(RES / "F6_flag_grid.csv"), pd.read_csv(RES / "F6_label_grid.csv")
    parts = ["vgae_medoid", "redcap", "skater"]; vmax = fg.n_flags.max()
    fig = plt.figure(figsize=(W2C, 66 * MM)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.3, left=0.055, right=0.885, bottom=0.22)  # wider cells
    for i, p in enumerate(parts):
        ax = fig.add_subplot(gs[0, i]); t = fg[fg.partition == p].pivot_table(index="min_clusters", columns="dominance", values="n_flags")
        im = ax.imshow(t.to_numpy(), cmap=NEUTRAL_SEQ, vmin=0, vmax=vmax, aspect="auto")
        for (r, cidx), val in np.ndenumerate(t.to_numpy()):
            ax.text(cidx, r, f"{int(val):,}", ha="center", va="center", fontsize=7.2, color="white" if val > 0.45 * vmax else INK)
        ri, ci = list(t.index).index(30), list(t.columns).index(0.6)
        ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
        ax.set_xticks(range(len(t.columns)), [f"{c:.1f}" for c in t.columns]); ax.set_yticks(range(len(t.index)), t.index); ax.grid(False)
        ax.set_xlabel("Dominance\nthreshold"); ax.set_ylabel("Minimum unit size (clusters)" if i == 0 else "")
        # review candidate nodes (the number of settlement clusters that are review candidates in each cell)
        panel(ax, "abc"[i], "Review candidate\nnodes, " + {"vgae_medoid": "VGAE (440 units)", "redcap": "REDCAP (483 units)", "skater": "SKATER (483 units)"}[p])
    fig.canvas.draw(); tt = [a_.title.get_window_extent() for a_ in fig.axes]          # titles (a-c) must not run into the next panel's title
    assert all(tt[i].x1 < tt[i + 1].x0 - 0.04 * fig.dpi for i in range(2)), [(t_.x0, t_.x1) for t_ in tt]
    ax = fig.add_subplot(gs[0, 3])
    for i, p in enumerate(parts):
        v = lg[lg.partition == p].fe_pop_share_label_changed * 100
        ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), s=3, color=COL[p.split("_")[0]], lw=0, alpha=0.7)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1)
        ax.text(0.01, i - 0.36, f"median {np.median(v):.1f}%, max {v.max():.1f}%", fontsize=7.5, color=INK, ha="left", va="bottom",
                transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData), bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.2))
    ax.set_yticks(range(3), ["VGAE\n(representative\nrun)", "REDCAP", "SKATER"]); ax.yaxis.tick_right(); ax.spines["left"].set_visible(False); ax.spines["right"].set_visible(True)
    ax.invert_yaxis()                                             # same top-to-bottom order as panels a-c left to right
    ax.set_xlabel("Newly electrified population whose label\nchanges (%; 0% at the default rule)"); ax.grid(axis="y", visible=False)
    panel(ax, "d", "Labels: 162 threshold settings")
    elig = pd.read_csv(AUD / "A9_flags_summary_K8.csv").set_index("partition").units_ge30
    B.save(fig, "F6_threshold_sensitivity",
           "Sensitivity of the descriptive labels and of the review candidate nodes at K = 8 (representative VGAE run, 440 units; REDCAP and SKATER, 483 "
           "units). A review candidate node is a settlement cluster whose modelled technology differs from the dominant technology of its connected "
           "planning unit, in units with at least the minimum number of clusters and a dominant technology holding at least the dominance threshold of "
           "the newly electrified population. (a-c) Number of review candidate nodes over minimum unit size and dominance threshold; outlined cell: the "
           f"default rule (30 clusters, 0.60). Raw totals are not unit-count-matched: at the default rule {elig['vgae_medoid']} / {elig['redcap']} / "
           f"{elig['skater']} units are eligible for screening (at least 30 clusters). (d) Share of newly electrified population whose label differs from "
           "the default rule (grid 0.60, mini-grid 0.25, stand-alone PV 0.50, in that order) under 162 settings (the default and 161 alternatives: each "
           "threshold ±0.10, every rule order); vertical bar and text: median and maximum, against 0% at the default. GEP's chosen LCOE is the least-cost option among the stored technology costs, so by "
           "construction a review candidate node cannot point to a cheaper GEP alternative; review candidate nodes describe heterogeneity, not savings.",
           [RES / "F6_flag_grid.csv", RES / "F6_label_grid.csv", AUD / "A9_flags_summary_K8.csv"], {"flag_grid": fg, "label_grid": lg},
           weighting="counts (a-c); newly electrified population (d)", units="clusters; %")


# ------------------------------------------------------------------------------------------------------------ F7
def f7_stage13(B, act, part, adm1=None):             # earlier layout; superseded by f7 below, not used for the article figures
    ex, wn = pd.read_csv(RES / "F7_examples.csv"), pd.read_csv(RES / "F7_window_nodes.csv")
    windows = []                                                  # projected window extents for the locator insets
    u = part(MEDOID)["unit_K8_d0"].to_numpy(); fl = I.flags_of(u, act, I.shares(u, act))
    flagged = set(act.gep_id[fl.flag.to_numpy()])
    fig, axs = plt.subplots(len(ex), 3, figsize=(W2C, 58 * MM * len(ex)))
    roles = {"typical": "Typical unit", "high_population": "High-population unit", "technology_heterogeneous": "Lowest dominant-technology share",
             "spatially_economically_extreme": "Spatially or economically\nextreme unit"}
    for i, e in ex.iterrows():
        g = wn[wn.example == i]; x, y = proj(g.lon, g.lat); sel = g.in_selected_unit.to_numpy()
        for j, (meth, col_unit) in enumerate((("vgae", "vgae_unit"), ("redcap", "redcap_unit"), ("skater", "skater_unit"))):
            ax = axs[i, j]; mapaxes(ax)
            hit = g[col_unit].isin(set(g[col_unit][sel])) if meth != "vgae" else pd.Series(sel, index=g.index)
            ax.scatter(x[~hit.to_numpy()], y[~hit.to_numpy()], s=2.5, c=AXIS, lw=0, rasterized=True)
            if meth == "vgae":
                ax.scatter(x[hit.to_numpy()], y[hit.to_numpy()], s=3.5, c=COL[meth], lw=0, rasterized=True)
            else:                                                     # one shade per comparator unit, ordered west to east, so units can be told apart
                h = g[hit.to_numpy()]; hx = x[hit.to_numpy()]
                order = pd.Series(hx, index=h.index).groupby(h[col_unit]).mean().sort_values().index
                shade = {uid: SHADES[meth][k % len(SHADES[meth])] for k, uid in enumerate(order)}
                ax.scatter(hx, y[hit.to_numpy()], s=3.5, c=[shade[v] for v in h[col_unit]], lw=0, rasterized=True)
            if meth == "vgae":
                f = g.gep_id.isin(flagged).to_numpy() & sel
                ax.scatter(x[f], y[f], s=7, marker="x", c=INK, lw=0.5)
            if i == 0:
                ax.set_title({"vgae": "VGAE R6 (medoid): selected unit", "redcap": "REDCAP units sharing its clusters", "skater": "SKATER units sharing its clusters"}[meth], loc="center")
            if j == 0:
                ax.text(-0.04, 0.5, f"{roles.get(e.role, e.role)}\n{int(e.n_clusters)} clusters, {e.fe_population:,.0f} FE people\n"
                        f"label: {PLAN.get(e.planning_label, e.planning_label)}; flags: {int(e.n_flags)}",
                        transform=ax.transAxes, ha="right", va="center", fontsize=6, color=INK)
            if j > 0:
                n_in = int(g.loc[sel, col_unit].nunique())
                ax.text(0.5, -0.03, f"selected clusters lie in {n_in} {meth.upper()} unit{'s' if n_in != 1 else ''}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=6, color=INK2)
        windows.append((float(x.min()), float(x.max()), float(y.min()), float(y.max())))
        width = float(x.max() - x.min()); km = max(k for k in (2, 5, 10, 20, 25, 50, 100) if k <= 0.25 * width)
        for j in range(3):                                       # scale bar and north arrow on every map panel
            scalebar(axs[i, j], km=km, loc=(0.03, 0.02)); north(axs[i, j], loc=(1.05, 0.9))     # just outside the window, clear of points
    hd = [Line2D([], [], ls="", marker="o", ms=3, mfc=AXIS, mec="none", label="Other clusters in the window"),
          Line2D([], [], ls="", marker="o", ms=3, mfc=COL["vgae"], mec="none", label="Selected VGAE unit"),
          Line2D([], [], ls="", marker="o", ms=3, mfc=COL["redcap"], mec="none", label="REDCAP units sharing its clusters (shades alternate between units)"),
          Line2D([], [], ls="", marker="o", ms=3, mfc=COL["skater"], mec="none", label="SKATER units sharing its clusters (shades alternate between units)"),
          Line2D([], [], ls="", marker="x", ms=4, mec=INK, mew=0.6, label="Technology-heterogeneity flag")]
    fig.subplots_adjust(bottom=0.065)                             # less empty space between the last row and the legend
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, 0.0), frameon=False)
    if adm1 is not None:                                          # locator inset per row, from the verified ADM1 layer used in Fig 1
        for i, (x0, x1, y0, y1) in enumerate(windows):
            pos = axs[i, 0].get_position(); cy = 0.5 * (pos.y0 + pos.y1)       # the row label is centred on the panel: keep the inset below it
            ins = fig.add_axes([pos.x0 - 0.115, cy - 0.024 - 0.062, 0.085, 0.062])
            adm1.plot(ax=ins, color="#f4f3f0", edgecolor=INK2, lw=0.25)
            pad = 8.0                                             # km, so that a small window stays visible at inset scale
            ins.add_patch(plt.Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False, ec=INK, lw=0.8, zorder=5))
            mapaxes(ins); ins.set_xlim(*adm1.total_bounds[[0, 2]]); ins.set_ylim(*adm1.total_bounds[[1, 3]])
    het, xtr = (ex.set_index("role").loc[r] for r in ("technology_heterogeneous", "spatially_economically_extreme"))
    assert het.n_flags == 0 and xtr.n_flags == 0 and max(het.dominant_share, xtr.dominant_share) < 0.60 and het.planning_label == xtr.planning_label   # caption wording
    B.save(fig, "F7_illustrative_units",
           "Illustrative units chosen by a selection rule fixed before the comparison was run, from the medoid VGAE R6 realisation (K = 8), shown in identical "
           "windows for REDCAP and SKATER (483 units). Four rule-selected examples; illustrative, not a representative sample. Left: the selected VGAE unit "
           "(blue); × marks its technology-heterogeneity flags. Centre and right: clusters of every REDCAP (orange) or SKATER (green) unit that shares at least one "
           "cluster with the selected unit, one shade per unit; the number of comparator units holding the selected clusters is given below each panel. Grey: "
           "other clusters in the window. Windows are identical across a row. A comparator that splits the selected clusters into more units keeps more local "
           "cost variation, and the medoid has 440 units nationally against 483, so these panels show where information is lost; they are not a "
           "unit-count-matched comparison (the national matched-budget and count-bounding results are). Roles: typical (closest to the median on size, "
           "population, LCOE SD and extent); highest FE population; lowest dominant-technology share; and spatially or economically extreme (highest mean "
           "percentile of extent and within-unit LCOE SD; extreme by construction). Labels come from the sequential rule (grid >= 0.60, else mini-grid >= 0.25, "
           "else stand-alone PV >= 0.50, else mixed). Flags need a technology holding at least 0.60 of the unit's FE population, so the lowest-dominance unit "
           f"({100 * het.dominant_share:.0f}% {TECH[het.dominant]} by FE population) and the extreme unit ({100 * xtr.dominant_share:.0f}% {TECH[xtr.dominant]}) are "
           f"both labelled {PLAN[het.planning_label]} and have no flags. Units are connected on "
           "the k-NN graph; they are diagnostic regions, not project or service areas. Small insets at left locate each window (black box) within Zambia; "
           "province boundaries: geoBoundaries ADM1 (CC BY 4.0). Projection: Africa Albers equal-area.",
           [RES / "F7_examples.csv", RES / "F7_window_nodes.csv", RUN / "jobs" / MEDOID / "partitions.parquet", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson"))],
           {"examples": ex}, examples=int(len(ex)), weighting="counts", units="km")


# ------------------------------------------------------------------------------------------------------------ F8
def f8(B):
    d = pd.read_csv(RES / "F8_unit_sizes.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 62 * MM)); fig.subplots_adjust(left=0.07, right=0.98, wspace=0.22)   # full width (was 140 mm)
    for ax, col, lab, let in zip(axs, ("clusters", "fe_population"), ("Settlement clusters per unit", "Newly electrified population per unit"), "ab"):
        for p, ls in (("vgae_medoid", "-"), ("redcap", "--"), ("skater", ":")):
            v = np.sort(d[d.partition == p][col].to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COL[p.split("_")[0]], ls=ls, label=f"{LAB[p] if p != 'vgae_medoid' else 'VGAE (representative run)'}, {len(v)} units")
        ax.set_xscale("log"); ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,))); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1: "1", 10: "10", 100: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}.get(v, "")))
        ax.set_xlabel(f"{lab} (log scale)"); ax.set_ylabel("Share of units"); panel(ax, let, lab)
    fig.subplots_adjust(bottom=0.3); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7.5)   # below the panels
    B.save(fig, "F8_unit_size_ecdf", "Distributions of unit size (settlement clusters) and newly electrified population per connected planning unit at "
           "K = 8: the representative VGAE run (440 units; one run, not count-matched) and REDCAP and SKATER (483 units, the median VGAE unit count over 30 "
           "training runs; medians over runs in Table 3). Empirical cumulative distributions over units.", [RES / "F8_unit_sizes.csv"], {"unit_sizes": d}, weighting="unweighted over units", units="clusters; people")


# ------------------------------------------------------------------------------------------------------------ F9
def f9(B, part):
    d = pd.read_csv(RES / "F9_seed_metrics.csv"); t2 = pd.read_csv(RES / "T2_matched_comparison.csv")
    jobs = [f"neural__vgae__R6__primary_union8__vgae_R6{i:02d}" for i in range(30)]
    P = [part(j)["unit_K8_d0"].to_numpy() for j in jobs]
    A = np.eye(30)
    for i in range(30):
        for j in range(i + 1, 30):
            A[i, j] = A[j, i] = adjusted_rand_score(P[i], P[j])
    fig = plt.figure(figsize=(W2C, 70 * MM)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.35], wspace=0.6)
    mets = [("unit_wRMSE", "Weighted RMSE\n(USD/kWh)"), ("unit_W1", "Wasserstein-1\n(USD/kWh)"), ("unit_extent_km_median", "Median extent\n(km)"), ("unit_extent_km_popw_median", EXT_TITLE)]
    for k, (m, lab) in enumerate(mets):
        ax = fig.add_subplot(gs[0, k]); v = d[m].to_numpy()
        ax.scatter(np.random.default_rng(k).uniform(-0.25, 0.25, len(v)), v, s=7, color=COL["vgae"], lw=0, alpha=0.8, label="VGAE runs (30)")
        ax.plot([-0.35, 0.35], [np.median(v)] * 2, color=INK, lw=1)
        ax.scatter([0], [d.loc[d.seed_index == 24, m].iat[0]], s=22, facecolors="none", edgecolors=INK, lw=0.7, zorder=5, label="Representative run")
        for meth, ls, dx in (("redcap", "--", 0.62), ("skater", ":", 0.62)):
            cv = t2[(t2.K == 8) & (t2.metric == m) & (t2.comparator_method == meth)].comparator.iat[0]
            ax.axhline(cv, color=COL[meth], ls=ls, lw=1.0, label=f"{LAB[meth]} (483 units)")
        ax.set_xlim(-0.6, 0.6); ax.set_xticks([]); ax.grid(axis="x", visible=False); panel(ax, "abcd"[k], lab)
        if k == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.04), ncol=2, fontsize=7)
    ax = fig.add_subplot(gs[0, 4]); im = ax.imshow(A, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks([0, 10, 20, 29], [0, 10, 20, 29]); ax.set_yticks([0, 10, 20, 29], [0, 10, 20, 29]); ax.set_xlabel("Run"); ax.set_ylabel("Run")
    ax.add_patch(plt.Rectangle((23.5, -0.5), 1, 30, fill=False, ec=INK, lw=0.6)); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Adjusted Rand index", fontsize=7); cb.outline.set_visible(False)
    panel(ax, "e", "Agreement between runs, K = 8")
    off = A[np.triu_indices(30, 1)]
    B.save(fig, "F9_seed_variability",
           "Variability across the 30 VGAE training runs at K = 8. (a-d) Each run against REDCAP and SKATER at 483 units (the median VGAE unit count; runs "
           "have 382-543 units); black bar: median of the 30 runs; ring: the representative run (440 units; the run most similar to the other 29), whose "
           "values differ from the median (e.g. lower population-weighted median unit extent 116.8 against 100.9 km). (e) Pairwise adjusted Rand index of "
           f"units between runs (median {np.median(off):.2f}, range {off.min():.2f}-{off.max():.2f}); outlined column: the representative run.",
           [RES / "F9_seed_metrics.csv", RES / "T2_matched_comparison.csv"] + [RUN / "jobs" / j / "partitions.parquet" for j in jobs],
           {"seed_metrics": d, "ari_matrix": pd.DataFrame(A)}, n_seeds=30, weighting="FE population for wRMSE, W1 and weighted extent", units="USD/kWh; km; ARI")


# ------------------------------------------------------------------------------------------------------------ F10
def tranche_stats(lab, act, ei, ej):
    """Rank 1-K by FE-weighted mean LCOE (within the method), with clusters, FE population, lower FE-weighted LCOE quantiles and the number of
    connected fragments of each tranche on the primary graph. Returns (rank per cluster, one row per tranche)."""
    lab = I.canonical(lab); w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    K = int(lab.max() + 1); mean = np.bincount(lab, w * l, K) / np.bincount(lab, w, K)
    rank = np.empty(K, int); rank[np.argsort(mean, kind="stable")] = np.arange(1, K + 1)
    units = I.units_from_labels(lab, ei, ej); rows = []
    for t in range(K):
        m = lab == t
        rows.append({"rank": int(rank[t]), "clusters": int(m.sum()), "fe_population": float(w[m].sum()), "fe_weighted_mean_lcoe": float(mean[t]),
                     **{f"lcoe_wq{int(round(q * 100)):02d}": float(I._wquantile(l[m], w[m], q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90)},
                     "fragments_8nn": int(len(np.unique(units[m])))})
    return rank[lab], pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)


TOWNS10 = ["Lusaka", "Kitwe", "Ndola", "Kabwe", "Livingstone", "Chipata", "Kasama", "Mongu", "Solwezi", "Mansa"]


def f10_stage14(B, act, adm1, places, part):        # earlier layout; superseded by f10 below, not used for the article figures
    ids = act.gep_id.to_numpy(); gpath = O / "graph" / "primary_union8.parquet"; ei, ej = I.edge_index(pd.read_parquet(gpath), ids)
    srcs = {"vgae": (MEDOID, "VGAE R6, medoid realisation (seed 24)"), "kmeans": (KMEANS0, "k-means on R6 features (seed 0 of 5)"),
            "costbins_tie_aware": (TIEBINS, "Tie-aware LCOE cost bins")}
    x, y = proj(act.lon_deg, act.lat_deg); ranks, stats = {}, []
    for k, (job, _) in srcs.items():
        r, s = tranche_stats(part(job)["label_K8_d0"].to_numpy(), act, ei, ej); ranks[k] = r; stats.append(s.assign(method=k, job_id=job))
    st = pd.concat(stats, ignore_index=True)
    kjobs = [f"btu__kmeans__R6__primary_union8__kmeans_features{i:02d}" for i in range(5)]
    km = [part(j)["label_K8_d0"].to_numpy() for j in kjobs]
    ari_km = [adjusted_rand_score(km[i], km[j]) for i in range(5) for j in range(i + 1, 5)]
    f2 = pd.read_csv(RES / "F2_band_map.csv"); assert (f2.band_lcoe_rank.to_numpy() == ranks["vgae"]).all()      # same ranking as the validated F2 data
    cmap = ListedColormap(TR8); order = np.random.default_rng(0).permutation(len(act))
    fig = plt.figure(figsize=(W2C, 182 * MM)); gs = fig.add_gridspec(2, 2, wspace=0.04, hspace=0.1)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
    pl = places[places.NAME.isin(TOWNS10)]; px, py = proj(pl.LONGITUDE, pl.LATITUDE)
    for i, (ax, (k, (job, title))) in enumerate(zip(axs, srcs.items())):
        adm1.plot(ax=ax, color="#f4f3f0", edgecolor="none", zorder=0)
        ax.scatter(x[order], y[order], c=ranks[k][order], cmap=cmap, vmin=0.5, vmax=8.5, s=0.9, lw=0, rasterized=True, zorder=2)
        adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=3)
        ax.plot(px, py, ls="", marker="o", ms=2.4, mfc="white", mec=INK, mew=0.5, zorder=5)
        if i == 0:
            for xx, yy, nm in zip(px, py, pl.NAME):
                dx, dy, ha = TOWN_OFF.get(nm, (12, 8, "left"))
                ax.text(xx + dx, yy + dy, nm, fontsize=6, color=INK, zorder=6, ha=ha, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.2))
        mapaxes(ax); scalebar(ax); north(ax, loc=(0.93, 0.27))  # lower right: clear of the cluster points
        s = st[st.method == k]
        hd = [Line2D([], [], ls="", marker="s", ms=4, mfc=TR8[int(r["rank"]) - 1], mec="none", label=f"{int(r['rank'])}: {r.fe_weighted_mean_lcoe:.4f}") for _, r in s.iterrows()]
        ax.legend(handles=hd, title="Rank: FE-weighted mean\nLCOE (USD/kWh)", loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, title_fontsize=6,
                  handletextpad=0.2, labelspacing=0.25, columnspacing=0.8, alignment="left", borderaxespad=0.2)     # top left, above the map data
        ax.text(0.98, 0.02, f"{s.fragments_8nn.sum() / len(s):.1f} connected fragments\nper tranche (8-NN graph,\nthis realisation)", transform=ax.transAxes,
                fontsize=6, va="bottom", ha="right", color=INK2)
        panel(ax, "abc"[i], title)
    ax = fig.add_subplot(gs[1, 1]); labels = {"vgae": "VGAE R6 (medoid)", "kmeans": "k-means R6", "costbins_tie_aware": "Cost bins (tie-aware)"}
    for i, k in enumerate(srcs):
        for _, r in st[st.method == k].iterrows():
            yy = 2 - i + (r["rank"] - 4.5) * 0.085; col = TR8[int(r["rank"]) - 1]
            ax.plot([r.lcoe_wq25, r.lcoe_wq75], [yy, yy], color=col, lw=1.2, solid_capstyle="butt", zorder=2)
            ax.plot(r.fe_weighted_mean_lcoe, yy, ls="", marker="o", ms=3.2, mfc=col, mec="white", mew=0.4, zorder=3)
        ax.text(0.02, 2 - i + 0.42, labels[k], transform=ax.get_yaxis_transform(), fontsize=6.5, fontweight="bold", color=INK, va="center", ha="left")
    ax.set_yticks([]); ax.set_ylim(-0.5, 2.55); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
    ax.set_xscale("log"); plainlog(ax); ax.set_xlabel("Cluster LCOE (USD/kWh, log scale)")
    ax.text(0.98, 0.02, "dot: FE-weighted mean; bar: FE-weighted interquartile\nrange (lower weighted quantiles); rank 1 lowest in each group",
            transform=ax.transAxes, fontsize=6, ha="right", va="bottom", color=INK2)
    panel(ax, "d", "All 24 tranches on one absolute LCOE scale")
    ari_min = min(ari_km); ari_floor = np.floor(ari_min * 100) / 100          # a true lower bound at two decimals (never rounded up)
    t3p = ROOT / "revision" / "docs" / "publication_prep_2026-11-18" / "PUBLICATION_TABLES" / "Table3.csv"
    t3 = pd.read_csv(t3p).set_index("Method")["LCOE R² between tranches (FE-population-weighted)"]
    r2 = {k: f"{t3[m]:.2f}" for k, m in (("vgae", "VGAE (30 seeds)"), ("kmeans", "k-means (5)"), ("bins", "Cost bins, tie-aware"))}
    srcfiles = [O / "data" / "fq2_nodes.parquet", gpath, RES / "F2_band_map.csv", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")),
                next((LAY / "naturalearth_10m_populated_places").glob("*.zip")), t3p] + [RUN / "jobs" / j / "partitions.parquet" for j in [MEDOID, TIEBINS] + kjobs]
    B.save(fig, "F10_cross_method_tranche_maps",
           "Tranches at K = 8 from three method families on one map extent, drawn with one ordinal palette. Colour gives each tranche's rank by FE-weighted mean "
           "LCOE within its own method (1 = lowest); equal colours mean equal rank, not equal cost. Each legend gives the method's own tranche means, and (d) places "
           "all 24 tranches on one absolute LCOE scale. (a) VGAE R6, medoid realisation (seed 24); between-seed unit ARI has median 0.55 over 30 seeds, so this "
           f"is one of many weakly agreeing realisations. (b) k-means on the same six R6 features (seed 0 of 5; pairwise ARI between the five seeds {ari_floor:.2f} or "
           "more). (c) Tie-aware equal-FE-population bins of cluster LCOE. VGAE tranches overlap widely in LCOE (between-tranche LCOE R² "
           f"{r2['vgae']}, against {r2['kmeans']} for k-means and {r2['bins']} for tie-aware cost bins; Table 3), so their colour order ranks "
           "tranche means, not cost classes. Tranches are first-stage aggregation groups, not connected planning units: each splits into many connected "
           "fragments on the 8-NN graph (per-tranche mean for the realisation shown, lower right of each map; medians over seeds in Table 3). Points are cluster "
           "centroids drawn in a fixed random order; adjacent ranks differ by one lightness step, and the darkest ranks (6-8) are hard to tell apart on the "
           "maps, so read values from the legends and (d). (d) FE-weighted mean (dot) and FE-weighted interquartile range (bar; lower weighted quantiles) of "
           "cluster LCOE within each tranche; C1 and C2 LCOEs cover different horizons. Province boundaries: geoBoundaries ADM1 (CC BY 4.0); towns: Natural "
           "Earth (public domain), labelled in (a). Projection: Africa Albers equal-area. No electricity network is shown.",
           srcfiles, {"tranche_stats": st, "palette": pd.DataFrame({"rank": range(1, 9), "hex": TR8})},
           n_nodes=int(len(act)), K=8, kmeans_seed_ari_min=float(ari_min), weighting="FE population (tranche means and quantiles); clusters drawn unweighted",
           units="USD/kWh; km", palette="ordinal one-hue ramp, rank within method")


# ------------------------------------------------------------------------------------------------------------ S1-S3
def s1(B):
    md = pd.read_csv(S7 / "E3_match_distance_ecdf.csv"); ov = pd.read_csv(S7 / "E3_overlap_fraction_ecdf.csv"); sm = json.loads((S7 / "summary.json").read_text())["E3"]
    h, r = sm["historical_matching"], sm["revised_support"]
    assert r["dre_csv_records"] - 2 == h["settlements_matched"] and "5.93 km" in h["excluded_record"]    # caption: official - Lusaka - one match at 5.93 km
    # the coverage panel of the former Fig 1c becomes (c); (a) and (b) keep the millimetre geometry of the 66 mm figure
    H0, H = 66.0, 128.0
    fig = plt.figure(figsize=(W2C, H * MM))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.985, wspace=0.2, top=1 - H0 * (1 - 0.86) / H, bottom=1 - H0 * (1 - 0.17) / H)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax = axs[0]; ax.step(md.match_distance_km, md.ecdf, where="post", color=INK2, lw=1.0)
    for x, lb in ((1, "1 km"), (2, "2 km"), (5, "5 km cut-off")):
        ax.axvline(x, color=MUTED, lw=0.6, ls=(0, (2, 2))); ax.text(x * 1.05, 0.42, lb, fontsize=7, color=INK2, rotation=90, va="bottom")
    ax.set_xscale("log"); ax.set_xlabel("Distance from DRE settlement to nearest GEP centroid (km, log scale)"); ax.set_ylabel(f"Share of matched DRE settlements (n = {h['settlements_matched']:,})")
    tb_ = ax.text(0.02, 0.97, f"{h['settlements_matched']:,} settlements →\n{h['unique_gep_records']:,} GEP records;\n"
            f"{h['gep_records_shared']:,} records shared\nby {h['settlements_on_shared_records']:,} settlements\n"
            f"median {h['distance_km']['50%']:.3f} km;\n99th percentile {h['distance_km']['99%']:.2f} km;\nmax {h['distance_km']['max']:.2f} km\n"
            f"{100 * h['share_matched_record_not_overlapping_settlement']:.1f}% of matched DRE\nsettlements have no overlap\nwith the matched GEP polygon",
            fontsize=7, va="top", ha="left", color=INK, transform=ax.transAxes)     # narrow block, left of the curve (no box hiding the curve)
    # the share is over the 24,550 matched settlements (evidence_s7.e3_matching: 1 - mean of 'the matched GEP
    # cluster polygon intersects the settlement polygon' over settlements), so 'matched DRE settlements' is the exact population of the statistic
    plainlog(ax); ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,))); ax.set_xlim(3e-4, 8)
    panel(ax, "a", "Nearest-centroid matching distances")
    fig.canvas.draw(); bb_ = tb_.get_window_extent().expanded(1.02, 1.02)          # the text block stays clear of the curve
    cx_, cy_ = ax.transData.transform(np.c_[md.match_distance_km, md.ecdf]).T
    assert not ((cx_ > bb_.x0) & (cx_ < bb_.x1) & (cy_ > bb_.y0) & (cy_ < bb_.y1)).any(), "S1 (a): text block overlaps the curve"
    ax = axs[1]
    ax.step(ov.frac_of_gep, ov.ecdf, where="post", color=INK2, lw=1.0, label="GEP cluster polygon")          # neutral: not methods
    ax.step(ov.frac_of_dre, ov.ecdf, where="post", color=MUTED, lw=1.0, ls="--", label="DRE settlement polygon")
    ax.set_xlabel("Overlap of the largest-overlap pair (fraction of polygon area)"); ax.set_ylabel(f"Share of linked settlement clusters (n = {r['clusters_in_F']:,})")
    ax.legend(loc="upper left", fontsize=7.5, title="Overlap as a share of the", title_fontsize=7.5, alignment="left")   # clear of the curves
    ax.set_ylim(0, 1.05)
    panel(ax, "b", "Spatial overlap between GEP and\nDRE settlement polygons")
    cov = pd.read_csv(O / "data" / "fq2_coverage.csv"); c = cov.set_index("fe_tech").loc[["Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV", "All"]]
    a3 = fig.add_axes([(0.07 * 190 + 22.0) / 190, 1 - (H0 + 8.0 + 46.0) / H, 100.8 / 190, 46.0 / H])
    coverage_panel(a3, c, "c", legend_kw=dict(loc="center left", bbox_to_anchor=(1.03, 0.5)))
    B.save(fig, "S1_matching_and_overlap",
           "Settlement linkage. (a) Nearest-centroid matching distances of the earlier linkage, kept for reference: each DRE settlement matched to its nearest GEP cluster centroid (haversine "
           f"distance; matches over 5 km excluded). The official DRE file has {r['dre_csv_records']:,} records; the earlier working copy held "
           f"{r['dre_csv_records'] - 1:,} (Lusaka was lost before matching) and one match at 5.93 km was excluded, leaving the "
           f"{h['settlements_matched']:,} settlements shown; matching was many-to-one, so additive GEP quantities were duplicated (see the relation to the "
           "original analysis in the SI). (b) Spatial "
           "overlap between GEP and DRE settlement polygons, the linkage used here: the linked settlement clusters are the GEP clusters whose polygons intersect a DRE settlement polygon, each counted once; overlap "
           f"fractions describe the largest-overlap pair. {r['overlap_pairs']:,} intersecting pairs; {r['settlements_overlapping_F']:,} of "
           f"{r['dre_csv_records']:,} settlements intersect a linked cluster; {100 * r['clusters_with_1_overlap_share']:.1f}% of linked clusters intersect "
           f"one settlement. Clusters in the analysis with overlap below 1% of both polygons: {r['active_lt1pct_of_both']}; below 5% of the GEP polygon: "
           f"{r['active_lt5pct_of_gep']} (including the {r['active_lt1pct_of_both']}). They hold 0.84% of the newly electrified population; excluding them "
           "with units held fixed changes wRMSE and W1 by at most 0.0003 USD/kWh and leaves the order of the methods unchanged. "
           + COVERAGE_CAP.format(lead="(c) Coverage of the national scenario", popdef=POPDEF),
           [S7 / "E3_match_distance_ecdf.csv", S7 / "E3_overlap_fraction_ecdf.csv", S7 / "summary.json", O / "data" / "fq2_coverage.csv"],
           {"historical": md, "overlap": ov, "coverage": c.reset_index()},
           n_settlements=h["settlements_matched"], n_F=r["clusters_in_F"], units="km; fraction; million people",
           weighting="unweighted counts (settlements in a; clusters in b); newly electrified population in (c)")


def s2(B):
    d = pd.read_csv(S7 / "E2_band_vs_unit_summary.csv"); br = pd.read_csv(S7 / "E2_band_unit_rows.csv")
    sel = [("vgae|R6", COL["vgae"], "o", "-", "VGAE (median and range over 30 runs)"), ("gae|R6", INK2, "s", "--", "GAE (no probabilistic term)"), ("smoothing_h2|R6", INK2, "^", ":", "Neighbourhood averaging (no training)"),
           ("kmeans|R6", INK2, "D", "-.", "k-means"), ("costbins_historical|fe_lcoe", INK2, "X", (0, (1, 1)), "Cost bins (equal count)")]
    pan = [("band_weighted_largest_component_share", "Share of clusters in their\ntranche's largest connected part"), ("band_mean_components", "Connected parts\nper tranche (mean)"),
           ("band_curve_max_jump", "Tranche largest adjacent\nLCOE jump (USD/kWh)"), ("band_curve_sd_jump", "Tranche spread (SD) of\nadjacent jumps (USD/kWh)"),
           ("unit_curve_max_jump", "Unit largest adjacent\nLCOE jump (USD/kWh)"), ("band_wRMSE", "Tranche weighted\nRMSE (USD/kWh)")]
    v = br[(br.family == "neural") & (br.method == "vgae") & (br.features == "R6") & (br.graph == "primary_union8")]
    fig, axs = plt.subplots(2, 3, figsize=(W2C, 118 * MM)); axs = axs.ravel()
    for ax, (m, lab), let in zip(axs, pan, "abcdef"):
        for cfg, col, mk, ls, lb in sel:
            g = d[d.config == cfg].sort_values("K")
            ax.plot(g.K, g[m], color=col, marker=mk, ms=2.8, ls=ls, lw=1.0 if col == COL["vgae"] else 0.8, mfc=col if col == COL["vgae"] else "white", label=lb)
        rng = v.groupby("K")[m].agg(["min", "max"]); ax.fill_between(rng.index, rng["min"], rng["max"], color=COL["vgae"], alpha=0.15, lw=0)
        for cfg, mk, lb in (("coordinate|-", "P", "Location only"), ("random|-", "*", "Random grouping")):   # diagnostic controls, not bounds
            g = d[(d.config == cfg) & (d.K == 8)]
            ax.plot(g.K, g[m], ls="", marker=mk, ms=4.5, mfc="white", mec=INK, mew=0.7, label=f"{lb}, K = 8")
        if m == "band_wRMSE":
            g = d[d.config == "vgae|R6"].sort_values("K"); ax.plot(g.K, g.unit_wRMSE, color=COL["vgae"], ls="--", lw=0.8, label="VGAE units (median)")
        ax.set_xticks([4, 6, 8, 12, 16]); ax.set_xlabel("K (number of tranches)"); panel(ax, let, lab)
        if m == "band_mean_components":
            ax.set_yscale("log"); plainlog(ax, "y")
    h, l = axs[-1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.16, hspace=0.85, wspace=0.3)
    B.save(fig, "S2_contiguity_and_jumps_by_K",
           "Tranche contiguity and jumps along the access-cost curve against K (the number of tranches). (a) Share of all settlement clusters that lie in "
           "the largest connected part of their own tranche on the 8-nearest-neighbour graph. (b) Mean number of connected parts per tranche. (c-e) Jumps: "
           "differences between consecutive population-weighted tranche (or unit) mean LCOEs along the ordered access-cost curve (largest; standard "
           "deviation). (f) Weighted RMSE of the tranches against that of the VGAE units formed from them; units refine tranches, so unit error is never "
           "larger. VGAE: median and range over 30 training runs; GAE (no probabilistic term): 10 runs; neighbourhood averaging (no training) and k-means: "
           "5 runs (medians). Cost bins (equal count): equal numbers of clusters per bin, ties split by order. Location only (k-means on coordinates) and "
           "random grouping (5 runs each, K = 8; Table 2) are diagnostic controls, not bounds. Jumps are descriptive, not performance measures: random "
           "grouping, whose tranches all sit near the overall mean, has the smallest jumps.",
           [S7 / "E2_band_vs_unit_summary.csv", S7 / "E2_band_unit_rows.csv"], {"summary": d}, n_seeds={"VGAE R6": 30, "GAE R6": 10, "smoothing_h2": 5, "kmeans R6": 5},
           weighting="FE population (means, wRMSE); counts (contiguity)", units="USD/kWh; share; components")


def s3(B):
    d = pd.read_csv(S7 / "E1_probes_summary.csv")
    reps = ["vgae|R6", "vgae|R6|300 epochs", "gae|R6", "vgae|R5", "vgae|X4", "vgae_topology|none", "untrained Â^1X (6-d)", "untrained Â^2X (6-d)", "untrained Â^4X (6-d)",
            "input R6 features (6-d)", "coordinates (2-d)", "random Gaussian (8-d, null)"]
    names = {"vgae|R6": "VGAE (30)", "vgae|R6|300 epochs": "VGAE, longer training (10)", "gae|R6": "GAE, no probabilistic term (10)",
             "vgae|R5": "VGAE without the LCOE feature (10)", "vgae|X4": "VGAE, external features only (10)", "vgae_topology|none": "Graph-only VGAE (10)",
             "untrained Â^1X (6-d)": "Neighbourhood averaging, 1 hop", "untrained Â^2X (6-d)": "Neighbourhood averaging, 2 hops",
             "untrained Â^4X (6-d)": "Neighbourhood averaging, 4 hops", "input R6 features (6-d)": "Input features (six)", "coordinates (2-d)": "Location only",
             "random Gaussian (8-d, null)": "Random (null)"}
    tg = json.loads((S7 / "summary.json").read_text())["E1_probes"]["targets"]
    nice = {"log1p_pop2020": "size", "demand_tier_binary01": "demand tier", "solar_pvout": "solar resource", "log1p_mv_dist": "MV distance", "fe_lcoe": "LCOE",
            "log_investment_per_person": "investment intensity", "x_km": "x (km)", "y_km": "y (km)"}       # Table 1 feature names
    tl = [("own: " if t.startswith("own:") else "location: " if t.startswith("coord:") else "neighbours: ") + nice[t.split(":", 1)[1]] for t in tg]
    fig, axs = plt.subplots(2, 1, figsize=(W2C, 178 * MM))          # stacked, full width: 6 pt cell values fit
    for ax, col, let, lab in zip(axs, ("linear_R2", "knn10_R2"), "ab", ("Linear probe, out-of-fold R²", "10-nearest-neighbour probe, out-of-fold R²")):
        M = d.pivot_table(index="representation", columns="target", values=col).loc[reps, tg].to_numpy()
        im = ax.imshow(M, cmap=NEUTRAL_SEQ.with_extremes(under="#e8b9b9"), vmin=0, vmax=1, aspect="auto"); ax.grid(False)     # below 0: rose, not clipped
        for (i, j), val in np.ndenumerate(M):
            s = f"{val:.2f}"                                           # a value just below 0 prints as -0.00, matching its rose shading
            ax.text(j, i, s, ha="center", va="center", fontsize=7.5, color="white" if val > 0.55 else INK)
        ax.set_xticks(range(len(tg)), tl if let == "b" else [], rotation=45, ha="right", fontsize=7.5); ax.set_yticks(range(len(reps)), [names[r] for r in reps], fontsize=7.5)
        ax.axvline(5.5, color="white", lw=2); ax.axvline(11.5, color="white", lw=2); panel(ax, let, lab)
    fig.subplots_adjust(hspace=0.12, left=0.225, right=0.94, top=0.935, bottom=0.165)     # within 190 mm
    cb = fig.colorbar(im, ax=axs.tolist(), fraction=0.02, pad=0.01, extend="min"); cb.set_label("R² (shading from 0 to 1)", fontsize=7.5); cb.outline.set_visible(False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#e8b9b9", ec="none")], loc="upper right", bbox_to_anchor=(0.95, 1.0), fontsize=7.5, handlelength=1.6,
               labels=["R² below 0 (worse than predicting the mean): shaded rose, colour clipped at 0;\nprinted values rounded to two decimals (-0.00: below 0 before rounding)"])
    B.save(fig, "S3_embedding_probes",
           "What the learned representations preserve: out-of-fold R² (5 random folds; not spatially blocked, so spatial autocorrelation may favour the "
           "nearest-neighbour probe) for predicting each settlement cluster's own six features ('own'; names as in Table 1), their mean over the cluster "
           "and its graph neighbours ('neighbours') and its location, from each representation. (a) Linear probe. (b) 10-nearest-neighbour probe in the "
           "representation's own geometry (the geometry k-means uses). Learned rows: medians over training runs (number in brackets); longer training: 300 "
           "epochs; external features only: no GEP model outputs among the features; graph-only VGAE: the graph without features. Reference rows: "
           "neighbourhood averaging without training (1, 2 and 4 hops), the input features, location and a random null. Values below 0 (worse than "
           "predicting the mean) are shaded rose, their colour clipped at 0 (key at top right); the printed values are rounded to two decimals, and -0.00 marks a "
           "value below 0 before rounding. The graph-only VGAE recovers almost none of a cluster's own LCOE with the linear "
           "probe (R² near 0) but part of it with the 10-nearest-neighbour probe, so near-zero linear recovery does not mean the embedding holds no cost "
           "information. Evaluation probes only; no model was retrained.",
           [S7 / "E1_probes_summary.csv", S7 / "E1_probes_long.csv"], {"probes": d}, folds=5, knn=10, units="R²")


# ============================================================================================================ figure set, part 1
# Option C figure set: the submitted figure concepts restored on the corrected outputs.
# Article numbering: Fig 1 = F1, Fig 2 = FIGURE2 schematic (separate script), Fig 3 = F10, Fig 4 = F11, Fig 5 = F12, Fig 6 = F4, Fig 7 = F3, Fig 8 = F7;
# SI: S1 = S1, S2 = S2, S3 = S3, S4 = F5, S5 = F6, S6 = F8, S7 = F9, S8 = S8 (tranche profiles; replaces the optional unit-LCOE maps F2).
FIGNUM = {"F1_study_area": "Fig 1", "F10_cross_method_tranche_maps": "Fig 3", "F11_tranche_coherence_cost": "Fig 4", "F12_planning_units": "Fig 5",
          "F4_budget_curves": "Fig 6", "F3_supply_curves": "Fig 7", "F7_illustrative_units": "Fig 8", "S1_matching_and_overlap": "Fig S1",
          "S2_contiguity_and_jumps_by_K": "not in the SI (dropped 25 Nov; still rendered)", "S8_tranche_profiles": "Fig S2", "F5_k_tradeoff": "Fig S3",
          "F8_unit_size_ecdf": "Fig S4", "F6_threshold_sensitivity": "Fig S5", "S3_embedding_probes": "Fig S6",
          "F9_seed_variability": "not in the SI (dropped 25 Nov; still rendered)", "GA_graphical_abstract": "Graphical abstract",   # SI renumbered
          "F1_study_area_proposal_two_panel": "Alternative layout (not in the manuscript set)",
          "S_coverage_proposal": "Alternative layout (not in the manuscript set)"}
PP = ROOT / "revision" / "docs" / "publication_prep_2026-11-18"; T3P = PP / "PUBLICATION_TABLES" / "Table3.csv"
TOWNS13 = ["Lusaka", "Kitwe", "Ndola", "Kabwe", "Kasama", "Chipata", "Livingstone", "Choma", "Solwezi", "Mongu", "Mansa", "Chinsali", "Mpika"]
TOWNS_F1 = ["Lusaka", "Ndola", "Kabwe", "Kasama", "Chipata", "Livingstone", "Solwezi", "Mongu", "Mansa", "Chinsali"]   # provincial capitals; Chinsali (Muchinga's capital since 2011) added so all ten are labelled
PROV_OFF = {"Northern": (-70, 60), "Central": (-110, -60), "Lusaka": (60, -70), "Eastern": (40, 50), "Luapula": (-25, 40), "Copperbelt": (-95, -75), "Southern": (-30, 40),
            "Muchinga": (110, 20), "North-Western": (-70, -60), "Western": (0, 0)}       # North-Western moved clear of a hydro marker
LIGHT = "#dcdbd4"                                                      # clusters outside the item of interest on technology/label maps


# Fig-1-only label offsets (km), chosen with a conflict check (label boxes against each other, the hydro
# diamonds and the capital markers; asserted in f1); Fig 3 keeps TOWN_OFF. Kasama below its marker, Mansa to its left (both clear of hydro
# diamonds); Northern higher, North-Western and Luapula further left (clear of hydro diamonds); Central left of Kabwe; Western below Mongu.
TOWN_OFF_F1 = TOWN_OFF | {"Kasama": (-14, 2, "right"), "Mansa": (-42, 8, "right"), "Chinsali": (14, -24, "left")}   # 29 Nov: Kasama left of its marker, Chinsali lower right
PROV_OFF_F1 = PROV_OFF | {"Northern": (-40, 78), "Luapula": (-80, 30), "North-Western": (-100, 5), "Central": (-150, -10), "Western": (0, -105),
                          "Muchinga": (110, 0)}       # 29 Nov: Muchinga lowered, clear of the Chinsali label


def towns(ax, places, names, label=True, fs=5.8, off=None):
    pl = places[places.NAME.isin(names)]; px, py = proj(pl.LONGITUDE, pl.LATITUDE); out = []
    for x, y, nm in zip(px, py, pl.NAME):
        ax.plot(x, y, marker="*" if nm == "Lusaka" else "o", ms=5 if nm == "Lusaka" else 2.6, mfc="white", mec=INK, mew=0.6, zorder=6)
        if label:
            dx, dy, ha = (TOWN_OFF if off is None else off).get(nm, (12, 8, "left"))
            out.append(ax.text(x + dx, y + dy, nm, fontsize=fs, color=INK, zorder=7, ha=ha, bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.3)))
    return out


def label_conflicts(fig, ax, texts, points, clear_mm=1.0):
    """Label boxes (display space) that overlap each other or lie within clear_mm of a marker centre (points: list of (x, y, name) in data
    coordinates; a label is not checked against its own marker)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bb = [(t.get_text(), t.get_window_extent(r)) for t in texts]; c = clear_mm * fig.dpi / 25.4; out = []
    P = [(ax.transData.transform((x, y)), nm) for x, y, nm in points]
    for i, (k1, b1) in enumerate(bb):
        out += [f"{k1} / {k2}" for k2, b2 in bb[i + 1:] if b1.overlaps(b2)]
        out += [f"{k1} / marker {nm}" for (u, v), nm in P if nm != k1 and b1.x0 - c < u < b1.x1 + c and b1.y0 - c < v < b1.y1 + c]
    return out


def diag(units, act):
    """Units, technology shares, descriptive planning labels (one per unit) and technology-heterogeneity flags, with the audited rules (independent.py)."""
    u = I.canonical(units); sh = I.shares(u, act); return u, sh, I.labels_of(sh), I.flags_of(u, act, sh)


def partitions(part):
    return {"vgae_medoid": part(MEDOID)["unit_K8_d0"].to_numpy(), "redcap": part(U483["redcap"])["unit"].to_numpy(), "skater": part(U483["skater"])["unit"].to_numpy()}


PNAME = {"vgae_medoid": "VGAE, representative run (440 units)", "redcap": "REDCAP (483 regions)", "skater": "SKATER (483 regions)"}


def f1_stage14(B, n, adm1, adm2, places):           # earlier layout; superseded by f1 below, not used for the article figures
    """Fig 1: GEP first-electrification technology of the analytical universe (the submitted Fig 2 concept on the corrected sample), cohorts and coverage."""
    ex = pd.read_parquet(O / "data" / "fq2_exclusions.parquet")
    gep = pd.read_csv(os.environ["ZVR_GEP_CSV"], usecols=["id", "X_deg", "Y_deg"])
    res = ex[ex.cohort.isin(["C1", "C2"])].merge(gep, left_on="gep_id", right_on="id")
    cov = pd.read_csv(O / "data" / "fq2_coverage.csv"); act = n[n.active]; c0 = n[n.cohort == "C0"]
    fig = plt.figure(figsize=(W2C, 150 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[1.62, 1], height_ratios=[1, 1.05], wspace=0.32, hspace=0.45)
    ax = fig.add_subplot(gs[:, 0])
    rx, ry = proj(res.X_deg, res.Y_deg)
    ax.hexbin(rx, ry, gridsize=95, mincnt=1, bins="log", cmap=LinearSegmentedColormap.from_list("g", ["#f2f1ee", "#d6d5cd"]), linewidths=0, zorder=1, rasterized=True)
    adm2.boundary.plot(ax=ax, color=AXIS, lw=0.2, zorder=2); adm1.boundary.plot(ax=ax, color=INK2, lw=0.6, zorder=4)
    x0, y0 = proj(c0.lon_deg, c0.lat_deg); ax.scatter(x0, y0, s=0.3, c=MUTED, lw=0, zorder=2.5, rasterized=True)
    a = act.iloc[np.random.default_rng(0).permutation(len(act))]; x, y = proj(a.lon_deg, a.lat_deg)
    ax.scatter(x, y, s=0.6, c=a.fe_technology.map(TECHCOL).to_numpy(), lw=0, zorder=3, rasterized=True)
    h = act[act.fe_technology == "MG_Hydro"]; hx, hy = proj(h.lon_deg, h.lat_deg)
    ax.scatter(hx, hy, s=10, marker="D", c=TECHCOL["MG_Hydro"], edgecolors="white", linewidths=0.3, zorder=3.6)
    towns(ax, places, TOWNS13)
    for _, r in adm1.iterrows():
        c = r.geometry.representative_point(); dx, dy = PROV_OFF.get(r.shapeName, (0, 0))
        ax.text(c.x + dx, c.y + dy, r.shapeName.upper(), fontsize=6, color=INK2, ha="center", zorder=5, alpha=0.9, path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")])
    mv = mv_layer()
    if mv is not None:
        gproj(mv).plot(ax=ax, color=INK2, lw=0.3, alpha=0.7, zorder=2.5)
    mapaxes(ax); scalebar(ax); north(ax, loc=(0.08, 0.88))
    loc = ax.inset_axes([0.78, 0.03, 0.2, 0.19]); af = gpd.read_file(NE0); af = af[af.CONTINENT == "Africa"].to_crs(CRS)
    af.plot(ax=loc, color="#f0efec", edgecolor=AXIS, lw=0.2); af[af.ADM0_A3 == "ZMB"].plot(ax=loc, color=INK2, edgecolor=INK, lw=0.3); mapaxes(loc)
    loc.set_title("Location", fontsize=5.8, loc="center", fontweight="normal", color=INK2, pad=1)
    cnt = act.fe_technology.value_counts()
    hd = [Line2D([], [], ls="", marker="D" if t == "MG_Hydro" else "o", ms=3.4, mfc=TECHCOL[t], mec="none", label=f"{TECHNAME[t]} (n = {cnt[t]:,})")
          for t in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro")]
    hd += [Line2D([], [], ls="", marker="o", ms=2.6, mfc=MUTED, mec="none", label=f"C0 cluster in F, electrified at the 2020 start (n = {len(c0):,}; not analysed)"),
           Line2D([], [], ls="", marker="h", ms=6, mfc="#dcdbd4", mec="none", label=f"GEP C1/C2 clusters outside F (log density; n = {len(res):,})"),
           Line2D([], [], color=INK2, lw=0.6, label="Province boundary (2020)"), Line2D([], [], color=AXIS, lw=0.4, label="District boundary (2020)"),
           Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=INK, label="Town (Lusaka: star)")]
    if mv is not None:
        hd.append(Line2D([], [], color=INK2, lw=0.6, alpha=0.7, label="Observed overhead MV lines (ZESCO, 2020-2022)"))
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=1, fontsize=5.8, handletextpad=0.3, columnspacing=1.0,
              title=f"GEP first-electrification technology of the {len(act):,} active clusters (C1 and C2)", title_fontsize=6, alignment="left")
    panel(ax, "a", "Technology landscape of the analytical universe F")
    b = fig.add_subplot(gs[0, 1]); adm1.boundary.plot(ax=b, color=INK2, lw=0.4, zorder=2)
    for coh in ("C1", "C2"):
        m = act.cohort == coh; xx, yy = proj(act.lon_deg[m], act.lat_deg[m]); b.scatter(xx, yy, s=0.35, c=COH[coh], lw=0, zorder=3, rasterized=True)
    mapaxes(b); scalebar(b, loc=(0.05, 0.04)); north(b, loc=(0.93, 0.2))
    b.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, mfc=COH[c], mec="none", label=l) for c, l in
                      (("C1", f"C1: 2025 step, 11-year LCOE (n = {int((act.cohort == 'C1').sum()):,})"),
                       ("C2", f"C2: 2030 step, 6-year LCOE (n = {int((act.cohort == 'C2').sum()):,})"))],
             loc="upper left", bbox_to_anchor=(0.0, 0.0), fontsize=5.6, handletextpad=0.3, borderaxespad=0.1)
    panel(b, "b", "Electrification cohorts")
    a3 = fig.add_subplot(gs[1, 1]); c = cov.set_index("fe_tech").loc[["Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV", "All"]]
    names = ["Grid", "PV mini-grid", "Hydro mini-grid", "Stand-alone PV", "All"]; yy = np.arange(len(c))[::-1]
    a3.barh(yy, c.national_fe_population / 1e6, color="#e1e0d9", height=0.62, label="National (all GEP clusters)")
    a3.barh(yy, c.F_fe_population / 1e6, color=[TECHCOL.get(t, INK2) for t in c.index], height=0.62, label="In F")
    for y_, (nat, f, s) in zip(yy, c[["national_fe_population", "F_fe_population", "F_share_of_national_fe_population"]].to_numpy()):
        a3.text(nat / 1e6 + 0.15, y_, f"{100 * s:.1f}%", va="center", fontsize=6, color=INK)
    a3.set_yticks(yy, names); a3.set_xlabel("First-electrification population (million)"); a3.grid(axis="y", visible=False); a3.set_xlim(0, 15.5)
    a3.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#e1e0d9"), plt.Rectangle((0, 0), 1, 1, fc=INK2)], labels=["National (all GEP clusters)", "In F (coloured by technology)"],
              loc="center right", fontsize=5.8)
    panel(a3, "c", "First-electrification population:\nshare in F")
    srcs = [O / "data" / "fq2_nodes.parquet", O / "data" / "fq2_exclusions.parquet", O / "data" / "fq2_coverage.csv", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")),
            next((LAY / "geoboundaries_ZMB_ADM2").glob("*.geojson")), next((LAY / "naturalearth_10m_populated_places").glob("*.zip")), NE0]
    B.save(fig, "F1_study_area",
           "Zambia's first-electrification technology landscape and the analytical universe F (GEP v2 zm-2 clusters whose polygons intersect a World Bank DRE "
           "Atlas settlement polygon). (a) The GEP least-cost first-electrification technology of each active cluster in F (cohorts C1 and C2; hydro mini-grid "
           "clusters drawn as diamonds); C0 clusters in F (electrified at the 2020 start, not analysed) in grey; GEP C1/C2 clusters outside F as a log-density "
           "layer (cluster counts, not population). Technologies are GEP scenario outputs, not observed or planned systems. (b) The same active clusters by "
           "cohort: C1 first electrified in the 2025 step (LCOE over 11 years) and C2 in the 2030 step (6 years). (c) First-electrification population in F "
           "against all GEP clusters, by technology; F holds 41.0% of the national total, and stand-alone PV is under-represented (4.5%). Boundaries: "
           "geoBoundaries gbOpen ZMB ADM1 (Zambia Data Hub, 2020) and ADM2 (GRID3 / Office of the Surveyor General, 2020), CC BY 4.0 (Runfola et al. 2020). "
           "Towns: Natural Earth 5.1.2 populated places (public domain); capital status is not implied except for Lusaka (star). Location inset: Natural Earth "
           "admin-0 (public domain). "
           + ("Grey lines: overhead MV distribution lines mapped by ZESCO (World Bank Group, energydata.info, CC0 1.0; data period 2020-2022), observed published "
              "infrastructure; neither the network GEP used as input nor a planned network. " if mv is not None else "No electricity network is shown. ") +
           "Projection: Africa Albers equal-area.",
           srcs, {"coverage": c.reset_index(), "cohort_counts": n.cohort.value_counts().rename_axis("cohort").reset_index(name="clusters"),
                  "technology_counts": cnt.rename_axis("fe_technology").reset_index(name="clusters")},
           n_F=int(len(n)), n_active=int(n.active.sum()), n_residual_C1C2=int(len(res)), weighting="counts on the maps; FE population in (c)", units="km; million people",
           palette="technology colours of the submitted Fig 2, lightness-adjusted for colour-vision separation")


def f11_stage14(B, act, part):                      # earlier layout; superseded by f11 below, not used for the article figures
    """Fig 4: tranche coherence against cost separation at K = 8 (submitted Figs 4 and 5a concepts with propagation controls and the cluster-level reference)."""
    t3 = pd.read_csv(T3P, thousands=",").set_index("Method"); s10 = pd.read_csv(PP / "SI_TABLES" / "TableS10a.csv", thousands=",").set_index("Method")
    floor = s10.loc[[i for i in s10.index if i.startswith("Graph floor")][0]]
    rows = [("VGAE (30 seeds)", "VGAE R6 (30 seeds)", COL["vgae"]), ("GAE (10)", "GAE R6, trained (10)", INK2), ("Untrained propagation, two hops (5)", "Untrained propagation Â²X (5)", INK2),
            ("k-means (5)", "k-means R6 (5)", INK2), ("Cost bins, tie-aware", "LCOE cost bins, tie-aware", INK2), ("Cost bins, historical", "LCOE cost bins, historical", INK2),
            ("Coordinate control (5)", "Coordinate control (5)", MUTED), ("Random control (5)", "Random control (5)", MUTED)]
    g3 = [("Fragments, 8-NN (training graph)", "o", "8-NN (training graph)", "8-NN (training): fragments"), ("Fragments, 10 km radius", "s", "10 km radius graph", "10 km radius: fragments"),
          ("Fragments, 5 km radius", "^", "5 km radius graph", "5 km radius: fragments")]
    r2c = "LCOE R² between tranches (FE-population-weighted)"
    tab = pd.DataFrame([{"method": m, **{g: float(t3.loc[m, g]) for g, *_ in g3}, "lcoe_r2_between": float(t3.loc[m, r2c])} for m, *_ in rows])
    fig = plt.figure(figsize=(W2C, 80 * MM)); gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.15], wspace=0.45)
    ax = fig.add_subplot(gs[0, 0]); yy = np.arange(len(rows))[::-1]
    for (g, mk, lb, fc) in g3:
        ax.axvline(float(floor[fc]), color=AXIS, lw=0.7, ls=(0, (2, 2)), zorder=0)
    for y_, (m, lab, col) in zip(yy, rows):
        v = [float(t3.loc[m, g]) for g, *_ in g3]; ax.plot([min(v), max(v)], [y_, y_], color=AXIS, lw=0.8, zorder=1)
        for val, (g, mk, *_) in zip(v, g3):
            ax.plot(val, y_, ls="", marker=mk, ms=3.8, mfc=col if mk == "o" else "white", mec=col, mew=0.8, zorder=3)
    ax.set_yticks(yy, [lab for _, lab, _ in rows]); ax.set_xscale("log"); plainlog(ax); ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); ax.set_xlim(0.8, 2500); ax.grid(axis="y", visible=False)
    for tl, (_, _, col) in zip(ax.get_yticklabels(), rows):
        tl.set_color(col if col != INK2 else INK)
    ax.set_xlabel("Connected fragments per tranche (log scale)"); panel(ax, "a", "Fragmentation on three graphs")
    hd = [Line2D([], [], ls="", marker=mk, ms=3.8, mfc=INK2 if mk == "o" else "white", mec=INK2, label=lb) for _, mk, lb, _ in g3]
    hd.append(Line2D([], [], color=AXIS, lw=0.7, ls=(0, (2, 2)), label="Fragments forced by each graph's\nown components (1.0 / 48.0 / 266.6)"))
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=5.8, ncol=1)
    b = fig.add_subplot(gs[0, 1])
    lpos = {"VGAE (30 seeds)": (0, 16, "VGAE, GAE and untrained\npropagation (R² 0.18)", "center"), "GAE (10)": None, "Untrained propagation, two hops (5)": None,
            "k-means (5)": (-6, 6, "k-means", "right"), "Cost bins, tie-aware": (-6, 5, "Cost bins (tie-aware)", "right"), "Cost bins, historical": (5, -11, "Cost bins\n(historical)", "left"),
            "Coordinate control (5)": (4, 8, "Coordinate\ncontrol", "left"), "Random control (5)": (-14, 10, "Random control", "right")}
    for m, lab, col in rows:
        v = [float(t3.loc[m, g]) for g, *_ in g3]; r2 = float(t3.loc[m, r2c])
        b.plot([min(v), max(v)], [r2, r2], color=AXIS, lw=0.8, zorder=1)
        for val, (g, mk, *_) in zip(v, g3):
            b.plot(val, r2, ls="", marker=mk, ms=3.8 if mk == "o" else 3.2, mfc=col if mk == "o" else "white", mec=col, mew=0.8, zorder=3)
        if lpos[m]:
            dx, dy, txt, ha = lpos[m]
            b.annotate(txt, (v[0], r2), xytext=(dx, dy), textcoords="offset points", fontsize=5.8, color=col if col != INK2 else INK, ha=ha, va="center")
    b.set_xscale("log"); plainlog(b); b.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); b.set_xlim(1.5, 2500); b.set_ylim(-0.04, 1.06)
    b.set_xlabel("Connected fragments per tranche (log scale)"); b.set_ylabel("Between-tranche share of cluster-LCOE\nvariance (R², FE-population-weighted)")
    panel(b, "b", "Coherence against cost separation")
    c = fig.add_subplot(gs[0, 2]); ids = act.gep_id.to_numpy(); ei, ej = I.edge_index(pd.read_parquet(O / "graph" / "primary_union8.parquet"), ids)
    d3 = pd.read_csv(RES / "F3_supply_curves.csv"); nd = d3[(d3.method == "node_level") & (d3.cohort == "all")]
    c.step(nd.cum_fe_pop / 1e6, nd.lcoe, where="post", color="#b9b8b0", lw=2.0, label="GEP cluster level (no aggregation)", zorder=1)
    curves = []
    for key, job, lab, col, ls, rm in (("vgae", MEDOID, "VGAE R6 tranches (medoid, seed 24)", COL["vgae"], "-", "VGAE (30 seeds)"),
                                       ("kmeans", KMEANS0, "k-means R6 tranches (seed 0)", INK2, "--", "k-means (5)"),
                                       ("costbins_tie_aware", TIEBINS, "LCOE cost bins (tie-aware)", INK, ":", "Cost bins, tie-aware")):
        _, s = tranche_stats(part(job)["label_K8_d0"].to_numpy(), act, ei, ej)
        cum = np.r_[0, np.cumsum(s.fe_population.to_numpy())] / 1e6; yv = s.fe_weighted_mean_lcoe.to_numpy()
        c.step(cum, np.r_[yv, yv[-1]], where="post", color=col, ls=ls, lw=1.2, label=f"{lab}; R² {float(t3.loc[rm, r2c]):.2f}", zorder=3)
        curves.append(s.assign(method=key, job_id=job, cum_fe_pop_end=cum[1:] * 1e6))
    c.set_ylim(0, 0.35); c.set_xlabel("Cumulative FE population (million)"); c.set_ylabel("LCOE (USD/kWh)")
    c.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=5.8)
    panel(c, "c", "Tranche access-cost curves (Fig. 3 tranches)")
    cur = pd.concat(curves, ignore_index=True)
    assert np.isclose(cur.groupby("method").fe_population.sum(), act.fe_weight_people.sum(), rtol=1e-12).all()
    B.save(fig, "F11_tranche_coherence_cost",
           "Tranches at K = 8: spatial coherence against cost separation. (a) Connected fragments per tranche (medians over seeds; Table 3) on the 8-NN "
           "graph used for training (filled circles) and on 10 km and 5 km radius graphs built from the same coordinates (open squares and triangles); dashed "
           "lines: the fragments per tranche forced by each graph's own connected components (1.0, 48.0 and 266.6; Table S10). (b) The same fragment counts "
           "against the FE-population-weighted share of cluster-LCOE variance that lies between tranches (R²; Table 3). Neighbourhood-informed grouping (VGAE, "
           "GAE and untrained two-hop propagation) gives far fewer fragments than feature-space k-means or LCOE cost bins on every graph, and separates cost "
           "much less (R² 0.18 against 0.91-0.98). GAE and untrained propagation give comparable fragmentation and the same R², so simpler neighbourhood "
           "propagation reproduces the measured coherence without VGAE training; the comparison does not decompose what the trained representation encodes "
           "(training raises in-sample adjacency reconstruction on the decoder's inner-product score; Table S3). No method was tuned to balance the two properties; the points are outcomes, not an "
           "optimised frontier. Coordinate and random partitions are diagnostic controls, not bounds. (c) Population-weighted access-cost curves of the "
           "tranches mapped in Fig. 3 (one realisation each), each tranche at its FE-weighted mean LCOE, against the GEP cluster-level curve; R² values in the "
           "legend are the Table 3 medians. Neighbourhood-informed tranches give the flattest tranche curve because each tranche mixes low- and high-cost "
           "clusters, not because it reproduces cluster costs; a smooth tranche curve is not evidence of cost fidelity (the maximum adjacent jump in Table 3 "
           "is descriptive only). C1 and C2 LCOEs cover different horizons. FE: first electrification.",
           [T3P, S10P, RES / "F3_supply_curves.csv", O / "data" / "fq2_nodes.parquet", O / "graph" / "primary_union8.parquet"] +
           [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, KMEANS0, TIEBINS)],
           {"table3_values": tab, "graph_floor": floor.to_frame("value").reset_index(), "tranche_curves": cur},
           K=8, weighting="FE population (R², tranche means, curves); fragments unweighted", units="fragments; R²; USD/kWh; million people",
           seeds="medians over seeds in (a, b); single realisations in (c)")


# unit-membership insets of Fig 5 (F12)
INSET_KM = 120
SHADES4 = {L: [c, to_hex(0.45 * np.array(to_rgb(c)) + 0.55), to_hex(0.62 * np.array(to_rgb(c))), to_hex(0.75 * np.array(to_rgb(c)) + 0.25)]
           for L, c in LABCOL.items()}                        # base, light, dark, mid-light shade of each label colour


def membership_shades(u, lab, inw, ei, ej, n=4):
    """Shade index per unit for the clusters inside the window: greedy colouring (largest units first) so that two units with the same label
    that share an 8-NN edge inside the window get different shades. Returns (shade per unit, units in the window, same-label neighbour pairs
    left sharing a shade, per-cluster rows)."""
    e = inw[ei] & inw[ej] & (u[ei] != u[ej]) & (lab[u[ei]] == lab[u[ej]])
    um = np.unique(u[inw]); nb = {int(v): set() for v in um}
    for a_, b_ in zip(u[ei[e]], u[ej[e]]):
        nb[int(a_)].add(int(b_)); nb[int(b_)].add(int(a_))
    size = pd.Series(u[inw]).value_counts(); shade = {}
    for v in sorted(nb, key=lambda z: (-size[z], z)):
        used = {shade[q] for q in nb[v] if q in shade}; free = [s_ for s_ in range(n) if s_ not in used]
        shade[v] = free[0] if free else min(range(n), key=lambda s_: sum(shade.get(q) == s_ for q in nb[v]))
    conf = sum(shade[a_] == shade[b_] for a_ in nb for b_ in nb[a_] if a_ < b_)
    rows = pd.DataFrame({"cluster_index": np.flatnonzero(inw), "unit": u[inw], "label": lab[u[inw]], "shade": [shade[int(v)] for v in u[inw]]})
    return shade, len(um), int(conf), rows


def empty_corner_km(x, y, adm1, xmax, ymin, step=5.0):
    """Side (km) of the largest square in the lower-right corner of a national map that holds no cluster point and no province polygon, so the
    membership inset placed there hides no data (asserted at least 250 km)."""
    from shapely.geometry import box as _box
    geom = adm1.union_all() if hasattr(adm1, "union_all") else adm1.unary_union; best = 0.0; s_ = step
    while True:
        b = _box(xmax - s_, ymin, xmax, ymin + s_)
        if ((x >= xmax - s_) & (y <= ymin + s_)).any() or b.intersects(geom):
            break
        best = s_; s_ += step
    assert best >= 250, best
    return best


def f12_stage14(B, act, adm1, part, places):        # earlier layout; superseded by f12 below, not used for the article figures
    """Fig 5: national connected units with descriptive technology labels and heterogeneity flags (submitted Fig 6 concept), VGAE medoid beside REDCAP."""
    P = partitions(part); D = {k: diag(v, act) for k, v in P.items()}
    w = act.fe_weight_people.to_numpy(float); W = w.sum(); tech = act.fe_technology.to_numpy()
    a9 = pd.read_csv(AUD / "A9_flags_summary_K8.csv").set_index("partition"); a9l = pd.read_csv(AUD / "A9_label_mv_distance_K8.csv")
    rl, rf, ra = [], [], []
    for k, (u, sh, lab, fl) in D.items():
        cl = lab[u]
        for L in LABORD:
            m = cl == L; rl.append({"partition": k, "label": L, "units": int((lab == L).sum()), "clusters": int(m.sum()), "fe_pop_share": float(w[m].sum() / W)})
        f = fl.flag.to_numpy()
        rf.append({"partition": k, "units": int(len(sh)), "flag_eligible_units": int((sh.n_clusters >= 30).sum()), "flags": int(f.sum()), "flagged_cluster_share": float(f.mean()),
                   "flagged_fe_pop_share": float(w[f].sum() / W), "cf_available": int(fl.cf_available.sum()), "cf_available_share_of_flags": float(fl.cf_available.sum() / f.sum())})
        dom = sh.dominant.to_numpy()[u]
        for t in ("Grid", "MG_PV_Hybrid", "SA_PV"):
            m = tech == t; ra.append({"partition": k, "technology": t, "share_in_units_with_other_plurality": float(w[m & (dom != t)].sum() / w[m].sum())})
    L_, F_, A_ = pd.DataFrame(rl), pd.DataFrame(rf).set_index("partition"), pd.DataFrame(ra)
    chk = L_.merge(a9l, on=["partition", "label"], suffixes=("", "_a9"))          # labels and flags recomputed here must equal the post-run audit (A9)
    assert len(chk) == 12 and (chk.clusters == chk.clusters_a9).all() and np.allclose(chk.fe_pop_share, chk.fe_pop_share_a9, rtol=0, atol=1e-12)
    assert (F_["flags"] == a9.loc[F_.index, "flags"]).all() and (F_.cf_available == a9.loc[F_.index, "cf_available"]).all() and (F_.flag_eligible_units == a9.loc[F_.index, "units_ge30"]).all()
    assert F_.units.to_dict() == {"vgae_medoid": 440, "redcap": 483, "skater": 483}
    t5 = pd.read_csv(PP / "PUBLICATION_TABLES" / "Table5b.csv").set_index("FE technology")
    col5 = [c for c in t5.columns if c.startswith("Share of this technology's FE population located in units")][0]
    for t, nm in (("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")):     # REDCAP / SKATER equal Table 5b (VGAE there: 30-seed median)
        _, r_, s_ = (float(v) for v in t5.loc[nm, col5].split(" / "))
        for k, ref in (("redcap", r_), ("skater", s_)):
            got = A_[(A_.partition == k) & (A_.technology == t)].share_in_units_with_other_plurality.iat[0]; assert abs(got - ref) <= 0.0005, (k, t, got, ref)
    fig = plt.figure(figsize=(W2C, 150 * MM))
    top = fig.add_gridspec(1, 3, top=0.97, bottom=0.6, wspace=0.04); bot = fig.add_gridspec(1, 3, top=0.43, bottom=0.07, wspace=0.75, width_ratios=[1, 1, 1.05])
    x, y = proj(act.lon_deg, act.lat_deg); order = np.random.default_rng(0).permutation(len(act))
    ids = act.gep_id.to_numpy(); ei, ej = I.edge_index(pd.read_parquet(O / "graph" / "primary_union8.parquet"), ids)
    lus = places[places.NAME == "Lusaka"]; assert len(lus) == 1
    cx, cy = (float(np.ravel(v)[0]) for v in proj(lus.LONGITUDE, lus.LATITUDE))
    inw = (np.abs(x - cx) <= INSET_KM / 2) & (np.abs(y - cy) <= INSET_KM / 2); INS, inset_all = {}, []
    for j, (k, let) in enumerate((("vgae_medoid", "a"), ("redcap", "b"))):
        ax = fig.add_subplot(top[0, j]); u, sh, lab, fl = D[k]; cc = np.array([LABCOL[v] for v in lab[u]])
        ax.scatter(x[order], y[order], s=0.45, c=cc[order], lw=0, rasterized=True, zorder=2); adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=3)
        mapaxes(ax); scalebar(ax); north(ax, loc=(0.1, 0.9))
        panel(ax, let, {"vgae_medoid": "VGAE R6 medoid: 440 units", "redcap": "REDCAP: 483 regions"}[k])
        # unit membership. Neighbouring units with the same label look identical at national scale, so an inset shows one window
        # (INSET_KM square centred on Lusaka, Natural Earth) with each connected unit in its own shade of its label colour (greedy colouring of
        # same-label units that share an 8-NN edge). Existing memberships only; no boundary is drawn or implied.
        sh_idx, n_units, n_conf, inset_rows = membership_shades(u, lab, inw, ei, ej)
        X0_, X1_ = ax.get_xlim(); Y0_, Y1_ = ax.get_ylim(); side = empty_corner_km(x, y, adm1, X1_, Y0_)     # lower right, hides no data
        ins = ax.inset_axes([1 - side / (X1_ - X0_), 0.0, side / (X1_ - X0_), side / (Y1_ - Y0_)]); colr = [SHADES4[lab[v]][sh_idx[v]] for v in u[inw]]
        ins.scatter(x[inw], y[inw], s=2.2, c=colr, lw=0, rasterized=True, zorder=2)
        ins.plot([cx], [cy], ls="", marker="o", ms=2.6, mfc="white", mec=INK, mew=0.5, zorder=4)
        ins.text(cx - 5, cy + 4, "Lusaka", fontsize=5.8, color=INK, va="bottom", ha="right", zorder=3, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.2))
        ins.set_xlim(cx - INSET_KM / 2, cx + INSET_KM / 2); ins.set_ylim(cy - INSET_KM / 2, cy + INSET_KM / 2); ins.set_aspect("equal")
        ins.set_xticks([]); ins.set_yticks([]); ins.grid(False); ins.set_facecolor("white")
        for sp_ in ins.spines.values():
            sp_.set_visible(True); sp_.set_color(INK); sp_.set_linewidth(0.6)
        ax.add_patch(plt.Rectangle((cx - INSET_KM / 2, cy - INSET_KM / 2), INSET_KM, INSET_KM, fill=False, ec=INK, lw=0.7, zorder=6))
        INS[k] = {"units": n_units, "same_label_neighbour_pairs_sharing_a_shade": n_conf}; inset_all.append(inset_rows.assign(partition=k))
    ax = fig.add_subplot(gs := top[0, 2]); u, sh, lab, fl = D["vgae_medoid"]; f = fl.flag.to_numpy(); cf = fl.cf_available.to_numpy()
    ax.scatter(x[~f], y[~f], s=0.35, c=LIGHT, lw=0, rasterized=True, zorder=1)
    ax.scatter(x[f & ~cf], y[f & ~cf], s=0.9, c="#8a8984", lw=0, rasterized=True, zorder=2)
    ax.scatter(x[cf], y[cf], s=9, marker="x", c=INK, lw=0.6, zorder=3); adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=4)
    mapaxes(ax); scalebar(ax); north(ax, loc=(0.1, 0.9)); fv = F_.loc["vgae_medoid"]
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.6, mfc="#8a8984", mec="none", label=f"Flagged, no alternative GEP cost ({int(fv['flags'] - fv['cf_available']):,})"),
                       Line2D([], [], ls="", marker="x", ms=3.5, mec=INK, mew=0.7, label=f"Flagged, alternative GEP cost stored ({int(fv['cf_available']):,})"),
                       Line2D([], [], ls="", marker="o", ms=2.6, mfc=LIGHT, mec="none", label="Not flagged")], loc="upper left", bbox_to_anchor=(0.0, 0.0), fontsize=5.4, borderaxespad=0.1, handletextpad=0.2)
    panel(ax, "c", "Flags, VGAE medoid")
    fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=4.5, mfc=LABCOL[L], mec="none", label=LABNAME[L]) for L in LABORD], loc="center", ncol=4, fontsize=6,
               bbox_to_anchor=(0.35, 0.565), title="Descriptive unit label (sequential rule on FE-population technology shares)", title_fontsize=6)
    meth = ["vgae_medoid", "redcap", "skater"]; yy = np.arange(3)[::-1]
    d_ = fig.add_subplot(bot[0, 0])
    for y_, k in zip(yy, meth):
        left = 0.0
        for L in LABORD:
            s_ = float(L_[(L_.partition == k) & (L_.label == L)].fe_pop_share.iat[0]); d_.barh(y_, 100 * s_, left=100 * left, color=LABCOL[L], height=0.55, lw=0); left += s_
            if s_ > 0.08:
                d_.text(100 * (left - s_ / 2), y_, f"{100 * s_:.1f}", ha="center", va="center", fontsize=5.6, color="white")
        sm = L_[(L_.partition == k) & (L_.label.isin(["offgrid_solar_favourable", "mixed_transition"]))].set_index("label").fe_pop_share
        d_.text(0, y_ - 0.42, f"off-grid-solar {100 * sm['offgrid_solar_favourable']:.1f}%; mixed {100 * sm['mixed_transition']:.1f}%", va="center", fontsize=5.2, color=INK2)
    d_.set_yticks(yy, ["VGAE R6 medoid\n(440 units)", "REDCAP\n(483 regions)", "SKATER\n(483 regions)"]); d_.set_ylim(-0.75, 2.4); d_.set_xlim(0, 100); d_.set_xlabel("FE population by unit label (%)"); d_.grid(axis="y", visible=False)
    panel(d_, "d", "Label composition")
    e_ = fig.add_subplot(bot[0, 1]); mets = [("flagged_cluster_share", "Flagged clusters (% of 20,055)", "#3d3c39"), ("flagged_fe_pop_share", "Flagged FE population (%)", "#8f8e88"),
                                            ("cf_available_share_of_flags", "Flags with an alternative GEP cost (% of flags)", "#cfcec6")]
    for y_, k in zip(yy, meth):
        for i, (m, lb, colr) in enumerate(mets):
            v = 100 * float(F_.loc[k, m]); e_.barh(y_ + 0.25 - 0.25 * i, v, height=0.23, color=colr, lw=0, label=lb if y_ == yy[0] else None)
            e_.text(v + 0.6, y_ + 0.25 - 0.25 * i, f"{v:.1f}", va="center", fontsize=5.2, color=INK)
        e_.text(0.3, y_ - 0.42, f"{int(F_.loc[k, 'flags']):,} flags; {int(F_.loc[k, 'flag_eligible_units'])} of {int(F_.loc[k, 'units'])} units flag-eligible", fontsize=5.2, color=INK2, va="center")
    e_.set_yticks(yy, ["VGAE\nmedoid", "REDCAP", "SKATER"]); e_.set_ylim(-0.75, 2.45); e_.set_xlim(0, 30); e_.set_xlabel("%"); e_.grid(axis="y", visible=False)
    e_.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.22), fontsize=5.4, ncol=1)
    panel(e_, "e", "Flags and their denominators")
    f_ = fig.add_subplot(bot[0, 2]); techs = [("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")]
    for gi, (t, nm) in enumerate(techs):
        for i, k in enumerate(meth):
            v = 100 * float(A_[(A_.partition == k) & (A_.technology == t)].share_in_units_with_other_plurality.iat[0]); yb = 3 * (2 - gi) + (1 - i) * 0.8
            f_.barh(yb, v, height=0.72, color=TECHCOL[t], hatch=HATCH[k], edgecolor="white", lw=0)
            f_.text(v + 1.5, yb, f"{v:.1f}", va="center", fontsize=5.2, color=INK)
    f_.set_yticks([3 * (2 - gi) for gi in range(3)], [nm for _, nm in techs]); f_.set_xlim(0, 112); f_.grid(axis="y", visible=False)
    f_.set_xlabel("Technology's FE population in units with\nanother plurality technology (%)")
    f_.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#bdbcb5", hatch=HATCH[k], ec="white", lw=0) for k in meth], labels=["VGAE R6 medoid (top bar)", "REDCAP (middle)", "SKATER (bottom)"],
              loc="upper left", bbox_to_anchor=(-0.02, -0.3), fontsize=5.4, ncol=1)
    panel(f_, "f", "Technology absorbed by units")
    B.save(fig, "F12_planning_units",
           "Connected units at K = 8 and their technology character: the medoid VGAE R6 realisation (seed 24, 440 graph-connected units; the median VGAE unit "
           "count over 30 seeds is 482.5, rounded to 483 for the benchmark, range 382-543) beside REDCAP at B = 483 regions; SKATER (483) appears in (d-f). The maps are illustrative and not "
           "unit-count-matched (440 against 483). (a, b) Each GEP cluster coloured by the descriptive label of its unit, from the sequential rule on the unit's "
           "FE-population technology shares (grid >= 0.60, else mini-grid >= 0.25, else stand-alone PV >= 0.50, else mixed); points are cluster centroids, not "
           "unit boundaries or service areas, and units are connected on the k-NN graph, not along any electricity network. Insets: the clusters in a "
           f"{INSET_KM} km square centred on Lusaka (black square on the map), each connected unit in its own shade of its label colour, so that "
           "neighbouring units with the same label can be told apart; shades carry no other meaning "
           f"({INS['vgae_medoid']['units']} VGAE units and {INS['redcap']['units']} REDCAP regions have clusters in the window). (c) Technology-heterogeneity flags of "
           "the VGAE medoid: clusters whose GEP technology differs from their unit's dominant technology, in units of at least 30 clusters where that technology "
           "holds at least 0.60 of FE population; crosses mark flags for which GEP stores a cost for the unit's dominant technology. GEP stores a grid LCOE only "
           "where grid won, so flags inside grid-dominated units have no alternative cost, and GEP's chosen LCOE is the least-cost stored option, so by "
           "construction no flag points to a cheaper GEP alternative. (d) Share of FE population in units of each label. (e) Flags with their denominators: "
           "flagged clusters as a share of the 20,055 active clusters, flagged FE population, and flags with an alternative GEP cost; raw totals are not "
           "unit-count-matched because the partitions have different numbers of flag-eligible units. (f) Share of each technology's FE population that lies "
           "in units whose plurality technology is different (a location statistic: no GEP assignment is changed); VGAE values are for the medoid shown here "
           "(Table 5 gives the 30-seed medians). Labels and flags are descriptive screening diagnostics without a Zambia-specific calibration (threshold "
           "sensitivity in Fig. S5); they are not technology reassignments or investment recommendations. Hydro mini-grid (0.1% of FE population) is omitted "
           "from (f). Province boundaries: geoBoundaries ADM1 (CC BY 4.0); town: Natural Earth (public domain). Projection: Africa Albers equal-area.",
           [O / "data" / "fq2_nodes.parquet", AUD / "A9_flags_summary_K8.csv", AUD / "A9_label_mv_distance_K8.csv", PP / "PUBLICATION_TABLES" / "Table5b.csv",
            next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")), O / "graph" / "primary_union8.parquet", next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))]
           + [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, *U483.values())],
           {"labels": L_, "flags": F_.reset_index(), "technology_absorption": A_, "membership_inset": pd.concat(inset_all, ignore_index=True)},
           units_per_partition=F_.units.to_dict(), inset={"window_km": INSET_KM, "centre": "Lusaka (Natural Earth)", "partitions": INS},
           weighting="FE population (labels, flagged population, absorption); counts (flags)", units="%; clusters")


def f3_stage14(B, act, part):                       # earlier layout; superseded by f3 below, not used for the article figures
    """Fig 7: population-weighted access-cost curves (panels a-c) with the planning-label view (d-f)."""
    d = pd.read_csv(RES / "F3_supply_curves.csv"); w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    fig = plt.figure(figsize=(W2C, 138 * MM)); top = fig.add_gridspec(1, 3, top=0.9, bottom=0.6, wspace=0.12); bot = fig.add_gridspec(1, 3, top=0.42, bottom=0.08, wspace=0.34)
    titles = {"all": "All F clusters:\npooled unit means", "C1": "C1: 2025 step, 11-year LCOE\ncohort-specific unit means", "C2": "C2: 2030 step, 6-year LCOE\ncohort-specific unit means"}
    order = [("node_level", COL["node"], 0.7, "-"), ("vgae_medoid", COL["vgae"], 1.1, "-"), ("redcap", COL["redcap"], 1.1, "--"), ("skater", COL["skater"], 1.1, ":")]
    nun = d[d.cohort == "all"].groupby("method").size()
    leg = {"node_level": LAB["node_level"], "vgae_medoid": f"VGAE R6 (medoid, {nun['vgae_medoid']} units)", "redcap": f"REDCAP ({nun['redcap']} units)", "skater": f"SKATER ({nun['skater']} units)"}
    axs = []
    for i, (coh, let) in enumerate(zip(("all", "C1", "C2"), "abc")):
        ax = fig.add_subplot(top[0, i], sharey=axs[0] if axs else None); axs.append(ax)
        for m, col, lw, ls in order:
            g = d[(d.cohort == coh) & (d.method == m)]; ax.step(g.cum_fe_pop / 1e6, g.lcoe, where="post", color=col, lw=lw, ls=ls, label=leg[m])
        ax.set_xlabel("Cumulative FE population (million)"); panel(ax, let, titles[coh])
        if i:
            ax.tick_params(labelleft=False)
    axs[0].set_ylabel("LCOE (USD/kWh)"); axs[0].set_ylim(0, None)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
    P = partitions(part); nd = d[(d.method == "node_level") & (d.cohort == "all")]; segs_out, summ = [], []
    from matplotlib.collections import LineCollection
    for j, (k, let) in enumerate((("vgae_medoid", "d"), ("redcap", "e"))):
        ax = fig.add_subplot(bot[0, j], sharey=axs[0]); u, sh, lab, fl = diag(P[k], act)
        fe = np.bincount(u, w); mean = np.bincount(u, w * l) / fe; o = np.argsort(mean, kind="stable"); cum = np.r_[0, np.cumsum(fe[o])] / 1e6
        g = d[(d.cohort == "all") & (d.method == k)]
        assert len(g) == len(o) and np.allclose(np.sort(mean), np.sort(g.lcoe.to_numpy()), rtol=0, atol=1e-12) and abs(cum[-1] * 1e6 - g.cum_fe_pop.max()) < 1e-6 * g.cum_fe_pop.max()
        ax.step(nd.cum_fe_pop / 1e6, nd.lcoe, where="post", color=COL["node"], lw=0.8, zorder=4)
        ax.add_collection(LineCollection([[(cum[i], mean[o][i]), (cum[i + 1], mean[o][i])] for i in range(len(o))], colors=[LABCOL[v] for v in lab[o]], lw=2.6, zorder=3))
        segs_out.append(pd.DataFrame({"partition": k, "unit_rank": np.arange(1, len(o) + 1), "fe_population": fe[o], "unit_mean_lcoe": mean[o], "label": lab[o]}))
        ax.set_xlim(0, cum[-1] * 1.02); ax.set_xlabel("Cumulative FE population (million)"); panel(ax, let, {"vgae_medoid": "VGAE R6 medoid units by label", "redcap": "REDCAP regions by label"}[k])
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("LCOE (USD/kWh)")
    fig.legend(handles=[Line2D([], [], color=LABCOL[L], lw=2.6, label=LABNAME[L]) for L in LABORD] + [Line2D([], [], color=COL["node"], lw=0.8, label="GEP cluster level")],
               loc="center", ncol=5, fontsize=6, bbox_to_anchor=(0.36, 0.495), handlelength=1.6)
    ax = fig.add_subplot(bot[0, 2]); xs = np.arange(len(LABORD))
    for i, k in enumerate(["vgae_medoid", "redcap", "skater"]):
        u, sh, lab, fl = diag(P[k], act); cl = lab[u]
        for xi, L in enumerate(LABORD):
            m = cl == L; pop = float(w[m].sum()); ml = float((w * l)[m].sum() / w[m].sum()) if pop > 0 else np.nan
            summ.append({"partition": k, "label": L, "clusters": int(m.sum()), "fe_population": pop, "fe_weighted_mean_lcoe": ml})
            xb = xi + (i - 1) * 0.27; ax.bar(xb, pop / 1e6, width=0.25, color=LABCOL[L], hatch=HATCH[k], edgecolor="white", lw=0)
            ax.text(xb, pop / 1e6 * 1.25, f"{ml:.2f}", ha="center", va="bottom", fontsize=4.8, rotation=90, color=INK)
    ax.set_yscale("log"); ax.set_ylim(0.004, 30); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xs, [LABNAME[L].replace(" / ", "/\n").replace("-favourable", "-\nfavourable").replace(" candidate", "\ncandidate") for L in LABORD], fontsize=5.6)
    ax.set_ylabel("FE population (million, log scale)"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#bdbcb5", hatch=HATCH[k], ec="white", lw=0) for k in ("vgae_medoid", "redcap", "skater")],
              labels=["VGAE R6 medoid (left)", "REDCAP (centre)", "SKATER (right)"], loc="upper right", fontsize=5.3)
    panel(ax, "f", "Population and mean LCOE by label")
    S = pd.DataFrame(summ)
    assert np.allclose(S.groupby("partition").fe_population.sum(), w.sum(), rtol=1e-12) and (S.groupby("partition").clusters.sum() == len(act)).all()
    B.save(fig, "F3_supply_curves",
           "Population-weighted access-cost curves (LCOE against cumulative first-electrification population; not energy supply curves or investment plans): "
           "the GEP cluster level (no aggregation) against the unit level at K = 8 (medoid VGAE R6, seed 24, 440 units; REDCAP and SKATER at 483 units, the "
           "median VGAE unit count over 30 seeds; the medoid is one realisation and is not count-matched to them; Table 4 gives the seed-level comparison). Units "
           "are ordered by FE-weighted mean LCOE. (a) All F active clusters with pooled unit means; this pools C1 and C2 LCOEs computed over different "
           "horizons, as the headline metrics do. (b, c) C1 and C2 separately, each unit represented by the FE-weighted mean of that cohort's clusters (only units "
           "holding clusters of that cohort); these are the cohort-consistent comparison. C1 (2025 step) and C2 (2030 step) LCOEs are computed over different "
           "horizons (11 and 6 years) and start years and are not on a common basis. (d, e) The pooled unit curves of (a) for the VGAE medoid and REDCAP, each "
           "unit's step coloured by its descriptive label (rule as in Fig. 5), against the cluster-level curve (grey). (f) FE population (log scale) and, above "
           "each bar, the FE-weighted mean cluster LCOE (USD/kWh) of the clusters in units of each label, for the three partitions. Labels describe the GEP "
           "technology mix of each unit; they are not technology choices, and the curves are not plans or savings.",
           [RES / "F3_supply_curves.csv", O / "data" / "fq2_nodes.parquet"] + [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, *U483.values())],
           {"curves": d, "label_steps": pd.concat(segs_out, ignore_index=True), "label_summary": S}, weighting="FE population", units="USD/kWh; million people",
           cohort_definition="C1: first electrified in the 2025 step (11-year LCOE, 2020 start); C2: 2030 step (6-year LCOE, 2025 start)")


def f7_stage14(B, act, part, adm1=None):            # earlier layout; superseded by f7 below, not used for the article figures
    """Fig 8: rule-selected local units with the submitted technology view restored, the VGAE unit with its flags, and the REDCAP/SKATER units in the same window."""
    ex, wn = pd.read_csv(RES / "F7_examples.csv"), pd.read_csv(RES / "F7_window_nodes.csv"); windows = []
    u = part(MEDOID)["unit_K8_d0"].to_numpy(); fl = I.flags_of(u, act, I.shares(u, act)); flagged = set(act.gep_id[fl.flag.to_numpy()])
    tech = act.set_index("gep_id").fe_technology
    fig, axs = plt.subplots(len(ex), 4, figsize=(W2C, 41 * MM * len(ex) + 16 * MM))
    fig.subplots_adjust(left=0.215, right=0.955, wspace=0.16, hspace=0.22, top=0.95, bottom=0.115)       # room for two-line notes
    roles = {"typical": "Typical unit", "high_population": "High-population unit", "technology_heterogeneous": "Lowest dominant-\ntechnology share",
             "spatially_economically_extreme": "Spatially or economically\nextreme unit"}
    comp = []
    for i, e in ex.iterrows():
        g = wn[wn.example == i]; x, y = proj(g.lon, g.lat); sel = g.in_selected_unit.to_numpy(); tg = tech.reindex(g.gep_id).to_numpy()
        assert not pd.isna(tg).any()
        ax = axs[i, 0]; mapaxes(ax)
        ax.scatter(x[~sel], y[~sel], s=1.4, c=[TECHCOL[t] for t in tg[~sel]], lw=0, alpha=0.3, rasterized=True)
        ax.scatter(x[sel], y[sel], s=3.4, c=[TECHCOL[t] for t in tg[sel]], lw=0, rasterized=True)
        hyd = sel & (tg == "MG_Hydro"); ax.scatter(x[hyd], y[hyd], s=12, marker="D", c=TECHCOL["MG_Hydro"], edgecolors="white", linewidths=0.3)
        comp.append({"example": i, "role": e.role, **{f"clusters_{t}": int(((tg == t) & sel).sum()) for t in TECHNAME}})
        ax = axs[i, 1]; mapaxes(ax)
        ax.scatter(x[~sel], y[~sel], s=1.6, c=LIGHT, lw=0, rasterized=True); ax.scatter(x[sel], y[sel], s=3.4, c=LABCOL[e.planning_label], lw=0, rasterized=True)
        f = g.gep_id.isin(flagged).to_numpy() & sel; ax.scatter(x[f], y[f], s=7, marker="x", c=INK, lw=0.5)
        for j, (meth, cu) in enumerate((("redcap", "redcap_unit"), ("skater", "skater_unit")), start=2):
            ax = axs[i, j]; mapaxes(ax); hit = g[cu].isin(set(g[cu][sel])).to_numpy()
            ax.scatter(x[~hit], y[~hit], s=1.6, c=LIGHT, lw=0, rasterized=True)
            h = g[hit]; hx = x[hit]; od = pd.Series(hx, index=h.index).groupby(h[cu]).mean().sort_values().index
            shade = {uid: GREYS[k % len(GREYS)] for k, uid in enumerate(od)}
            ax.scatter(hx, y[hit], s=3.4, c=[shade[v] for v in h[cu]], lw=0, rasterized=True)
            n_in = int(g.loc[sel, cu].nunique())
            ax.text(0.5, -0.03, f"selected clusters lie in\n{n_in} {meth.upper()} unit{'s' if n_in != 1 else ''}", transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=INK2)
        if i == 0:
            for j, t in enumerate(("GEP technology (selected\nunit's clusters in full colour)", "VGAE R6 medoid: selected unit\n(label colour) and its flags",
                                   "REDCAP units sharing\nits clusters", "SKATER units sharing\nits clusters")):
                axs[0, j].set_title(t, loc="center", fontsize=6.4)
        axs[i, 0].text(-0.05, 0.5, f"{roles.get(e.role, e.role)}\n{int(e.n_clusters)} clusters\n{e.fe_population:,.0f} FE people\nlabel: {LABNAME.get(e.planning_label, e.planning_label).lower()}\n"
                       f"flags: {int(e.n_flags)}", transform=axs[i, 0].transAxes, ha="right", va="top", fontsize=6.2, color=INK)
        windows.append((float(x.min()), float(x.max()), float(y.min()), float(y.max())))
        width = float(x.max() - x.min()); km = max(k for k in (2, 5, 10, 20, 25, 50, 100) if k <= 0.25 * width)
        for j in range(4):
            scalebar(axs[i, j], km=km, loc=(0.03, 0.02))
        north(axs[i, 3], loc=(1.08, 0.9), offset_pt=10)
    hd = [Line2D([], [], ls="", marker="D" if t == "MG_Hydro" else "o", ms=3, mfc=TECHCOL[t], mec="none", label=TECHNAME[t]) for t in TECHNAME]
    hd += [Line2D([], [], ls="", marker="o", ms=3, mfc=LABCOL[L], mec="none", label=f"Unit label: {LABNAME[L].lower()}") for L in ("grid_favourable", "mini_grid_candidate")]
    hd += [Line2D([], [], ls="", marker="x", ms=4, mec=INK, mew=0.6, label="Technology-heterogeneity flag"),
           Line2D([], [], ls="", marker="o", ms=3, mfc=GREYS[0], mec="none", label="Comparator units (greys alternate between units)"),
           Line2D([], [], ls="", marker="o", ms=3, mfc=LIGHT, mec="none", label="Other clusters in the window")]
    fig.legend(handles=hd, loc="lower center", ncol=4, fontsize=6.2, bbox_to_anchor=(0.6, 0.0), frameon=False)
    if adm1 is not None:
        for i, (x0, x1, y0, y1) in enumerate(windows):
            pos = axs[i, 0].get_position(); ins = fig.add_axes([0.012, pos.y0 + 0.004, 0.075, 0.055])
            adm1.plot(ax=ins, color="#f4f3f0", edgecolor=INK2, lw=0.25); pad = 8.0
            ins.add_patch(plt.Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False, ec=INK, lw=0.8, zorder=5))
            mapaxes(ins); ins.set_xlim(*adm1.total_bounds[[0, 2]]); ins.set_ylim(*adm1.total_bounds[[1, 3]])
    het, xtr = (ex.set_index("role").loc[r] for r in ("technology_heterogeneous", "spatially_economically_extreme"))
    assert het.n_flags == 0 and xtr.n_flags == 0 and max(het.dominant_share, xtr.dominant_share) < 0.60 and het.planning_label == xtr.planning_label
    assert set(ex.planning_label) <= {"grid_favourable", "mini_grid_candidate"}               # legend shows only the labels that occur
    B.save(fig, "F7_illustrative_units",
           "Local illustrations: four units chosen by a selection rule fixed before the comparison was run, from the medoid VGAE R6 realisation (K = 8), each "
           "shown in one window across the row; illustrative, not a representative sample. Column 1 (the submitted figure's technology view): the GEP "
           "first-electrification technology of every cluster in the window, the selected unit's clusters in full colour. Column 2: the selected VGAE unit, "
           "coloured by its descriptive label, with its technology-heterogeneity flags (crosses). Columns 3 and 4: every REDCAP or SKATER unit (483 units "
           "nationally) that holds at least one of the selected clusters, in alternating greys; the number of such units is given below each panel. The "
           "partitions are not nested and the medoid has 440 units nationally against 483, so the windows show how each method divides the same clusters; they "
           "are not a unit-count-matched comparison (Fig. 6 and Table S2 give the national comparisons). Roles: typical (closest to the median on size, "
           "population, LCOE SD and extent); highest FE population; lowest dominant-technology share; and spatially or economically extreme (highest mean "
           "percentile of extent and within-unit LCOE SD; extreme by construction). Labels come from the sequential rule (grid >= 0.60, else mini-grid >= 0.25, "
           "else stand-alone PV >= 0.50, else mixed). Flags need a technology holding at least 0.60 of the unit's FE population, so the lowest-dominance unit "
           f"({100 * het.dominant_share:.0f}% {TECH[het.dominant]} by FE population) and the extreme unit ({100 * xtr.dominant_share:.0f}% {TECH[xtr.dominant]}) are "
           f"both labelled {PLAN[het.planning_label]} and have no flags. Units are connected on the k-NN graph; they are diagnostic regions, not project or "
           "service areas, and no electricity network is shown. Small insets at left locate each window (black box) within Zambia; province boundaries: "
           "geoBoundaries ADM1 (CC BY 4.0). Projection: Africa Albers equal-area.",
           [RES / "F7_examples.csv", RES / "F7_window_nodes.csv", RUN / "jobs" / MEDOID / "partitions.parquet", O / "data" / "fq2_nodes.parquet",
            next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson"))],
           {"examples": ex, "selected_unit_technology": pd.DataFrame(comp)}, examples=int(len(ex)), weighting="counts", units="km")


def s8(B, act, part):
    """Fig S8: corrected VGAE tranche profiles and technology composition (the submitted Fig S1 concept), medoid realisation, K = 8 (descriptive)."""
    lab = I.canonical(part(MEDOID)["label_K8_d0"].to_numpy()); w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    K = int(lab.max() + 1); mean = np.bincount(lab, w * l, K) / np.bincount(lab, w, K); rank = np.empty(K, int); rank[np.argsort(mean, kind="stable")] = np.arange(1, K + 1)
    urban = (act.demand_tier_kwh_per_person_yr > 400).to_numpy(); c2 = (act.cohort == "C2").to_numpy(); tech = act.fe_technology.to_numpy()
    wavg = lambda v, m: float((w[m] * v[m]).sum() / w[m].sum())
    rows = []
    for t in range(K):
        m = lab == t
        rows.append({"rank": int(rank[t]), "clusters": int(m.sum()), "fe_population": float(w[m].sum()), "fe_lcoe_fe_weighted_mean": float(mean[t]),
                     "pvout_fe_weighted_mean": wavg(act.pvout_kwh_kwp_day.to_numpy(float), m),
                     "mv_distance_km_fe_weighted_median": float(I._wquantile(act.mv_dist_km_gep.to_numpy(float)[m], w[m], 0.5)),
                     "urban_tier_fe_pop_share": float(w[m & urban].sum() / w[m].sum()), "investment_per_fe_person_fe_weighted_mean": wavg(act.investment_per_fe_person_usd.to_numpy(float), m),
                     "pop2020_median_cluster": float(np.median(act.pop2020_people.to_numpy(float)[m])), "c2_fe_pop_share": float(w[m & c2].sum() / w[m].sum()),
                     **{f"share_{tt}": float(w[m & (tech == tt)].sum() / w[m].sum()) for tt in TECHNAME}})
    df = pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)
    bl = pd.read_csv(RES / "F2_band_map.csv"); assert (bl.gep_id.to_numpy() == act.gep_id.to_numpy()).all()
    ref = pd.Series(l * w).groupby(bl.band_lcoe_rank.to_numpy()).sum() / pd.Series(w).groupby(bl.band_lcoe_rank.to_numpy()).sum()
    assert np.allclose(df.fe_lcoe_fe_weighted_mean.to_numpy(), ref.sort_index().to_numpy(), rtol=0, atol=1e-12)              # same ranking and means as Fig 3
    assert df.clusters.sum() == len(act) and abs(df.fe_population.sum() - w.sum()) < 1e-6 * w.sum()
    assert np.allclose(df[[f"share_{t}" for t in TECHNAME]].sum(1), 1, atol=1e-12)
    # compact two-line column headings (one three-line heading where no two-line wording fits) instead of
    # three- to five-line stacks, in columns as wide as their heading needs (cells drawn as vector quads), so adjacent headings no longer crowd;
    # the axis title moves into the panel title to give the table the width. Values, formats and shading unchanged.
    cols = [("clusters", "Clusters", "{:,.0f}"), ("fe_population", "Newly\nelectrified\n(1,000)", "{:,.0f}"), ("fe_lcoe_fe_weighted_mean", "Mean LCOE\n(USD/kWh)", "{:.4f}"),
            ("pvout_fe_weighted_mean", "Solar yield\n(kWh/kWp/day)", "{:.2f}"), ("mv_distance_km_fe_weighted_median", "MV distance\n(km)", "{:.1f}"),
            ("urban_tier_fe_pop_share", "Urban demand\ntier (share)", "{:.2f}"), ("investment_per_fe_person_fe_weighted_mean", "Investment\n(USD/person)", "{:,.0f}"),
            ("pop2020_median_cluster", "Median cluster\npopulation", "{:,.0f}"), ("c2_fe_pop_share", "2030 cohort\n(share)", "{:.2f}")]
    FIGW, TL, GAP_B, BW, RM = 190.0, 15.2, 3.5, 22.5, 2.4                             # mm: figure, table left (row labels outside), gap to (b), width of (b), right margin
    fig = plt.figure(figsize=(FIGW * MM, 92 * MM)); r_ = fig.canvas.get_renderer()
    M = np.column_stack([df[c].to_numpy(float) for c, *_ in cols]); N = (M - M.min(0)) / np.where(np.ptp(M, 0) > 0, np.ptp(M, 0), 1)
    S_ = [[cols[c][2].format(v / 1e3 if cols[c][0] == "fe_population" else v) for c, v in enumerate(row)] for row in M]

    def wmm(s):
        t_ = fig.text(0, 0, s, fontsize=7.5); v_ = t_.get_window_extent(r_).width / fig.dpi * 25.4; t_.remove(); return v_
    need = np.array([max(wmm(cols[c][1]), max(wmm(S_[r][c]) for r in range(K))) for c in range(len(cols))])
    TW = FIGW - TL - GAP_B - BW - RM; pad = (TW - need.sum()) / len(cols); assert pad >= 1.5, pad     # at least 1.5 mm between neighbouring headings
    xe = np.r_[0, np.cumsum(need + pad)]; xc = (xe[:-1] + xe[1:]) / 2
    ax = fig.add_axes([TL / FIGW, 0.08, TW / FIGW, 0.68]); ax.pcolormesh(xe, np.arange(K + 1), N, cmap=NEUTRAL_SEQ, vmin=0, vmax=1, shading="flat", edgecolors="none")
    ax.set_xlim(0, xe[-1]); ax.set_ylim(K, 0); ax.grid(False)
    for (r, c), v in np.ndenumerate(M):
        ax.text(xc[c], r + 0.5, S_[r][c], ha="center", va="center", fontsize=7.5, color="white" if N[r, c] > 0.55 else INK)
    ax.set_xticks(xc, [c[1] for c in cols], fontsize=7.5, linespacing=1.1); ax.xaxis.tick_top(); ax.set_yticks(np.arange(K) + 0.5, [f"Tranche {r}" for r in df["rank"]])
    ax.set_title("(a) Profiles of the VGAE tranches (representative run), ranked by mean LCOE (1 = lowest)", loc="left", pad=6)
    b = fig.add_axes([(TL + TW + GAP_B) / FIGW, 0.08, BW / FIGW, 0.68], sharey=ax); left = np.zeros(K)
    for t in ("Grid", "MG_PV_Hybrid", "SA_PV", "MG_Hydro"):
        v = df[f"share_{t}"].to_numpy(); b.barh(np.arange(K) + 0.5, v, left=left, color=TECHCOL[t], height=0.7, lw=0, label=TECHNAME[t]); left += v
    b.set_xlim(0, 1); b.xaxis.set_major_locator(FixedLocator([0, 0.5, 1])); b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); b.tick_params(labelleft=False); b.grid(axis="y", visible=False)
    b.set_xlabel("Share of the tranche's newly\nelectrified population", ha="right", x=1.0); b.xaxis.set_label_position("bottom")   # right-aligned: stays inside 190 mm
    b.legend(loc="upper right", bbox_to_anchor=(1.0, -0.2), fontsize=7.5, ncol=2, columnspacing=1.2); fig.canvas.draw(); ya = ax.title.get_window_extent().y0 / fig.bbox.height
    tb_b = fig.text(b.get_position().x1, ya, "(b) GEP technology\ncomposition", fontsize=plt.rcParams["axes.titlesize"], fontweight="bold", ha="right",
                    va="bottom")                                             # level with (a); right-aligned with (b), so it stays inside 190 mm
    fig.canvas.draw(); assert tb_b.get_window_extent(r_).x0 > ax.title.get_window_extent(r_).x1 + 0.1 * fig.dpi, "(a) and (b) titles collide"
    fig.canvas.draw(); hb = sorted((t_.get_window_extent(r_) for t_ in ax.get_xticklabels()), key=lambda e: e.x0)
    gaps = [(hb[i + 1].x0 - hb[i].x1) / fig.dpi * 25.4 for i in range(len(hb) - 1)]; assert min(gaps) >= 1.4, gaps        # headings do not crowd
    t3 = read_t3(); r2 = float(t3.loc["VGAE (30 seeds)", R2C])
    e_pv = float(t3.loc["VGAE (30 seeds)", "η² solar resource, PVOUT (cluster-weighted)"]); e_mv = float(t3.loc["VGAE (30 seeds)", "η² MV distance (cluster-weighted)"])
    B.save(fig, "S8_tranche_profiles",
           "Profiles and GEP technology composition of the eight VGAE tranches of the representative run (K = 8), ranked by population-weighted mean LCOE "
           "as in Fig. 3(a); descriptive summaries of one run (agreement between runs is weak: median adjusted Rand index 0.55). (a) Per tranche: settlement "
           "clusters; newly electrified population; population-weighted means of LCOE, solar yield and investment per newly electrified person; lower "
           "population-weighted median distance to GEP's medium-voltage network; share of newly electrified population in the urban demand tier (over 400 "
           "kWh per person per year); median cluster population (2020, unweighted); share in the 2030 cohort. Shading ranks each column across the tranches "
           "and is not comparable between columns. (b) Shares of newly electrified population by GEP technology. Across 30 runs the tranches separate solar "
           f"resource and distance to the medium-voltage network strongly (between-tranche share of variance {e_pv:.2f} and {e_mv:.2f}, cluster-weighted) "
           f"but cluster LCOE weakly (R² {r2:.2f}; Table 2), so tranche means span a narrow cost range.",
           [O / "data" / "fq2_nodes.parquet", RUN / "jobs" / MEDOID / "partitions.parquet", RES / "F2_band_map.csv", T3P],
           {"profiles": df}, K=8, weighting="FE population (means, shares, MV median); unweighted (cluster counts, median cluster population)",
           units="USD/kWh; kWh/kWp/day; km; USD; people; share")


# ============================================================================================================ figure set, part 2
# Visual redesign of the whole figure set and plain-language figure text for energy-system modellers and planners.
# Stored results only: no value, weight, partition, threshold or case selection changes. Summaries that are new to a figure (Fig 5 window links,
# Fig 7c label shares, Fig 8 case profiles, the graphical abstract) are defined in the captions and re-derived independently in figure_crosscheck.py.
# Figure text: newly electrified population (was FE population); 2025 / 2030 cohort (C1 / C2); linked settlement clusters (F); settlement clusters
# included in the analysis (active clusters); representative VGAE run (medoid, seed 24); no configuration codes on figures.
from matplotlib.collections import LineCollection

MN = {"vgae_medoid": "VGAE", "redcap": "REDCAP", "skater": "SKATER"}
METH = ["vgae_medoid", "redcap", "skater"]
LUS_KM = INSET_KM                                  # common local window (km square centred on Lusaka, Natural Earth): Figs 3 and 5 and the abstract
POPDEF = ("newly electrified population (the number of people projected by GEP to gain electricity access at their cluster's first "
          "electrification step)")
ATTR = "Province boundaries: geoBoundaries (CC BY 4.0); towns: Natural Earth (public domain). Projection: Africa Albers equal-area."
_EDGES = {}
# Tables are being relabelled in plain language (table builders): read them under either naming, mapped to the keys used here.
T3_ALIAS = {"GAE (10)": ["GAE (no probabilistic term; 10)"], "Untrained propagation, two hops (5)": ["Neighbourhood averaging (no training, two hops; 5)"],
            "Cost bins, tie-aware": ["Cost bins (equal population)"], "Cost bins, historical": ["Cost bins (equal count)"],
            "Coordinate control (5)": ["Location only (5)"], "Random control (5)": ["Random grouping (5)"]}
R2C = "LCOE R² between tranches (FE-population-weighted)"


def canon_methods(df):
    df = df.rename(index={new: old for old, news in T3_ALIAS.items() for new in news if new in df.index})
    return df.rename(columns={"LCOE R² between tranches (population-weighted)": R2C})


SD1 = ROOT / "data" / "supplementary_data_1"                   # public release: the printed table panels as CSV


def find_csv(pred, folders=("PUBLICATION_TABLES", "SI_TABLES")):
    """First table CSV (publication, then SI) whose content satisfies pred(DataFrame); tables are looked up by content, not number."""
    for d in ([PP / f for f in folders] if PP.is_dir() else [SD1]):
        for c in sorted(d.glob("*.csv")):
            try:
                t = pd.read_csv(c, thousands=",")
            except Exception:
                continue
            if pred(t):
                return c
    return None


def is_tranche_table(t):
    return "Method" in t.columns and any(str(c).startswith("Fragments, 8-NN") for c in t.columns)


def is_floor_table(t):
    return t.shape[1] > 1 and t.iloc[:, 0].astype(str).str.startswith(("Graph floor", "Minimum set by the graph")).any()


def absorption_refs():
    """Published REDCAP / SKATER shares of each technology's population in units dominated by another technology: the technology table
    (Table S10b) if present, otherwise the stand-alone PV row of the connected-unit comparison table. Returns ({technology: (redcap, skater)}, source path or None)."""
    t5 = find_csv(lambda t: any(str(c).startswith("Share of this technology's") and "units" in str(c) and "/" in str(c) for c in t.columns)
                  and t.iloc[:, 0].astype(str).eq("Grid").any(), ("SI_TABLES", "PUBLICATION_TABLES"))       # Table S10b
    if t5 is not None:
        t = pd.read_csv(t5, index_col=0); col = [c for c in t.columns if c.startswith("Share of this technology's") and "units" in c and "/" in c][0]
        out = {}
        for tk, nm in (("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")):
            _, r_, s_ = (float(v) for v in t.loc[nm, col].split(" / ")); out[tk] = (r_, s_)
        return out, t5
    key = "Share of stand-alone PV population in units dominated by another technology"
    c = find_csv(lambda t: t.shape[1] > 2 and t.iloc[:, 0].astype(str).str.startswith(key).any() and {"REDCAP", "SKATER"} <= set(t.columns), ("PUBLICATION_TABLES",))
    if c is None:
        return {}, None
    t = pd.read_csv(c, index_col=0); row = [i for i in t.index if str(i).startswith(key)][0]
    return {"SA_PV": (float(t.loc[row, "REDCAP"]), float(t.loc[row, "SKATER"]))}, c


T3P = find_csv(is_tranche_table) or PP / "PUBLICATION_TABLES" / "Table2.csv"                              # tranche comparison (Table 2)
S10P = find_csv(is_floor_table, ("SI_TABLES", "PUBLICATION_TABLES")) or PP / "SI_TABLES" / "TableS4a.csv"
ABS_REFS, ABS_SRC = absorption_refs()


def read_t3():
    return canon_methods(pd.read_csv(T3P, thousands=",").set_index("Method"))


def read_s10a():
    s10 = canon_methods(pd.read_csv(S10P, thousands=",").set_index(pd.read_csv(S10P, nrows=0).columns[0]))
    return s10.loc[[i for i in s10.index if str(i).startswith(("Graph floor", "Minimum set by the graph"))][0]]


def graph_edges(act):
    """Edges of the 8-nearest-neighbour analysis graph as positions in act (cached)."""
    if len(act) not in _EDGES:
        _EDGES[len(act)] = I.edge_index(pd.read_parquet(O / "graph" / "primary_union8.parquet"), act.gep_id.to_numpy())
    return _EDGES[len(act)]


def lusaka(places, x, y, km=LUS_KM):
    p_ = places[places.NAME == "Lusaka"]; assert len(p_) == 1
    cx, cy = (float(np.ravel(v)[0]) for v in proj(p_.LONGITUDE, p_.LATITUDE))
    return cx, cy, (np.abs(x - cx) <= km / 2) & (np.abs(y - cy) <= km / 2)


def draw_links(ax, x, y, a, b, colors, lw=0.45, z=2, alpha=1.0):
    """Links of the analysis graph (geographic adjacency between settlement clusters; never an electricity network)."""
    if len(a):
        ax.add_collection(LineCollection(np.stack([np.c_[x[a], y[a]], np.c_[x[b], y[b]]], axis=1), colors=colors, linewidths=lw, zorder=z,
                                         alpha=alpha, capstyle="round"))


def frame(ax, c=MUTED, lw=0.6):
    for sp_ in ax.spines.values():
        sp_.set_visible(True); sp_.set_color(c); sp_.set_linewidth(lw)


def window_axes(ax, cx, cy, km=LUS_KM):
    ax.set_xlim(cx - km / 2, cx + km / 2); ax.set_ylim(cy - km / 2, cy + km / 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False); ax.set_facecolor("white"); frame(ax, INK2, 0.7)


def lusaka_star(ax, cx, cy, fs=7.5, label=True):
    ax.plot(cx, cy, marker="*", ms=8, mfc="white", mec=INK, mew=0.7, zorder=9)
    if label:                                                      # Fig 5 names the star in its key instead (the label sat on graph links)
        ax.text(cx + 2.5, cy + 2.5, "Lusaka", fontsize=fs, ha="left", va="bottom", zorder=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))


def tint(c, f=0.4):
    return to_hex(f * np.array(to_rgb(c)) + (1 - f))


def legend_keep(ax, **kw):
    lg = ax.legend(**kw); ax.add_artist(lg); return lg


# ------------------------------------------------------------------------------------------------------------ Fig 1
def f1(B, n, adm1, adm2, places, variant="final"):
    """Fig 1: GEP technology for first electrification of the settlement clusters in the analysis (submitted Fig 2 concept), cohorts and coverage.
    capital labels and province names repositioned (Fig-1-only offsets; conflicts asserted), scale bar of (a) moved to the empty lower
    right. Variant 'final' = the manuscript figure (a-c); 'proposal_two_panel' = alternative layout: (a) and (b) only, side by side, with
    the coverage panel moved to the SI as a standalone figure (s_coverage_proposal); proposals are never part of the authoritative render set."""
    ex = pd.read_parquet(O / "data" / "fq2_exclusions.parquet")
    gep = pd.read_csv(os.environ["ZVR_GEP_CSV"], usecols=["id", "X_deg", "Y_deg"])
    res = ex[ex.cohort.isin(["C1", "C2"])].merge(gep, left_on="gep_id", right_on="id")
    cov = pd.read_csv(O / "data" / "fq2_coverage.csv"); act = n[n.active]; c0 = n[n.cohort == "C0"]
    if variant == "final":
        # the coverage panel moves to Fig S1c; (a) and (b) side by side and both larger than in the 2 x 2 layout
        fig = plt.figure(figsize=(W2C, 170 * MM))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.06, left=0.0, right=1.0, top=1 - 9 / 170, bottom=42 / 170)
        ax, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]); ax.set_anchor("N"); b.set_anchor("N")
    else:
        assert variant == "proposal_two_panel", variant
        # (a) in exactly the axes box it has in the final layout (so its labels keep the checked geometry); (b) beside it at the same width
        fig = plt.figure(figsize=(W2C, 150 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[1, 1.0], wspace=0.3, hspace=0.42)
        ax = fig.add_subplot(gs[:, 0]); ax.set_anchor("N"); pa = ax.get_position()
        b = fig.add_axes([pa.x1 + 6 / 190, pa.y0, pa.width, pa.height]); b.set_anchor("N")
    rx, ry = proj(res.X_deg, res.Y_deg)
    ax.hexbin(rx, ry, gridsize=95, mincnt=1, bins="log", cmap=LinearSegmentedColormap.from_list("g", ["#f2f1ee", "#d6d5cd"]), linewidths=0, zorder=1, rasterized=True)
    adm2.boundary.plot(ax=ax, color=AXIS, lw=0.2, zorder=2); adm1.boundary.plot(ax=ax, color=INK2, lw=0.6, zorder=4)
    x0, y0 = proj(c0.lon_deg, c0.lat_deg); ax.scatter(x0, y0, s=0.35, c=MUTED, lw=0, zorder=2.5, rasterized=True)
    a = act.iloc[np.random.default_rng(0).permutation(len(act))]; x, y = proj(a.lon_deg, a.lat_deg)
    ax.scatter(x, y, s=0.9, c=a.fe_technology.map(TECHCOL).to_numpy(), lw=0, zorder=3, rasterized=True)
    h = act[act.fe_technology == "MG_Hydro"]; hx, hy = proj(h.lon_deg, h.lat_deg)
    ax.scatter(hx, hy, s=15, marker="D", c=TECHCOL["MG_Hydro"], edgecolors=INK, linewidths=0.5, zorder=6.5)      # 18 clusters: clearly visible
    labs_ = towns(ax, places, TOWNS_F1, fs=7, off=TOWN_OFF_F1)        # provincial capitals only (was 13 towns)
    for _, r in adm1.iterrows():
        c = r.geometry.representative_point(); dx, dy = PROV_OFF_F1.get(r.shapeName, (0, 0))
        labs_.append(ax.text(c.x + dx, c.y + dy, r.shapeName.upper(), fontsize=6.5, color=INK2, ha="center", zorder=5, alpha=0.9,
                             path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")]))
    mv = mv_layer()
    if mv is not None:
        gproj(mv).plot(ax=ax, color=INK2, lw=0.3, alpha=0.7, zorder=2.5)
    mapaxes(ax); y0_, y1_ = ax.get_ylim(); ax.set_ylim(y0_, y1_ + 0.16 * (y1_ - y0_))      # headroom for the technology legend
    scalebar(ax, fs=7, loc=(0.74, 0.035)); north(ax, loc=(0.95, 0.95))                   # scale bar in the empty lower right (was over Western Province)
    pl_ = places[places.NAME.isin(TOWNS_F1)]; tx_, ty_ = proj(pl_.LONGITUDE, pl_.LATITUDE)
    conf = label_conflicts(fig, ax, labs_, [(u, v, "hydro") for u, v in zip(hx, hy)] + list(zip(tx_, ty_, pl_.NAME)), clear_mm=1.5)
    assert not conf, conf                                                               # no label overlaps another label, a hydro diamond or a capital marker
    # the Africa location inset is removed; the maps show Zambia only
    cnt = act.fe_technology.value_counts()
    ht = [Line2D([], [], ls="", marker="D" if t == "MG_Hydro" else "o", ms=4.5, mfc=TECHCOL[t], mec="none", label=f"{TECHNAME[t]} ({cnt[t]:,})")
          for t in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro")]
    ht[3].set_markeredgecolor(INK); ht[3].set_markeredgewidth(0.6); ht[3].set_markersize(6)
    legend_keep(ax, handles=ht, loc="upper left", ncol=2, fontsize=7, handletextpad=0.3, columnspacing=1.0, alignment="left", borderaxespad=0.1,
                title=f"GEP technology of the {len(act):,} settlement clusters in the analysis", title_fontsize=7)
    hd = [Line2D([], [], ls="", marker="o", ms=3, mfc=MUTED, mec="none", label=f"Linked clusters already electrified in 2020 ({len(c0):,}; not analysed)"),
          Line2D([], [], ls="", marker="h", ms=7, mfc="#d6d5cd", mec="none", label=f"Other GEP clusters electrified in 2025 or 2030 ({len(res):,}; density)"),
          Line2D([], [], color=INK2, lw=0.6, label="Province boundary (2020)"), Line2D([], [], color=AXIS, lw=0.5, label="District boundary (2020)"),
          Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=INK, label="Provincial capital (Lusaka: star)")]
    if mv is not None:
        hd.append(Line2D([], [], color=INK2, lw=0.6, alpha=0.7, label="Observed overhead MV lines (ZESCO, 2020-2022)"))
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=1, fontsize=7, handletextpad=0.3, alignment="left", title_fontsize=7,
              title=f"{len(n):,} linked settlement clusters: {len(act):,} in the analysis,\n{len(c0):,} already electrified in 2020. Points are cluster\n"
                    "centroids; no electricity network is shown.")
    panel(ax, "a", "GEP technology for first electrification")
    adm1.boundary.plot(ax=b, color=INK2, lw=0.4, zorder=2)
    for coh in ("C1", "C2"):
        m = act.cohort == coh; xx, yy = proj(act.lon_deg[m], act.lat_deg[m]); b.scatter(xx, yy, s=0.4 if variant == "final" else 0.6, c=COH[coh], lw=0, zorder=3, rasterized=True)
    mapaxes(b); x0b, x1b = b.get_xlim(); y0b, y1b = b.get_ylim(); b.set_ylim(y0b - 0.1 * (y1b - y0b), y1b)     # room below the map for the scale bar
    scalebar(b, loc=(0.05, 0.03), lw=2.0, fs=7, zorder=9); north(b, loc=(0.93, 0.22))
    b.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COH[c], mec="none", label=l) for c, l in
                      (("C1", f"2025 cohort: 11-year LCOE ({int((act.cohort == 'C1').sum()):,})"), ("C2", f"2030 cohort: 6-year LCOE ({int((act.cohort == 'C2').sum()):,})"))],
             loc="upper left", bbox_to_anchor=(0.0, 0.0), fontsize=7, handletextpad=0.3, borderaxespad=0.1)
    panel(b, "b", "2025 and 2030 cohorts")
    c = cov.set_index("fe_tech").loc[["Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV", "All"]]     # drawn in Fig S1c (s1), not here
    srcs = [O / "data" / "fq2_nodes.parquet", O / "data" / "fq2_exclusions.parquet", O / "data" / "fq2_coverage.csv", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")),
            next((LAY / "geoboundaries_ZMB_ADM2").glob("*.geojson")), next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))]
    cap_ab = ("Zambia's first-electrification technology landscape in the GEP scenario. (a) GEP technology for first electrification of the "
              f"{len(act):,} settlement clusters included in the analysis (GEP clusters linked to a World Bank DRE Atlas settlement polygon and first "
              "electrified in 2025 or 2030; hydro mini-grids as diamonds); grey points: linked clusters already electrified in 2020 (not analysed); "
              "shading: other GEP clusters electrified in 2025 or 2030 (log density of clusters). (b) The same clusters by cohort (2025 cohort: LCOE over "
              "11 years; 2030 cohort: 6 years). ")
    cap_end = ("Technologies are GEP scenario outputs, not observed or planned systems. Boundaries: geoBoundaries ADM1 and ADM2 (2020), CC BY 4.0 "
               "(Runfola et al. 2020); towns (provincial capitals): Natural Earth (public domain). "
               + ("Grey lines: overhead MV distribution lines mapped by ZESCO (World Bank Group, energydata.info, CC0 1.0; 2020-2022), observed published "
                  "infrastructure; neither the network GEP used as input nor a planned network. " if mv is not None else "No electricity network is shown. ") +
               "Projection: Africa Albers equal-area.")
    data_ = {"coverage": c.reset_index(), "cohort_counts": n.cohort.value_counts().rename_axis("cohort").reset_index(name="clusters"),
             "technology_counts": cnt.rename_axis("fe_technology").reset_index(name="clusters")}
    facts = dict(n_F=int(len(n)), n_active=int(n.active.sum()), n_residual_C1C2=int(len(res)), units="km; million people",
                 palette="technology colours of the submitted Fig 2, lightness-adjusted for colour-vision separation")
    if variant == "final":
        B.save(fig, "F1_study_area", cap_ab + "Coverage of the national scenario by technology: Fig. S1c. " + cap_end,
               [s_ for s_ in srcs if s_.name != "fq2_coverage.csv"], {k_: v_ for k_, v_ in data_.items() if k_ != "coverage"},
               weighting="counts on the maps", **facts)
    else:
        B.save(fig, "F1_study_area_proposal_two_panel", "Alternative layout (not in the manuscript set): Fig. 1 with panels (a) and (b) only; "
               "the coverage panel becomes a supplementary figure (S_coverage_proposal). " + cap_ab + cap_end, srcs, data_, weighting="counts on the maps",
               proposal=True, **facts)


COVERAGE_CAP = ("{lead}: for each technology, the share of its national newly electrified population (all GEP clusters first electrified in 2025 or "
                "2030; grey bar = 100%) that lies in the analysed settlement clusters, with the analysed and national populations printed; {popdef}. The "
                "analysed clusters hold 41.0% of the national total and under-represent stand-alone PV (4.5%). ")


def coverage_panel(a3, c, letter=None, legend_kw=None):
    """Coverage of the national scenario (Fig 1c): each technology's national total = 100%, with the analysed and national populations printed."""
    names = [TECHNAME[t] for t in ("Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV")] + ["All technologies"]; yy = np.arange(len(c))[::-1].astype(float)
    a3.barh(yy, 100.0, color="#e1e0d9", height=0.5, lw=0)
    a3.barh(yy, 100 * c.F_share_of_national_fe_population, color=[TECHCOL.get(t, INK2) for t in c.index], height=0.5, lw=0)
    for y_, (nat, f, s) in zip(yy, c[["national_fe_population", "F_fe_population", "F_share_of_national_fe_population"]].to_numpy()):
        assert abs(f / nat - s) < 1e-12
        amt = (f"{f / 1e3:,.1f} of {nat / 1e3:,.1f} thousand" if nat < 1e5 else f"{f / 1e6:,.2f} of {nat / 1e6:,.2f} million")
        a3.text(0, y_ + 0.3, f"{100 * s:.1f}%: {amt}", va="bottom", ha="left", fontsize=7, color=INK)
    a3.set_yticks(yy, names); a3.set_xlim(0, 100); a3.set_ylim(-0.45, len(c) - 0.1); a3.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    a3.set_xlabel("Share of the technology's national newly\nelectrified population in the analysed\nclusters (%)"); a3.grid(axis="y", visible=False)
    a3.tick_params(axis="y", length=0)
    from matplotlib.legend_handler import HandlerTuple
    a3.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#e1e0d9"), tuple(plt.Rectangle((0, 0), 1, 1, fc=TECHCOL.get(t, INK2)) for t in c.index)],
              labels=["National total of the technology\n(all GEP clusters) = 100%", "In the analysed settlement clusters"],
              **(legend_kw or dict(loc="upper left", bbox_to_anchor=(-0.02, -0.31))), fontsize=7, ncol=1, handlelength=2.6,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    panel(a3, letter, "Coverage of the national scenario") if letter else a3.set_title("Coverage of the national scenario", loc="left")


def s_coverage_proposal(B):
    """Alternative layout: the coverage panel of Fig 1 (c) as a standalone supplementary figure (same data and drawing),
    drawn at 140 mm (one-and-a-half column), the width at which it is meant to print. Never part of the authoritative render set."""
    cov = pd.read_csv(O / "data" / "fq2_coverage.csv"); c = cov.set_index("fe_tech").loc[["Grid", "MG_PV_Hybrid", "MG_Hydro", "SA_PV", "All"]]
    fig = plt.figure(figsize=(W15, 92 * MM)); a3 = fig.add_axes([0.25, 0.42, 0.72, 0.5]); coverage_panel(a3, c)
    B.save(fig, "S_coverage_proposal", "Alternative layout (not in the manuscript set): the coverage panel of Fig. 1 as a supplementary figure. "
           + COVERAGE_CAP.format(lead="Coverage of the national scenario", popdef=POPDEF) + "Technologies are GEP scenario outputs, not observed or planned systems.",
           [O / "data" / "fq2_coverage.csv"], {"coverage": c.reset_index()}, print_mm=140.0, weighting="newly electrified population", units="million people; %",
           proposal=True)


# ------------------------------------------------------------------------------------------------------------ Fig 3
F10_TITLE = {"vgae": "VGAE, one representative run", "kmeans": "k-means on the six features, one run", "costbins_tie_aware": "Cost bins (equal population)"}


def f10_data(act, part):
    ei, ej = graph_edges(act)
    srcs = {"vgae": MEDOID, "kmeans": KMEANS0, "costbins_tie_aware": TIEBINS}; ranks, labs, stats = {}, {}, []
    for k, job in srcs.items():
        lab = part(job)["label_K8_d0"].to_numpy(); r, s = tranche_stats(lab, act, ei, ej); ranks[k] = r; labs[k] = I.canonical(lab)
        stats.append(s.assign(method=k, job_id=job))
    st = pd.concat(stats, ignore_index=True)
    kjobs = [f"btu__kmeans__R6__primary_union8__kmeans_features{i:02d}" for i in range(5)]
    km = [part(j)["label_K8_d0"].to_numpy() for j in kjobs]
    ari_km = [adjusted_rand_score(km[i], km[j]) for i in range(5) for j in range(i + 1, 5)]
    f2 = pd.read_csv(RES / "F2_band_map.csv"); assert (f2.band_lcoe_rank.to_numpy() == ranks["vgae"]).all()       # same ranking as the validated F2 data
    return srcs, ranks, labs, st, kjobs, ari_km


def tranche_lcoe(ax, s, xlim, right=True, rank_label=True):
    """One method's eight tranches on an absolute log LCOE axis: population-weighted mean (dot) and interquartile range (bar)."""
    for _, r in s.iterrows():
        rk = int(r["rank"]); col = TR8[rk - 1]
        ax.plot([r.lcoe_wq25, r.lcoe_wq75], [rk, rk], color=col, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.plot(r.fe_weighted_mean_lcoe, rk, ls="", marker="o", ms=4.6, mfc=col, mec="white", mew=0.6, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(*xlim); ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.3])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0.4, 8.6); ax.set_yticks(range(1, 9), [str(i) for i in range(1, 9)] if rank_label else [])
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    if right:
        t2 = ax.twinx(); t2.set_ylim(0.4, 8.6); t2.set_yticks(range(1, 9), [f"{v:.4f}" for v in s.sort_values("rank").fe_weighted_mean_lcoe])
        t2.tick_params(axis="y", length=0, labelsize=7.5, colors=INK2); t2.grid(False)
        for sp_ in t2.spines.values():
            sp_.set_visible(False)


def f10(B, act, adm1, places, part, variant="B"):
    """Fig 3: tranches of VGAE, k-means and equal-population cost bins at K = 8. Variant B (used in the article): one column per method
    with the national map, the common Lusaka window with within-tranche graph links, and the absolute LCOE of each tranche; A: an alternative 2 x 2 layout."""
    srcs, ranks, labs, st, kjobs, ari_km = f10_data(act, part); ei, ej = graph_edges(act)
    x, y = proj(act.lon_deg, act.lat_deg); cmap = ListedColormap(TR8); order = np.random.default_rng(0).permutation(len(act))
    cx, cy, inw = lusaka(places, x, y); pl = places[places.NAME.isin(TOWNS10)]; px, py = proj(pl.LONGITUDE, pl.LATITUDE)
    lo = float(st.lcoe_wq25.min()) * 0.9; hi = float(st.lcoe_wq75.max()) * 1.1

    def national(ax, k, s_pt, label_towns, box):
        adm1.plot(ax=ax, color="#f4f3f0", edgecolor="none", zorder=0)
        ax.scatter(x[order], y[order], c=ranks[k][order], cmap=cmap, vmin=0.5, vmax=8.5, s=s_pt, lw=0, rasterized=True, zorder=2)
        adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=3)
        ax.plot(px, py, ls="", marker="o", ms=2.6, mfc="white", mec=INK, mew=0.5, zorder=5)
        if label_towns:
            for xx, yy, nm in zip(px, py, pl.NAME):
                dx, dy, ha = TOWN_OFF.get(nm, (12, 8, "left"))
                ax.text(xx + dx, yy + dy, nm, fontsize=7.5, color=INK, zorder=6, ha=ha, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.2))
        if box:
            ax.add_patch(plt.Rectangle((cx - LUS_KM / 2, cy - LUS_KM / 2), LUS_KM, LUS_KM, fill=False, ec=INK, lw=0.9, zorder=7))
        mapaxes(ax)

    def zoom(ax, k):
        """Smaller points and thinner links, so neighbouring tranches stay legible, and the rank printed on the larger connected parts."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        r, g = ranks[k], labs[k]; m = (g[ei] == g[ej]) & (inw[ei] | inw[ej])
        draw_links(ax, x, y, ei[m], ej[m], [TR8[v - 1] for v in r[ei[m]]], lw=0.55)
        ax.scatter(x[inw], y[inw], c=[TR8[v - 1] for v in r[inw]], s=7, edgecolors="white", linewidths=0.3, zorder=3, rasterized=True)
        idx = np.flatnonzero(inw); pos_ = -np.ones(len(act), int); pos_[idx] = np.arange(len(idx)); e2 = m & inw[ei] & inw[ej]
        A_ = coo_matrix((np.ones(int(e2.sum())), (pos_[ei[e2]], pos_[ej[e2]])), shape=(len(idx), len(idx)))
        nc, cc = connected_components(A_, directed=False); sz = np.bincount(cc); placed = []
        for c_ in np.argsort(-sz, kind="stable"):                 # largest connected parts in the window first; at most 7 numbers, 14 km apart
            if sz[c_] < 25 or len(placed) >= 7:
                break
            mem = idx[cc == c_]; j_ = mem[np.argmin(np.hypot(x[mem] - np.median(x[mem]), y[mem] - np.median(y[mem])))]
            if all(np.hypot(x[j_] - px_, y[j_] - py_) > 14 for px_, py_ in placed) and np.hypot(x[j_] - cx, y[j_] - cy) > 10:
                ax.text(x[j_], y[j_], str(int(r[j_])), fontsize=7.5, fontweight="bold", ha="center", va="center", color=INK, zorder=8,
                        bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=TR8[int(r[j_]) - 1], lw=1.0, alpha=0.92))
                placed.append((x[j_], y[j_]))
        lusaka_star(ax, cx, cy); window_axes(ax, cx, cy); scalebar(ax, km=20, loc=(0.05, 0.05), lw=1.8, fs=7.5, zorder=9)
        north(ax, loc=(0.93, 0.95), offset_pt=11, bg=True)

    frag = {k: st[st.method == k].fragments_8nn.sum() / 8 for k in srcs}
    if variant == "B":
        fig = plt.figure(figsize=(W2C, 205 * MM))
        g1 = fig.add_gridspec(2, 3, top=0.925, bottom=0.335, height_ratios=[1.0, 1.0], wspace=0.06, hspace=0.12, left=0.01, right=0.99)
        g2 = fig.add_gridspec(1, 3, top=0.255, bottom=0.07, wspace=0.42, left=0.045, right=0.935)
        for j, k in enumerate(srcs):
            a_ = fig.add_subplot(g1[0, j]); national(a_, k, 0.55, j == 0, True)
            scalebar(a_, fs=7.5); north(a_, loc=(0.93, 0.3))                  # scale bar and north arrow on every national map
            a_.text(0.01, 0.99, (f"This run:\n{frag[k]:.1f} connected\nparts per tranche\n(medians over\nruns: Table 2)" if k != "costbins_tie_aware" else
                                 f"Deterministic:\n{frag[k]:.1f} connected\nparts per tranche\n(Table 2)"),
                    transform=a_.transAxes, fontsize=7.5, va="top", ha="left", color=INK)      # upper left, outside Zambia
            panel(a_, "abc"[j], F10_TITLE[k])
            z = fig.add_subplot(g1[1, j]); zoom(z, k)
            if j == 0:
                z.set_title(f"Middle row: the {LUS_KM} km square around Lusaka (black squares above); numbers give the tranche rank of the larger "
                            "connected parts", loc="left", fontsize=7.5, fontweight="normal", color=INK2, pad=2)
            t = fig.add_subplot(g2[0, j]); tranche_lcoe(t, st[st.method == k].sort_values("rank"), (lo, hi))
            t.set_xlabel("Cluster LCOE (USD/kWh, log scale)")
            if j == 0:
                t.set_ylabel("Tranche rank")
            t.set_title("Mean (dot; value at right) and interquartile range" if j == 0 else "", loc="left", fontsize=7.5, fontweight="normal", color=INK2)
        fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=7, mfc=TR8[i], mec="none", label=str(i + 1)) for i in range(8)], loc="upper center", ncol=8,
                   bbox_to_anchor=(0.5, 0.995), fontsize=7.5, handletextpad=0.2, columnspacing=0.9, title_fontsize=7.5,
                   title="Tranche rank within each method, by population-weighted mean LCOE: 1 = lowest, 8 = highest (equal colour = equal rank, not equal cost)")
        fig.text(0.5, 0.282, "Tranche LCOE on one absolute scale (all three methods share the axis)", ha="center", fontsize=8, fontweight="bold", color=INK)
    else:
        fig = plt.figure(figsize=(W2C, 186 * MM)); gs = fig.add_gridspec(2, 2, wspace=0.04, hspace=0.1)
        axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
        for i, (ax, k) in enumerate(zip(axs, srcs)):
            national(ax, k, 1.1, i == 0, False); scalebar(ax, fs=7.5); north(ax, loc=(0.93, 0.27))
            s = st[st.method == k]
            ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=6, mfc=TR8[int(r["rank"]) - 1], mec="none", label=f"{int(r['rank'])}: {r.fe_weighted_mean_lcoe:.4f}")
                               for _, r in s.iterrows()], title="Rank: population-weighted\nmean LCOE (USD/kWh)", loc="upper left", ncol=2, fontsize=7.5, title_fontsize=7.5,
                      handletextpad=0.25, labelspacing=0.3, columnspacing=0.9, alignment="left", borderaxespad=0.2)
            ax.text(0.98, 0.02, f"{frag[k]:.1f} connected parts\nper tranche", transform=ax.transAxes, fontsize=7.5, va="bottom", ha="right", color=INK2)
            panel(ax, "abc"[i], F10_TITLE[k])
        sub = gs[1, 1].subgridspec(3, 1, hspace=0.35)
        for i, k in enumerate(srcs):
            t = fig.add_subplot(sub[i, 0]); tranche_lcoe(t, st[st.method == k].sort_values("rank"), (lo, hi), right=False)
            t.set_title(F10_TITLE[k], loc="left", fontsize=7.5, fontweight="normal")
            if i < 2:
                t.tick_params(labelbottom=False)
        t.set_xlabel("Cluster LCOE (USD/kWh, log scale)")
        fig.text(0.53, 0.47, "(d) All 24 tranches on one absolute LCOE scale", fontsize=8, fontweight="bold")
    ari_min = min(ari_km); ari_floor = np.floor(ari_min * 100) / 100          # a true lower bound at two decimals (never rounded up)
    t3 = read_t3()[R2C]
    r2 = {k: f"{t3[m]:.2f}" for k, m in (("vgae", "VGAE (30 seeds)"), ("kmeans", "k-means (5)"), ("bins", "Cost bins, tie-aware"))}
    gpath = O / "graph" / "primary_union8.parquet"
    srcfiles = [O / "data" / "fq2_nodes.parquet", gpath, RES / "F2_band_map.csv", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")),
                next((LAY / "naturalearth_10m_populated_places").glob("*.zip")), T3P] + [RUN / "jobs" / j / "partitions.parquet" for j in [MEDOID, TIEBINS] + kjobs]
    B.save(fig, "F10_cross_method_tranche_maps",
           "Tranches at K = 8 (K: the number of tranches) from three methods. Colour gives each tranche's rank by population-weighted mean LCOE within "
           "its own method (1 = lowest; weights: newly electrified population), so equal colours mean equal rank, not equal cost. Top: all settlement "
           f"clusters in the analysis, each map with a scale bar and north arrow; middle: the {LUS_KM} km square around Lusaka, with thin lines joining "
           "graph neighbours in the same tranche (geographic adjacency, not an electricity network) and the rank printed on the larger connected parts; "
           "bottom: each tranche's mean (dot; value at right) and interquartile range (bar; lower weighted quantiles) of cluster LCOE on one absolute scale. "
           f"(a) VGAE, representative run ({RUNS_DEF}). (b) k-means on the same six features (one of five runs; adjusted Rand index between the five runs "
           f"{ari_floor:.2f} or more). (c) Cost bins of equal newly electrified population (deterministic). Tranches are not connected planning units: each "
           "splits into many connected parts on the nearest-neighbour graph; the mean number per tranche printed at the upper left of each map refers to "
           "the grouping shown (this run for VGAE and k-means), and medians over runs are in Table 2. "
           f"VGAE tranches overlap widely in LCOE (between-tranche R² {r2['vgae']}, against {r2['kmeans']} for k-means and {r2['bins']} for equal-population "
           "cost bins; medians over runs, Table 2), so their colours rank tranche means, not cost classes. No electricity network is shown. " + ATTR,
           srcfiles, {"tranche_stats": st, "palette": pd.DataFrame({"rank": range(1, 9), "hex": TR8})},
           n_nodes=int(len(act)), K=8, kmeans_seed_ari_min=float(ari_min), weighting="newly electrified population (tranche means and quantiles); clusters drawn unweighted",
           units="USD/kWh; km", palette="ordinal multi-hue ramp (yellow-green to dark purple, lightness falling with rank), rank within method", layout_variant=variant)


RUNS_DEF = "the run most similar to the other 29 training runs"


# ------------------------------------------------------------------------------------------------------------ Fig 4
F11_ROWS = [("VGAE (30 seeds)", "VGAE (30 runs)", "nb"), ("GAE (10)", "GAE, no probabilistic term (10)", "nb"),
            ("Untrained propagation, two hops (5)", "Neighbourhood averaging, no training (5)", "nb"), ("k-means (5)", "k-means (5 runs)", "ns"),
            ("Cost bins, tie-aware", "Cost bins, equal population", "ns"), ("Cost bins, historical", "Cost bins, equal count", "ns"),
            ("Coordinate control (5)", "Location only (5 runs)", "ctl"), ("Random control (5)", "Random grouping (5 runs)", "ctl")]
F11_G3 = [("Fragments, 8-NN (training graph)", "o", "8-nearest-neighbour graph (used for training)", "8-NN (training): fragments"),
          ("Fragments, 10 km radius", "s", "10 km radius graph", "10 km radius: fragments"), ("Fragments, 5 km radius", "^", "5 km radius graph", "5 km radius: fragments")]


def f11(B, act, part, variant="C"):
    """Fig 4: tranche coherence against cost separation at K = 8 (submitted Figs 4 and 5a concepts). 
    variant C: one small panel per graph, so each graph's minimum (its own disconnected pieces, hatched) is drawn apart from the data; the
    between-tranche R² on the same rows; the tranche access-cost curves below. (Variant B, one panel with dashed minimum lines.)"""
    t3 = read_t3(); floor = read_s10a(); r2c = R2C
    tab = pd.DataFrame([{"method": m, **{g: float(t3.loc[m, g]) for g, *_ in F11_G3}, "lcoe_r2_between": float(t3.loc[m, r2c])} for m, *_ in F11_ROWS])
    colr = {"nb": INK, "ns": INK, "ctl": MUTED}; yy = np.arange(len(F11_ROWS))[::-1].astype(float)
    yy[:3] += 0.5; yy[-2:] -= 0.5                                   # gaps between the three groups
    rowcol = lambda m, grp: COL["vgae"] if m.startswith("VGAE") else colr[grp]
    fig = plt.figure(figsize=(W2C, 122 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.82], wspace=0.09, left=0.255, right=0.955, bottom=0.5, top=0.83)
    gnames = {"8-NN (training): fragments": "8-nearest-neighbour\ngraph (used for training)", "10 km radius: fragments": "10 km radius graph",
              "5 km radius: fragments": "5 km radius graph"}
    axs = []
    for i, (g, mk, lb, fc) in enumerate(F11_G3):
        ax = fig.add_subplot(gs[0, i], sharey=axs[0] if axs else None); axs.append(ax); fl_ = float(floor[fc])
        ax.axvspan(0.8, fl_, fc="#efeee9", ec="#b9b8b0", hatch="//////", lw=0, zorder=0)            # below the graph's own minimum: impossible
        ax.axvline(fl_, color=INK2, lw=1.0, zorder=1)
        ax.text(fl_ * 1.12, 1.0, f"minimum\n{fl_:g}", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2, va="bottom", ha="left")
        for y_, (m, lab, grp) in zip(yy, F11_ROWS):
            v = float(t3.loc[m, g]); col = rowcol(m, grp)
            ax.plot([fl_, v], [y_, y_], color=GRID, lw=1.0, zorder=2)
            ax.plot(v, y_, ls="", marker="o", ms=5.2, mfc=col, mec="white", mew=0.5, zorder=3)
        ax.set_xscale("log"); plainlog(ax); ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); ax.set_xlim(0.8, 2500); ax.grid(axis="y", visible=False)
        ax.set_title(gnames[fc], loc="center", fontsize=7.5, fontweight="normal", color=INK, pad=19)
        if i:
            ax.tick_params(labelleft=False)
        ax.tick_params(axis="y", length=0)
    a0 = axs[0]; a0.set_yticks(yy, [lab for _, lab, _ in F11_ROWS]); a0.set_ylim(yy.min() - 0.7, yy.max() + 0.9)
    for tl, (m, _, grp) in zip(a0.get_yticklabels(), F11_ROWS):
        tl.set_color(rowcol(m, grp)); tl.set_fontweight("bold" if m.startswith("VGAE") else "normal")
    for yg, txt in ((yy[0], "Neighbourhood-informed grouping"), (yy[3], "Non-spatial grouping"), (yy[6], "Diagnostic controls")):   # group headers in the gaps
        a0.text(0.01, yg + 0.62, txt, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, a0.transData), ha="left", va="center", fontsize=7.5,
                color=INK2, fontstyle="italic")
    axs[1].set_xlabel("Connected parts per tranche (log scale; medians over runs)")
    fig.text(0.255, 0.99, "(a) Spatial coherence: connected parts per tranche on three graphs", fontsize=8, fontweight="bold", ha="left", va="top")
    b = fig.add_subplot(gs[0, 3], sharey=a0)
    for y_, (m, lab, grp) in zip(yy, F11_ROWS):
        r2 = float(t3.loc[m, r2c]); col = rowcol(m, grp)
        b.plot([0, r2], [y_, y_], color=GRID, lw=1.0, zorder=1); b.plot(r2, y_, ls="", marker="o", ms=5.2, mfc=col, mec="white", mew=0.5, zorder=3)
        b.text(r2 + 0.07, y_, f"{r2:.2f}", fontsize=7.5, ha="left", va="center", color=INK2)
    b.set_xlim(0, 1.25); b.xaxis.set_major_locator(FixedLocator([0, 0.5, 1])); b.tick_params(labelleft=False, axis="y", length=0); b.grid(axis="y", visible=False)
    b.set_xlabel("Between-tranche share of\ncluster-LCOE variance (R²)"); b.set_title("(b) Cost separation", loc="left", pad=19)
    # (c) tranche access-cost curves (one run each, as mapped in Fig 3) and the key to (a)
    c = fig.add_axes([0.075, 0.085, 0.35, 0.27]); ei, ej = graph_edges(act)
    d3 = pd.read_csv(RES / "F3_supply_curves.csv"); nd = d3[(d3.method == "node_level") & (d3.cohort == "all")]
    # the cluster curve drawn as in Fig 7 (dark grey, thin) and the method line styles as in Fig S3 (k-means dash-dot,
    # cost bins fine dots), so no line style means different methods in different figures
    c.step(nd.cum_fe_pop / 1e6, nd.lcoe, where="post", color=INK2, lw=1.0, label="Settlement clusters (no aggregation)", zorder=1)
    curves, r2_mapped, labels_c = [], {}, {}
    w_ = act.fe_weight_people.to_numpy(float); l_ = act.fe_lcoe_usd_per_kwh.to_numpy(float); lbar = float((w_ * l_).sum() / w_.sum())
    for key, job, lab, col, ls, rm in (("vgae", MEDOID, "VGAE tranches, this run", COL["vgae"], "-", "VGAE (30 seeds)"),
                                       ("kmeans", KMEANS0, "k-means tranches, this run", INK2, "-.", "k-means (5)"),
                                       ("costbins_tie_aware", TIEBINS, "Cost bins, equal population", INK, (0, (1, 1)), "Cost bins, tie-aware")):
        g_ = I.canonical(part(job)["label_K8_d0"].to_numpy()); _, s = tranche_stats(g_, act, ei, ej)
        # the legend gives the plotted partition's own population-weighted between-tranche R²
        # (sum_g W_g (mean_g - mean)^2 / sum_i w_i (l_i - mean)^2), not the Table 2 median over runs
        Wg = np.bincount(g_, w_); mg = np.bincount(g_, w_ * l_) / Wg
        r2_mapped[key] = float((Wg * (mg - lbar) ** 2).sum() / (w_ * (l_ - lbar) ** 2).sum())
        labels_c[key] = f"{lab} (R² {r2_mapped[key]:.2f})"
        cum = np.r_[0, np.cumsum(s.fe_population.to_numpy())] / 1e6; yv = s.fe_weighted_mean_lcoe.to_numpy()
        c.step(cum, np.r_[yv, yv[-1]], where="post", color=col, ls=ls, lw=1.5, label=labels_c[key], zorder=3)
        curves.append(s.assign(method=key, job_id=job, cum_fe_pop_end=cum[1:] * 1e6, r2_between_this_partition=r2_mapped[key]))
    assert f"{r2_mapped['costbins_tie_aware']:.2f}" == f"{float(t3.loc['Cost bins, tie-aware', r2c]):.2f}"      # deterministic: equals Table 2
    c.set_ylim(0, 0.36); c.set_xlim(0, float(nd.cum_fe_pop.max()) / 1e6 * 1.02)                      # as Fig 7 (cluster LCOE maximum 0.351 is shown)
    c.yaxis.set_major_locator(FixedLocator(np.round(np.arange(0, 0.351, 0.05), 2))); c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    c.set_xlabel("Cumulative newly electrified population (million)"); c.set_ylabel("LCOE (USD/kWh)")
    c.legend(loc="upper left", bbox_to_anchor=(1.02, 1.02), title="(c) One run each (as in Fig. 3)", title_fontsize=7.5, alignment="left")
    c.set_title("(c) Tranche access-cost curves", loc="left")
    key = [plt.Rectangle((0, 0), 1, 1, fc="#efeee9", ec="#b9b8b0", hatch="//////", lw=0.4), Line2D([], [], color=INK2, lw=1.0),
           Line2D([], [], ls="", marker="o", ms=5.2, mfc=INK, mec="white")]
    fig.legend(handles=key, labels=["Below the graph's minimum\n(unreachable by any grouping)", "Minimum set by the graph's own\ndisconnected pieces (value above)",
                                    "Median over runs (Tables 2 and S3a)"],
               loc="upper left", bbox_to_anchor=(0.712, 0.385), title="(a) Key", title_fontsize=7.5, alignment="left", labelspacing=0.7)
    cur = pd.concat(curves, ignore_index=True)
    assert np.isclose(cur.groupby("method").fe_population.sum(), act.fe_weight_people.sum(), rtol=1e-12).all()
    B.save(fig, "F11_tranche_coherence_cost",
           "Spatial coherence and cost separation of tranches at K = 8 (medians over training runs, number of runs in brackets; Table 2 for the "
           "8-nearest-neighbour graph and R², Table S3a for all three graphs). (a) Connected "
           "parts (connected components) per tranche on the 8-nearest-neighbour graph used for training and on graphs linking clusters within 10 km "
           "and 5 km, one panel per graph. The vertical line marks the minimum set by each graph's own disconnected pieces (1.0, 48.0 and 266.6 per "
           "tranche; Table S3a), and the hatched area below it is unreachable by any grouping. (b) Population-weighted share of cluster-LCOE variance that "
           "lies between tranches (R²). (c) Access-cost curves of the tranches mapped in Fig. 3 (one run each), each tranche at its population-weighted "
           "mean LCOE, against the settlement clusters without aggregation; the R² in the legend is that of the run shown "
           f"({r2_mapped['vgae']:.2f} for this VGAE run and {r2_mapped['kmeans']:.2f} for this k-means run; cost bins are deterministic). "
           "Neighbourhood-informed grouping gives far fewer connected parts than k-means "
           "or cost bins on every graph and separates cost much less (R² 0.18 against 0.91-0.98). GAE and neighbourhood averaging (no training) give "
           "comparable fragmentation and the same R², so simpler neighbourhood averaging reproduces the measured coherence without VGAE training; the "
           "comparison does not decompose what the trained representation encodes. The points are outcomes, not an optimised trade-off; location-only and "
           "random grouping are diagnostic controls, not bounds; and a smooth tranche curve is not evidence of cost fidelity.",
           [T3P, S10P, RES / "F3_supply_curves.csv", O / "data" / "fq2_nodes.parquet", O / "graph" / "primary_union8.parquet"] +
           [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, KMEANS0, TIEBINS)],
           {"table3_values": tab, "graph_floor": floor.to_frame("value").reset_index(), "tranche_curves": cur},
           K=8, weighting="newly electrified population (R², tranche means, curves); connected parts unweighted", units="connected parts; R²; USD/kWh; million people",
           seeds="medians over runs in (a, b); single runs in (c)", layout_variant=variant,
           panel_c_r2_this_partition=r2_mapped, panel_c_legend_labels=labels_c, panel_c_jobs={"vgae": MEDOID, "kmeans": KMEANS0, "costbins_tie_aware": TIEBINS})


# ------------------------------------------------------------------------------------------------------------ Fig 5
def f12_data(act, part):
    P = partitions(part); D = {k: diag(v, act) for k, v in P.items()}
    w = act.fe_weight_people.to_numpy(float); W = w.sum(); tech = act.fe_technology.to_numpy()
    a9 = pd.read_csv(AUD / "A9_flags_summary_K8.csv").set_index("partition"); a9l = pd.read_csv(AUD / "A9_label_mv_distance_K8.csv")
    rl, rf, ra = [], [], []
    for k, (u, sh, lab, fl) in D.items():
        cl = lab[u]
        for L in LABORD:
            m = cl == L; rl.append({"partition": k, "label": L, "units": int((lab == L).sum()), "clusters": int(m.sum()), "fe_pop_share": float(w[m].sum() / W)})
        f = fl.flag.to_numpy()
        rf.append({"partition": k, "units": int(len(sh)), "flag_eligible_units": int((sh.n_clusters >= 30).sum()), "flags": int(f.sum()), "flagged_cluster_share": float(f.mean()),
                   "flagged_fe_pop_share": float(w[f].sum() / W), "cf_available": int(fl.cf_available.sum()), "cf_available_share_of_flags": float(fl.cf_available.sum() / f.sum())})
        dom = sh.dominant.to_numpy()[u]
        for t in ("Grid", "MG_PV_Hybrid", "SA_PV"):
            m = tech == t; ra.append({"partition": k, "technology": t, "share_in_units_with_other_plurality": float(w[m & (dom != t)].sum() / w[m].sum())})
    L_, F_, A_ = pd.DataFrame(rl), pd.DataFrame(rf).set_index("partition"), pd.DataFrame(ra)
    chk = L_.merge(a9l, on=["partition", "label"], suffixes=("", "_a9"))          # labels and flags recomputed here must equal the post-run audit (A9)
    assert len(chk) == 12 and (chk.clusters == chk.clusters_a9).all() and np.allclose(chk.fe_pop_share, chk.fe_pop_share_a9, rtol=0, atol=1e-12)
    assert (F_["flags"] == a9.loc[F_.index, "flags"]).all() and (F_.cf_available == a9.loc[F_.index, "cf_available"]).all() and (F_.flag_eligible_units == a9.loc[F_.index, "units_ge30"]).all()
    assert F_.units.to_dict() == {"vgae_medoid": 440, "redcap": 483, "skater": 483}
    for t, (r_, s_) in ABS_REFS.items():                                # REDCAP / SKATER equal the published table (VGAE there: 30-run median)
        for k, ref in (("redcap", r_), ("skater", s_)):
            got = A_[(A_.partition == k) & (A_.technology == t)].share_in_units_with_other_plurality.iat[0]; assert abs(got - ref) <= 0.0005, (k, t, got, ref)
    return P, D, L_, F_, A_


def f12(B, act, adm1, part, places, variant="A3"):
    """Fig 5: what a connected planning unit is (submitted Figs 8 and 6 concepts): national unit labels, the common Lusaka window with each unit's
    clusters joined by their graph links, flags, and the label / technology summaries. Variant A3:
    larger Lusaka windows (full-width row); flagged clusters as open markers so that unit shades (fill) and flags (no fill) cannot be confused; a
    key that shows each label's unit shades; (g) reduced to the values themselves. Variant A: windows beside the key.
    national scale bars in the empty lower right; window scale bars and north arrows below the frames (the
    windows are filled with data; window row 5% shorter, marker areas scaled with it); the star is named in the key only; (f) notes centred
    between the bars and no gridlines through them; (g) technology headings on their own rows (they sat on the first bar and the axis line).
    Layout is checked on the PDF itself (figure_layout_audit, strict for this figure)."""
    P, D, L_, F_, A_ = f12_data(act, part); w = act.fe_weight_people.to_numpy(float)
    x, y = proj(act.lon_deg, act.lat_deg); order = np.random.default_rng(0).permutation(len(act)); ei, ej = graph_edges(act)
    WTOP, WBOT = 0.745, 0.358; WSC = ((WTOP - WBOT) / (0.745 - 0.335)) ** 2       # window row; marker areas scale with the window area
    SB12 = (0.74, 0.035)                                                           # national scale bars: empty lower right (as in Fig 1)
    cx, cy, inw = lusaka(places, x, y); INS, inset_all, link_rows = {}, [], []
    UN = F_.units.to_dict()

    def nat_labels(ax, k, let):
        u, sh, lab, fl = D[k]; cc = np.array([LABCOL[v] for v in lab[u]])
        ax.scatter(x[order], y[order], s=0.5, c=cc[order], lw=0, rasterized=True, zorder=2); adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=3)
        ax.add_patch(plt.Rectangle((cx - LUS_KM / 2, cy - LUS_KM / 2), LUS_KM, LUS_KM, fill=False, ec=INK, lw=0.9, zorder=6))
        mapaxes(ax); scalebar(ax, loc=SB12, fs=7.5); north(ax, loc=(0.1, 0.9)); panel(ax, let, f"{MN[k]}: {UN[k]} connected planning units")

    def nat_flags(ax, k, let):
        u, sh, lab, fl = D[k]; f = fl.flag.to_numpy(); cf = fl.cf_available.to_numpy()
        ax.scatter(x[~f], y[~f], s=0.35, c=LIGHT, lw=0, rasterized=True, zorder=1)
        ax.scatter(x[f & ~cf], y[f & ~cf], s=1.0, c="#5f5e5a", lw=0, rasterized=True, zorder=2)
        ax.scatter(x[cf], y[cf], s=11, marker="x", c=INK, lw=0.6, zorder=3); adm1.boundary.plot(ax=ax, color=INK2, lw=0.35, zorder=4)
        mapaxes(ax); scalebar(ax, loc=SB12, fs=7.5); north(ax, loc=(0.1, 0.9)); panel(ax, let, f"Review candidate nodes, {MN[k]}")

    def win(ax, k, let):
        u, sh, lab, fl = D[k]
        sh_idx, n_units, n_conf, rows = membership_shades(u, lab, inw, ei, ej)
        m = (u[ei] == u[ej]) & (inw[ei] | inw[ej]); a, b = ei[m], ej[m]
        draw_links(ax, x, y, a, b, [SHADES4[lab[u[q]]][sh_idx[int(u[q])]] for q in a], lw=0.6)
        f = fl.flag.to_numpy() & inw; cc = {i_: SHADES4[lab[u[i_]]][sh_idx[int(u[i_])]] for i_ in np.flatnonzero(inw)}
        ax.scatter(x[inw & ~f], y[inw & ~f], s=13 * WSC, c=[cc[i_] for i_ in np.flatnonzero(inw & ~f)], edgecolors="white", linewidths=0.3, zorder=3, rasterized=True)
        ax.scatter(x[f], y[f], s=12 * WSC, facecolors="white", edgecolors=[cc[i_] for i_ in np.flatnonzero(f)], linewidths=1.0, zorder=4, rasterized=True)  # flagged: open
        # the window is filled with data, so the scale bar and north arrow sit below the frame, right-aligned,
        # and the star is named in the key (its in-map label sat on graph links)
        lusaka_star(ax, cx, cy, label=False); window_axes(ax, cx, cy)
        fy = 1.0 / (WTOP - WBOT) / 218.0                                          # axes fraction per mm (window height in mm)
        scalebar(ax, km=20, loc=(0.94 - 20 / LUS_KM, -5.3 * fy), lw=1.8, fs=7.5, zorder=9, clip=False)
        north(ax, loc=(0.985, -1.2 * fy), offset_pt=8)
        panel(ax, let, f"{MN[k]} units around Lusaka ({LUS_KM} km square)")
        INS[k] = {"units": n_units, "same_label_neighbour_pairs_sharing_a_shade": n_conf, "links_drawn": int(m.sum()), "flags_in_window": int(f.sum())}
        inset_all.append(rows.assign(partition=k)); link_rows.append(pd.DataFrame({"partition": k, "gep_a": act.gep_id.to_numpy()[a], "gep_b": act.gep_id.to_numpy()[b]}))

    def key(ax):
        """Key drawn by hand: each label's colour with its four unit shades, the window glyphs and the flag glyphs of (c)."""
        ax.axis("off"); ax.set_xlim(0, 190); ax.set_ylim(0, 23); tx = dict(fontsize=7.5, va="center", color=INK)
        ax.text(0, 21.5, "Unit label (a, b, d, e)", fontsize=7.5, fontweight="bold", va="center")
        for i, L in enumerate(LABORD):
            x0_ = 0 if i % 2 == 0 else 45; y0_ = 16.0 - 7.0 * (i // 2)
            for j_, c_ in enumerate(SHADES4[L]):
                ax.plot(x0_ + 1.6 + 3.0 * j_, y0_, ls="", marker="o", ms=5.2, mfc=c_, mec="white", mew=0.3)
            ax.text(x0_ + 13.5, y0_, LABNAME[L], **tx)
        # the key states that shades are individual connected units within a label, and what the crosses of (c) are
        ax.text(0, 2.3, "In (d, e) shades separate neighbouring units (shades are reused)", **tx)     # greedy colouring reuses shades
        ax.text(93, 21.5, "Windows (d, e)", fontsize=7.5, fontweight="bold", va="center")
        g0 = SHADES4["grid_favourable"][0]
        ax.plot([93.5, 97.5], [16.0, 16.0], color=g0, lw=0.8); ax.plot([93.5, 97.5], [16.0, 16.0], ls="", marker="o", ms=4, mfc=g0, mec="white", mew=0.3)
        ax.text(100, 16.0, "graph links within a unit\n(geographic adjacency, not a network)", **tx)
        # 'review candidate node' replaces 'technology-heterogeneity flag'; the third key column moves 2 units right
        ax.plot(95.5, 9.0, ls="", marker="o", ms=4.6, mfc="white", mec=g0, mew=1.0); ax.text(100, 9.0, "review candidate node (open marker)", **tx)
        ax.plot(95.5, 2.3, ls="", marker="*", ms=7, mfc="white", mec=INK, mew=0.7); ax.text(100, 2.3, "Lusaka", **tx)
        ax.text(150, 21.5, "Review candidate nodes (c)", fontsize=7.5, fontweight="bold", va="center")
        ax.plot(151.5, 16.0, ls="", marker="x", ms=5, mec=INK, mew=0.7); ax.text(154.5, 16.0, "GEP stores a cost for the\ndominant technology", **tx)
        ax.plot(151.5, 9.0, ls="", marker="o", ms=3.5, mfc="#5f5e5a", mec="none"); ax.text(154.5, 9.0, "no GEP cost for the\ndominant technology", **tx)
        ax.plot(151.5, 2.3, ls="", marker="o", ms=3.5, mfc=LIGHT, mec="none"); ax.text(154.5, 2.3, "not a review candidate", **tx)

    fig = plt.figure(figsize=(W2C, 218 * MM))
    r1 = fig.add_gridspec(1, 3, top=0.985, bottom=0.77, wspace=0.03, left=0.0, right=1.0)
    nat_labels(fig.add_subplot(r1[0, 0]), "vgae_medoid", "a"); nat_labels(fig.add_subplot(r1[0, 1]), "redcap", "b"); nat_flags(fig.add_subplot(r1[0, 2]), "vgae_medoid", "c")
    r2 = fig.add_gridspec(1, 2, top=WTOP, bottom=WBOT, wspace=0.03, left=0.005, right=0.995)    # bottom 0.335 -> WBOT (furniture strip)
    win(fig.add_subplot(r2[0, 0]), "vgae_medoid", "d"); win(fig.add_subplot(r2[0, 1]), "redcap", "e")
    key(fig.add_axes([0.01, 0.232, 0.98, 0.095]))
    r3 = fig.add_gridspec(1, 2, top=0.205, bottom=0.045, wspace=0.42, left=0.105, right=0.955)     # bottom 0.05 -> 0.045 for (g)
    yy = np.arange(3)[::-1]; ylab = [f"{MN[k]}\n({UN[k]} units)" for k in METH]
    d_ = fig.add_subplot(r3[0, 0])
    for y_, k in zip(yy, METH):
        left = 0.0
        for L in LABORD:
            s_ = float(L_[(L_.partition == k) & (L_.label == L)].fe_pop_share.iat[0]); d_.barh(y_, 100 * s_, left=100 * left, color=LABCOL[L], height=0.55, lw=0); left += s_
            if s_ > 0.08:
                d_.text(100 * (left - s_ / 2), y_, f"{100 * s_:.1f}", ha="center", va="center", fontsize=7.5, color="white")
        sm = L_[(L_.partition == k) & (L_.label.isin(["offgrid_solar_favourable", "mixed_transition"]))].set_index("label").fe_pop_share
        d_.text(0.8, y_ - 0.5, f"{PLAN['offgrid_solar_favourable']} {100 * sm['offgrid_solar_favourable']:.1f}%, {PLAN['mixed_transition']} "
                f"{100 * sm['mixed_transition']:.1f}%", va="center", fontsize=7.5, color=INK2)     # centred between bars, off the axis line
    d_.set_yticks(yy, ylab); d_.set_ylim(-0.75, 2.4); d_.set_xlim(0, 100); d_.set_xlabel("Share of newly electrified population (%)")
    d_.grid(False)                                                               # every value is printed; gridlines ran through the notes
    d_.tick_params(axis="y", length=0); panel(d_, "f", "Population by unit label")
    f_ = fig.add_subplot(r3[0, 1]); techs = [("Grid", "Grid extension"), ("MG_PV_Hybrid", "PV hybrid mini-grid"), ("SA_PV", "Stand-alone PV")]; yt, yl = [], []
    for gi, (t, nm) in enumerate(techs):                                           # one row per heading, then one per method
        yh = 11.8 - 4.4 * gi                                                       # 0.4 extra above each heading: groups read as groups
        f_.text(0, yh, nm, fontsize=7.5, color=INK, va="center", fontweight="bold")
        for i, k in enumerate(METH):
            a_ = float(A_[(A_.partition == k) & (A_.technology == t)].share_in_units_with_other_plurality.iat[0]); yb = yh - 1 - i
            f_.barh(yb, 100 * a_, height=0.6, color=TECHCOL[t], lw=0)
            f_.text(100 * a_ + 1.5, yb, f"{100 * a_:.1f}", va="center", fontsize=7.5, color=INK); yt.append(yb); yl.append(MN[k])
    f_.set_yticks(yt, yl, fontsize=7.5); f_.set_xlim(0, 105); f_.set_ylim(-0.6, 12.4); f_.grid(False); f_.tick_params(axis="y", length=0)
    f_.spines["left"].set_visible(False)
    f_.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100])); f_.set_xlabel("Share of the technology's newly electrified population (%)")
    panel(f_, "g", "Population in units dominated by another technology")
    B.save(fig, "F12_planning_units",
           "What a connected planning unit is, at K = 8: the representative VGAE run (440 units) and REDCAP (483 units, the median VGAE unit count over 30 "
           "runs); SKATER (483 units) appears in (f, g). (a, b) Each settlement cluster coloured by the descriptive label of its unit (grid-favourable if "
           "grid extension holds at least 60% of the unit's newly electrified population, otherwise mini-grid candidate if mini-grids hold at least 25%, "
           "off-grid solar-favourable if stand-alone PV holds at least 50%, else mixed transition). (c) Review candidate nodes of the VGAE run: "
           "settlement clusters whose modelled technology differs from the dominant technology of their connected planning unit, in units with at least "
           "30 clusters and a dominant technology holding at least 60% of the newly electrified population; crosses: review candidate nodes for which "
           "GEP stores a cost for the dominant technology. (d, e) The clusters in the "
           f"{LUS_KM} km square around Lusaka (black square in a, b), units in shades of their label colour, neighbouring units of the same label in "
           "different shades (shades are reused), each joined by the graph links between its clusters (geographic adjacency, not an electricity network); shades carry no other meaning; open markers: review candidate nodes. (f) Newly "
           "electrified population by unit label. (g) Share of each technology's newly electrified population that lies in units dominated by another "
           "technology (values for the partitions shown; Table S6b gives medians over 30 runs; hydro mini-grid, 0.1% of the population, omitted). The maps "
           "are not unit-count-matched (440 against 483); labels and review candidate nodes are descriptive screening diagnostics, not technology "
           "reassignments or investment recommendations, and by construction no review candidate node points to a cheaper GEP alternative. " + ATTR,
           [O / "data" / "fq2_nodes.parquet", AUD / "A9_flags_summary_K8.csv", AUD / "A9_label_mv_distance_K8.csv",
            next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")), O / "graph" / "primary_union8.parquet", next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))]
           + ([ABS_SRC] if ABS_SRC else []) + [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, *U483.values())],
           {"labels": L_, "flags": F_.reset_index(), "technology_absorption": A_, "membership_inset": pd.concat(inset_all, ignore_index=True),
            "window_links": pd.concat(link_rows, ignore_index=True)},
           units_per_partition=F_.units.to_dict(), inset={"window_km": LUS_KM, "centre": "Lusaka (Natural Earth)", "partitions": INS,
                                                         "links": "analysis-graph edges whose two clusters are in the same unit, at least one inside the window"},
           weighting="newly electrified population (labels, population of review candidate nodes, technology location); counts (review candidate nodes)",
           units="%; clusters", layout_variant=variant)


# ------------------------------------------------------------------------------------------------------------ Fig 6
def f4(B):
    """Fig 6: information loss and unit size against the number of connected planning units (2 x 2). 
    four visually distinct series: individual VGAE runs (open rings), VGAE medians at each K (filled, joined, with ranges), the reference count of
    483 units (a light band, not a dashed line) and the deterministic REDCAP / SKATER curves; no envelope or optimum is drawn."""
    d = pd.read_csv(RES / "F4_budget_curves.csv"); f5_ = pd.read_csv(RES / "F5_k_tradeoff.csv")
    met = [("unit_wRMSE", "LCOE error within units", "Weighted RMSE (USD/kWh)", False), ("unit_W1", "Shift of the LCOE distribution", "Wasserstein-1 distance (USD/kWh)", False),
           ("unit_extent_km_median", "Geographic extent of a typical unit", "Median unit extent (km, log scale)", True),
           ("unit_extent_km_popw_median", "Geographic extent weighted by population", "Lower population-weighted median\nunit extent (km, log scale)", True)]
    ub = d[d.kind == "utb_budget"]; nb, b0, b1 = ub.groupby("method").units.nunique().max(), int(ub.units.min()), int(ub.units.max())
    others = [("gae", "R6", "s", "GAE, no probabilistic term"), ("smoothing_h2", "R6", "^", "Neighbourhood averaging, no training"), ("kmeans", "R6", "D", "k-means"),
              ("costbins_tie_aware", "fe_lcoe", "X", "Cost bins, equal population")]
    fig, axs = plt.subplots(2, 2, figsize=(W2C, 158 * MM)); fig.subplots_adjust(wspace=0.3, hspace=0.42, bottom=0.215, top=0.955, left=0.1, right=0.93); axs = axs.ravel()
    v = f5_[(f5_.method == "vgae") & (f5_.features == "R6") & (f5_.family == "neural")].sort_values("K"); runs = pd.read_csv(RES / "F9_seed_metrics.csv")
    assert len(runs) == 30 and abs(float(runs.units.median()) - float(v[v.K == 8].units_median.iat[0])) < 1e-9
    ref = int(json.loads((RUN / "budgets.json").read_text(encoding="utf-8"))["budgets"]["R6_primary"]["vgae_R6_K8"])     # 483: median 482.5, rounded up for the benchmark
    assert ref == 483 and abs(float(v[v.K == 8].units_median.iat[0]) - 482.5) < 1e-9
    RUNC = "#8db6e8"                                                     # individual runs: light rings of the VGAE blue
    H = {}
    for ax, (m, title, ylab, logy), let in zip(axs, met, "abcd"):
        H["ref"] = ax.axvline(ref, color="#dcdbd4", lw=5.5, zorder=0, solid_capstyle="butt")
        for meth, ls, mk in (("redcap", "--", "v"), ("skater", ":", "s")):
            g = d[(d.kind == "utb_budget") & (d.method == meth)].sort_values("units")
            H[meth], = ax.plot(g.units, g[m], color=COL[meth], ls=ls, marker=mk, ms=3.6 if mk == "v" else 3, lw=1.2, zorder=2)   # REDCAP triangles (as Fig 7c)
            ax.annotate(LAB[meth], (g.units.iloc[-1], g[m].iloc[-1]), xytext=(4, 1 if meth == "skater" else 10), textcoords="offset points", fontsize=7.5, color=COL[meth],
                        va="center", fontweight="bold")
        H["runs"] = ax.scatter(runs.units, runs[m], s=9, facecolors="none", edgecolors=RUNC, linewidths=0.6, zorder=3)
        ax.errorbar(v.units_median, v[f"{m}_median"], yerr=[v[f"{m}_median"] - v[f"{m}_min"], v[f"{m}_max"] - v[f"{m}_median"]],
                    xerr=[v.units_median - v.units_min, v.units_max - v.units_median], fmt="none", ecolor=COL["vgae"], lw=0.8, capsize=0, zorder=4)
        H["vgae"], = ax.plot(v.units_median, v[f"{m}_median"], color=COL["vgae"], lw=0.8, marker="o", ms=5, mfc=COL["vgae"], mec="white", mew=0.6, zorder=5)
        for meth, feat, mk, lb in others:
            g = d[(d.kind == "btu_median_over_seeds") & (d.method == meth) & (d.features == feat) & (d.K == 8)]
            H[meth], = ax.plot(g.units, g[m], ls="", marker=mk, ms=4.6, mfc="white", mec=INK2, mew=0.8, zorder=4)
        ax.set_xscale("log"); plainlog(ax); ax.xaxis.set_major_locator(FixedLocator([300, 1000, 3000])); ax.set_xlim(200, 12000)
        ax.set_xlabel("Connected planning units (log scale)"); ax.set_ylabel(ylab); panel(ax, let, title)
        if logy:
            ax.set_yscale("log"); plainlog(ax, "y")
        ax.text(ref * 1.07, 0.985 if let == "c" else 0.02, f"reference:\n{ref} units", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2,
                va="top" if let == "c" else "bottom")
    v8 = v[v.K == 8].iloc[0]; at = {meth: d[(d.kind == "utb_budget") & (d.method == meth) & (d.units == ref)].iloc[0] for meth in ("redcap", "skater")}
    smaller = all(v8.unit_extent_km_median_median < at[mm].unit_extent_km_median for mm in at)          # direction checked, not assumed
    larger = all(v8.unit_extent_km_popw_median_median > at[mm].unit_extent_km_popw_median for mm in at)
    assert smaller and larger, (smaller, larger)
    axs[2].annotate("VGAE at K = 8: smaller typical\nunit than REDCAP and SKATER\nat 483 units", (v8.units_median, v8.unit_extent_km_median_median), xytext=(0.03, 0.05),
                    textcoords="axes fraction", fontsize=7.5, color=COL["vgae"], va="bottom", arrowprops=dict(arrowstyle="-", color=COL["vgae"], lw=0.7))
    axs[3].annotate("...but a larger unit for the\ntypical person (reversal)", (v8.units_median, v8.unit_extent_km_popw_median_median), xytext=(48, 18),
                    textcoords="offset points", fontsize=7.5, color=COL["vgae"], arrowprops=dict(arrowstyle="-", color=COL["vgae"], lw=0.7))
    for _, r in v[v.K.isin([4, 8, 16])].iterrows():
        if r.K == 8:                                               # clear of the individual runs, with a leader line
            axs[0].annotate("K = 8", (r.units_median, r.unit_wRMSE_median), xytext=(16, 17), textcoords="offset points", va="center", fontsize=7.5,
                            color=COL["vgae"], zorder=6, arrowprops=dict(arrowstyle="-", color=COL["vgae"], lw=0.6, shrinkA=0, shrinkB=3))
        else:
            axs[0].annotate(f"K = {int(r.K)}", (r.units_max if r.K == 16 else r.units_median, r.unit_wRMSE_median), xytext=(4, 0 if r.K == 16 else 7),
                            textcoords="offset points", va="center", fontsize=7.5, color=COL["vgae"], zorder=6)
    from matplotlib.legend_handler import HandlerTuple
    eb = (Line2D([], [], color=COL["vgae"], lw=0.8), H["vgae"])
    hd = [H["redcap"], H["skater"], Line2D([], [], color="#dcdbd4", lw=5.5), eb, H["runs"], H["gae"], H["smoothing_h2"], H["kmeans"], H["costbins_tie_aware"]]
    lb = [f"REDCAP: deterministic, unit count B set in advance ({nb} counts)", f"SKATER: deterministic, unit count B set in advance ({nb} counts)",
          f"Reference: {ref} units (median VGAE count at K = 8)", "VGAE median at each K (4-16), bars: range over 30 runs\n(the unit count is an outcome, not set in advance)",
          "VGAE individual runs at K = 8 (30)", "GAE, no probabilistic term, K = 8 (median over runs)", "Neighbourhood averaging, no training, K = 8 (median)",
          "k-means, K = 8 (median over runs)", "Cost bins, equal population, K = 8 (median over runs)"]
    fig.legend(hd, lb, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5, handler_map={tuple: HandlerTuple(ndivide=1)})
    B.save(fig, "F4_budget_curves",
           "Information loss and unit size against the number of connected planning units. REDCAP and SKATER: deterministic runs at every unit count B "
           f"set in advance on the nearest-neighbour graph ({nb} counts, {b0:,}-{b1:,} units; lines join counts and are not interpolated for any claim). "
           "VGAE: filled circles, the median over 30 training runs at K = 4, 6, 8, 12 and 16 (left to right), with bars giving the range over runs in "
           "both unit count and metric; for VGAE the unit count is an outcome of the tranches and the graph, not set in advance; open rings: the 30 "
           "individual runs at K = 8. Open grey markers: other two-stage methods at K = 8 (medians over runs). Light vertical band: "
           f"{ref} units, the median VGAE count at K = 8 used for the main comparison. (a) Population-weighted root-mean-square difference between cluster "
           "LCOE and its unit mean. (b) Wasserstein-1 distance between the population-weighted distributions of cluster LCOE and unit-mean LCOE (the area "
           "between the cluster-level and unit-level access-cost curves). (c) Median unit extent (bounding-box diagonal of member cluster centroids). (d) Lower "
           "population-weighted median of unit extent: half of the newly electrified population lives in units at most this wide. At 483 units the "
           "median VGAE unit is smaller than REDCAP's and SKATER's (c), but weighted by population VGAE units are larger (d). Equal-population cost bins "
           "(median extent 0 km, most units single clusters) cannot appear in (c).",
           [RES / "F4_budget_curves.csv", RES / "F5_k_tradeoff.csv", RES / "F9_seed_metrics.csv"], {"budget_curves": d, "vgae_by_K": v, "vgae_runs_K8": runs}, n_seeds_vgae=30,
           weighting="newly electrified population for weighted RMSE, W1 and weighted extent", units="USD/kWh; km; units")


# ------------------------------------------------------------------------------------------------------------ Fig 7
def f3(B, act, part):
    """Fig 7: access-cost curves (submitted Figs 5 and 9 concepts): the spatially traceable, label-coloured unit curves first, a clearer label summary,
    then the method and cohort comparison."""
    d = pd.read_csv(RES / "F3_supply_curves.csv"); w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float); W = w.sum()
    fig = plt.figure(figsize=(W2C, 158 * MM))
    top = fig.add_gridspec(1, 3, top=0.885, bottom=0.575, wspace=0.42, width_ratios=[1, 1, 1.3], left=0.075, right=0.975)
    bot = fig.add_gridspec(1, 3, top=0.36, bottom=0.085, wspace=0.1, left=0.075, right=0.975)
    P = partitions(part); nd = d[(d.method == "node_level") & (d.cohort == "all")]; segs_out, summ = [], []
    axs = []
    for j, k in enumerate(("vgae_medoid", "redcap")):
        ax = fig.add_subplot(top[0, j], sharey=axs[0] if axs else None); axs.append(ax); u, sh, lab, fl = diag(P[k], act)
        fe = np.bincount(u, w); mean = np.bincount(u, w * l) / fe; o = np.argsort(mean, kind="stable"); cum = np.r_[0, np.cumsum(fe[o])] / 1e6
        g = d[(d.cohort == "all") & (d.method == k)]
        assert len(g) == len(o) and np.allclose(np.sort(mean), np.sort(g.lcoe.to_numpy()), rtol=0, atol=1e-12) and abs(cum[-1] * 1e6 - g.cum_fe_pop.max()) < 1e-6 * g.cum_fe_pop.max()
        ax.add_collection(LineCollection([[(cum[i], mean[o][i]), (cum[i + 1], mean[o][i])] for i in range(len(o))], colors=[LABCOL[v] for v in lab[o]], lw=3.2, zorder=3))
        ax.step(nd.cum_fe_pop / 1e6, nd.lcoe, where="post", color=INK2, lw=0.9, zorder=4)
        segs_out.append(pd.DataFrame({"partition": k, "unit_rank": np.arange(1, len(o) + 1), "fe_population": fe[o], "unit_mean_lcoe": mean[o], "label": lab[o]}))
        ax.set_xlim(0, cum[-1] * 1.02); ax.set_ylim(0, 0.36); ax.set_xlabel("Cumulative newly electrified\npopulation (million)")
        if k == "vgae_medoid":                                      # the step of the run's most populous unit (the unit of Fig 8b)
            T = top_unit(act, part); s0, s1_ = T["cum_start"] / 1e6, T["cum_end"] / 1e6
            assert np.isclose(cum[T["curve_rank"] - 1], s0) and np.isclose(mean[o][T["curve_rank"] - 1], T["mean_lcoe"])
            ax.add_patch(plt.Rectangle((s0, T["mean_lcoe"] - 0.01), s1_ - s0, 0.02, fill=False, ec=INK, lw=0.9, zorder=6))
            ax.annotate(f"most populous unit (Fig. 8b):\n{T['fe_population']:,.0f} people,\n{T['mean_lcoe']:.3f} USD/kWh", (s1_, T["mean_lcoe"] - 0.01),
                        xytext=(0.5, 0.05), textcoords="axes fraction", fontsize=7.5, color=INK, ha="left", va="bottom", zorder=7,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
            hl = pd.DataFrame([{k_: v_ for k_, v_ in T.items() if k_ != "members"}])
        panel(ax, "ab"[j], f"{MN[k]}: {len(o)} units by label")
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("LCOE (USD/kWh)")
    fig.legend(handles=[Line2D([], [], color=LABCOL[L], lw=3.2, label=LABNAME[L]) for L in LABORD] + [Line2D([], [], color=INK2, lw=0.9, label="Settlement clusters (no aggregation)")],
               loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.36, 0.905), title="(a–c) Colour: descriptive unit label (not the method)", title_fontsize=7.5)
    sub_c = top[0, 2].subgridspec(1, 2, wspace=0.1); c_ = fig.add_subplot(sub_c[0, 0]); c2 = fig.add_subplot(sub_c[0, 1], sharey=c_)
    mk = {"vgae_medoid": "o", "redcap": "v", "skater": "s"}; mvd = act.mv_dist_km_gep.to_numpy(float)
    for i, k in enumerate(METH):
        u, sh, lab, fl = diag(P[k], act); cl = lab[u]
        for gi, L in enumerate(LABORD):
            m = cl == L; pop = float(w[m].sum()); ml = float((w * l)[m].sum() / w[m].sum()) if pop > 0 else np.nan
            mvm = float(I._wquantile(mvd[m], w[m], 0.5)) if pop > 0 else np.nan
            summ.append({"partition": k, "label": L, "clusters": int(m.sum()), "fe_population": pop, "fe_population_share": pop / W, "fe_weighted_mean_lcoe": ml,
                         "mv_distance_km_popw_median": mvm})
            if pop > 0:
                yb = gi + (i - 1) * 0.26
                for ax_, val in ((c_, ml), (c2, mvm)):
                    ax_.plot(val, yb, ls="", marker=mk[k], ms=5, mfc=LABCOL[L], mec=INK, mew=0.5, zorder=3)
    c_.set_yticks(range(4), [LABNAME[L].replace("-favourable", "-\nfavourable").replace(" candidate", "\ncandidate").replace(" transition", "\ntransition")
                             for L in LABORD])
    c_.set_ylim(3.6, -1.15); c_.set_xlim(0.08, 0.40); c_.grid(axis="y", visible=False); c_.set_xlabel("Mean LCOE\n(USD/kWh)")
    c_.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3]))
    c2.set_xscale("log"); plainlog(c2); c2.tick_params(labelleft=False); c2.grid(axis="y", visible=False); c2.set_xlabel("Median distance to\nMV network (km)")
    c_.legend(handles=[Line2D([], [], ls="", marker=mk[k], ms=5, mfc="white", mec=INK, label=MN[k]) for k in METH], loc="upper right", fontsize=7.5, ncol=1,
              handletextpad=0.1, borderaxespad=0.2)
    panel(c_, "c", "Label profiles")
    titles = {"all": "Both cohorts (pooled unit means)", "C1": "2025 cohort (11-year LCOE)", "C2": "2030 cohort (6-year LCOE)"}
    order = [("node_level", INK2, 1.0, "-", "butt"), ("vgae_medoid", COL["vgae"], 1.6, "-", "butt"), ("redcap", COL["redcap"], 1.4, (0, (4, 1.6)), "butt"),
             ("skater", COL["skater"], 1.8, (0, (0.1, 2.2)), "round")]
    nun = d[d.cohort == "all"].groupby("method").size()
    leg = {"node_level": "Settlement clusters (no aggregation)", "vgae_medoid": f"VGAE, representative run ({nun['vgae_medoid']} units)",
           "redcap": f"REDCAP ({nun['redcap']} units)", "skater": f"SKATER ({nun['skater']} units)"}
    bx = []
    for i, (coh, let) in enumerate(zip(("all", "C1", "C2"), "def")):
        ax = fig.add_subplot(bot[0, i], sharey=bx[0] if bx else None); bx.append(ax)
        for m, col, lw, ls, cap in order:
            g = d[(d.cohort == coh) & (d.method == m)]; ax.step(g.cum_fe_pop / 1e6, g.lcoe, where="post", color=col, lw=lw, ls=ls, dash_capstyle=cap, label=leg[m])
        ax.set_xlim(0, float(d[d.cohort == coh].cum_fe_pop.max()) / 1e6 * 1.02)       # from 0, as in (a, b) and Fig 4c
        panel(ax, let, titles[coh])
        if i:
            ax.tick_params(labelleft=False)
    bx[0].set_ylabel("LCOE (USD/kWh)"); bx[0].set_ylim(0, 0.36)
    fig.text(0.525, 0.012, "Cumulative newly electrified population (million)", ha="center", fontsize=8)
    fig.legend(*bx[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.525, 0.39), columnspacing=1.4, handlelength=2.6,
               title="(d–f) Colour and line style: method", title_fontsize=7.5)
    S = pd.DataFrame(summ)
    assert np.allclose(S.groupby("partition").fe_population.sum(), w.sum(), rtol=1e-12) and (S.groupby("partition").clusters.sum() == len(act)).all()
    B.save(fig, "F3_supply_curves",
           "Population-weighted access-cost curves: LCOE against cumulative newly electrified population, with connected planning units at K = 8 ordered "
           "by population-weighted mean LCOE (representative VGAE run, 440 units; REDCAP and SKATER, 483 units each). (a, b) Unit curves for VGAE and "
           "REDCAP, each unit's step coloured by its descriptive label (rule as in Fig. 5), against the settlement clusters without aggregation (dark "
           f"grey); the box in (a) marks the step of the run's most populous unit (Fig. 8b; {T['clusters']} clusters, {T['fe_population']:,.0f} people, "
           f"mean LCOE {T['mean_lcoe']:.3f} USD/kWh). (c) Label profiles: population-weighted mean cluster LCOE and lower population-weighted median distance to GEP's medium-voltage "
           "network in units of each label (Fig. 5f gives each label's share of newly electrified population). (d) Both "
           "cohorts pooled, each unit at the mean of all its clusters. (e, f) The 2025 and 2030 cohorts separately, each unit at the mean of that cohort's "
           "clusters (LCOE over 11 and 6 years, so the two cohorts are not on a common cost basis). The VGAE run is not count-matched to REDCAP and SKATER "
           "(Table 3 compares all 30 runs); the curves describe the GEP scenario as access-cost rankings, not engineering supply curves, and are not plans or savings.",
           [RES / "F3_supply_curves.csv", O / "data" / "fq2_nodes.parquet"] + [RUN / "jobs" / j / "partitions.parquet" for j in (MEDOID, *U483.values())],
           {"curves": d, "label_steps": pd.concat(segs_out, ignore_index=True), "label_summary": S, "highlight_unit": hl}, weighting="newly electrified population",
           units="USD/kWh; million people",
           cohort_definition="C1: first electrified in the 2025 step (11-year LCOE, 2020 start); C2: 2030 step (6-year LCOE, 2025 start)")


# ------------------------------------------------------------------------------------------------------------ Fig 8
ROLE = {"typical": "Typical unit", "high_population": "Most populous unit", "technology_heterogeneous": "Lowest dominant-technology share",
        "spatially_economically_extreme": "Spatially or economically extreme unit"}


def greedy_greys(sizes, pairs, n=3):
    """One of n greys per unit (sizes: unit -> clusters) so that units joined by a graph link get different greys where possible (largest first)."""
    nb = {v: set() for v in sizes}
    for p_, q_ in pairs:
        if p_ != q_:
            nb[p_].add(q_); nb[q_].add(p_)
    sh = {}
    for v in sorted(nb, key=lambda z: (-sizes[z], z)):
        used = {sh[q] for q in nb[v] if q in sh}; free = [s_ for s_ in range(n) if s_ not in used]
        sh[v] = free[0] if free else min(range(n), key=lambda s_: sum(sh.get(q) == s_ for q in nb[v]))
    return sh


def f7_cases(act, part):
    """Case profiles of the four rule-selected units (F7_examples.csv rows, unchanged) with the selected unit's technology composition by newly
    electrified population and the number of REDCAP / SKATER units holding its clusters (both re-derived in figure_crosscheck.py)."""
    ex, wn = pd.read_csv(RES / "F7_examples.csv"), pd.read_csv(RES / "F7_window_nodes.csv"); P = partitions(part)
    pos = pd.Series(np.arange(len(act)), index=act.gep_id.to_numpy()); w = act.fe_weight_people.to_numpy(float); tech = act.fe_technology.to_numpy()
    rows, sel_idx = [], {}
    for i, e in ex.iterrows():
        g = wn[wn.example == i]; idx = pos.loc[g.gep_id[g.in_selected_unit]].to_numpy()
        uv = np.unique(P["vgae_medoid"][idx]); assert len(uv) == 1 and (P["vgae_medoid"] == uv[0]).sum() == len(idx) == int(e.n_clusters)   # the whole unit
        assert abs(w[idx].sum() - e.fe_population) < 1e-6 * e.fe_population
        sel_idx[i] = idx
        rows.append({"example": i, "role": e.role, "n_clusters": int(e.n_clusters), "fe_population": float(e.fe_population), "mean_lcoe": float(e.mean_lcoe),
                     "lcoe_sd": float(e.lcoe_sd), "extent_km": float(e.extent_km), "planning_label": e.planning_label, "n_flags": int(e.n_flags),
                     "redcap_units_holding": int(len(np.unique(P["redcap"][idx]))), "skater_units_holding": int(len(np.unique(P["skater"][idx]))),
                     **{f"share_{t}": float(w[idx][tech[idx] == t].sum() / w[idx].sum()) for t in TECHNAME}})
    cp = pd.DataFrame(rows)
    for i, e in ex.iterrows():                                     # equal to the counts drawn from the window table
        g = wn[wn.example == i]; assert cp.redcap_units_holding[i] == g.loc[g.in_selected_unit, "redcap_unit"].nunique() and cp.skater_units_holding[i] == g.loc[g.in_selected_unit, "skater_unit"].nunique()
    return ex, cp, sel_idx, P


def f7_round4(B, act, part, adm1=None, variant="A", places=None):   # earlier layout (render 20261126T105330Z); superseded by f7, kept for provenance
    """Fig 8: the four rule-selected units as cases (submitted Figs 10 and 11 concepts): per case a square map of the unit's clusters in their GEP
    technology colour joined by their graph links, with flags, and a compact profile. Variant A (chosen): 2 x 2 cases, map + profile; B: one row per
    case with an added REDCAP map."""
    ex, cp, sel_idx, P = f7_cases(act, part); x, y = proj(act.lon_deg, act.lat_deg); ei, ej = graph_edges(act)
    u = part(MEDOID)["unit_K8_d0"].to_numpy(); fl = I.flags_of(u, act, I.shares(u, act)); flag = fl.flag.to_numpy(); tech = act.fe_technology.to_numpy()

    def view(i):
        idx = sel_idx[i]; x0, x1, y0, y1 = x[idx].min(), x[idx].max(), y[idx].min(), y[idx].max(); side = 1.12 * max(x1 - x0, y1 - y0)
        return (x0 + x1) / 2, (y0 + y1) / 2, side

    def case_map(ax, i, kind="vgae"):
        idx = sel_idx[i]; mx, my, side = view(i); inv = (np.abs(x - mx) <= side / 2) & (np.abs(y - my) <= side / 2)
        sel = np.zeros(len(act), bool); sel[idx] = True; n = len(idx); s_sel = float(np.clip(9000 / n, 4, 30)); lw = 0.9 if n < 50 else 0.5
        if kind == "vgae":
            ax.scatter(x[inv & ~sel], y[inv & ~sel], s=1.6, c=LIGHT, lw=0, rasterized=True, zorder=1)
            m = sel[ei] & sel[ej]; draw_links(ax, x, y, ei[m], ej[m], INK2, lw=lw, z=2, alpha=0.75)
            # flagged clusters as open markers (white fill, rim in the technology colour), as in Fig 5d, e; crosses are kept
            # for Fig 5c, where they mean flags for which GEP stores a cost for the dominant technology (none of the flags in these units)
            for t in ("Grid", "SA_PV", "MG_PV_Hybrid"):
                q = sel & (tech == t) & ~flag; ax.scatter(x[q], y[q], s=s_sel, c=TECHCOL[t], edgecolors="white", linewidths=0.3, zorder=3, rasterized=True)
                q = sel & (tech == t) & flag; ax.scatter(x[q], y[q], s=s_sel, facecolors="white", edgecolors=TECHCOL[t], linewidths=1.1, zorder=4, rasterized=True)
            q = sel & (tech == "MG_Hydro"); ax.scatter(x[q], y[q], s=s_sel * 2.2, marker="D", c=np.where(flag[q], "white", TECHCOL["MG_Hydro"]).tolist(),
                                                       edgecolors=np.where(flag[q], TECHCOL["MG_Hydro"], "white").tolist(), linewidths=0.4, zorder=3.5)
        else:
            cu = P[kind]; hold = np.isin(cu, np.unique(cu[idx])); hit = inv & hold
            ax.scatter(x[inv & ~hold], y[inv & ~hold], s=1.6, c=LIGHT, lw=0, rasterized=True, zorder=1)
            m = (cu[ei] == cu[ej]) & hold[ei] & (inv[ei] | inv[ej]); nbr = hold[ei] & hold[ej] & inv[ei] & inv[ej] & (cu[ei] != cu[ej])
            gsh = greedy_greys(pd.Series(cu[hit]).value_counts().to_dict(), list(zip(cu[ei[nbr]].tolist(), cu[ej[nbr]].tolist())))
            gcol = {k_: ("#1f1f1d", "#77766f", "#b0afa8")[s_] for k_, s_ in gsh.items()}
            draw_links(ax, x, y, ei[m], ej[m], [gcol[int(cu[q])] for q in ei[m]], lw=lw * 0.9, z=2)
            ax.scatter(x[hit], y[hit], s=s_sel * 0.8, c=[gcol[int(v)] for v in cu[hit]], edgecolors="white", linewidths=0.25, zorder=3, rasterized=True)
        ax.set_xlim(mx - side / 2, mx + side / 2); ax.set_ylim(my - side / 2, my + side / 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        frame(ax, AXIS, 0.6); km = max(k for k in (1, 2, 5, 10, 20, 25, 50, 100) if k <= 0.3 * side); scalebar(ax, km=km, loc=(0.05, 0.05), lw=2.0, fs=7.5, zorder=9)
        north(ax, loc=(0.94, 0.965), offset_pt=10, bg=True)                # north arrow on every map

    def locator(ax, i):
        """Larger locator with province boundaries, Lusaka and the view (a small view is drawn at least 40 km wide and marked by a dot)."""
        mx, my, side = view(i); adm1.plot(ax=ax, color="#f4f3f0", edgecolor=MUTED, lw=0.3); pad = max(side / 2, 20)
        ax.add_patch(plt.Rectangle((mx - pad, my - pad), 2 * pad, 2 * pad, fill=False, ec=INK, lw=1.1, zorder=5))
        if side / 2 < 20:
            ax.plot(mx, my, ls="", marker="o", ms=2.2, mfc=INK, mec="none", zorder=6)
        lp = places[places.NAME == "Lusaka"]; lx, ly = proj(lp.LONGITUDE, lp.LATITUDE)
        ax.plot(lx, ly, ls="", marker="*", ms=5.5, mfc="white", mec=INK, mew=0.5, zorder=6); mapaxes(ax)
        ax.set_xlim(*adm1.total_bounds[[0, 2]]); ax.set_ylim(*adm1.total_bounds[[1, 3]]); ax.set_anchor("E")

    def profile(ax, i):
        r = cp.iloc[i]; ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        lines = [f"{r.n_clusters:,} settlement clusters", f"{r.fe_population:,.0f} people newly electrified", f"Mean LCOE {r.mean_lcoe:.3f} USD/kWh",
                 f"  (standard deviation {r.lcoe_sd:.3f})", f"Extent {r.extent_km:,.0f} km · flags: {r.n_flags}",
                 f"Same clusters lie in {r.redcap_units_holding} REDCAP", f"and {r.skater_units_holding} SKATER units"]
        ax.text(0.0, 0.93, f"Unit label: {LABNAME[r.planning_label].lower()}", fontsize=7.2, fontweight="bold", va="top", color=INK)
        ax.text(0.0, 0.83, "\n".join(lines), fontsize=7.5, va="top", color=INK, linespacing=1.2)
        left = 0.0; yb = 0.31
        ax.text(0.0, yb + 0.115, "Technology (share of population)", fontsize=7.5, color=INK2, va="bottom")
        ax.text(0.0, 0.03, "Location of the\nview in Zambia\n(Lusaka: star)", fontsize=7.5, color=INK2, va="bottom", linespacing=1.2)
        for t in ("Grid", "MG_PV_Hybrid", "SA_PV", "MG_Hydro"):
            s_ = float(r[f"share_{t}"])
            if s_ > 0:
                ax.add_patch(plt.Rectangle((left, yb), s_, 0.1, fc=TECHCOL[t], ec="white", lw=0.5))
                if s_ >= 0.12:
                    ax.text(left + s_ / 2, yb + 0.05, f"{100 * s_:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if t != "SA_PV" else INK)
                left += s_

    hd = [Line2D([], [], ls="", marker="D" if t == "MG_Hydro" else "o", ms=5, mfc=TECHCOL[t], mec="none", label=TECHNAME[t]) for t in ("Grid", "MG_PV_Hybrid", "SA_PV", "MG_Hydro")
          if (cp[f"share_{t}"] > 0).any()]                                  # only technologies present in the four units
    hd += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.1, label="Technology-heterogeneity flag (open marker)"),
           Line2D([], [], color=INK2, lw=0.8, alpha=0.75, label="Graph link within the unit (adjacency, not a network)"),
           Line2D([], [], ls="", marker="o", ms=3, mfc=LIGHT, mec="none", label="Other settlement clusters")]
    fig = plt.figure(figsize=(W2C, 205 * MM)); outer = fig.add_gridspec(3, 2, top=0.965, bottom=0.02, left=0.01, right=0.99, wspace=0.06, hspace=0.17)
    for i in range(len(ex)):
        cell = outer[i // 2, i % 2].subgridspec(1, 2, width_ratios=[1.0, 0.8], wspace=0.06)
        ax = fig.add_subplot(cell[0, 0]); case_map(ax, i); panel(ax, "abcd"[i], ROLE[ex.role[i]])
        pr = fig.add_subplot(cell[0, 1]); profile(pr, i); li = pr.inset_axes([0.42, -0.05, 0.58, 0.31]); locator(li, i)
    xi = int(np.flatnonzero(ex.role.to_numpy() == "spatially_economically_extreme")[0]); r_ = cp.iloc[xi]
    idx = sel_idx[xi]; hold = np.isin(P["redcap"], np.unique(P["redcap"][idx])); n_extra = int(hold.sum() - len(idx))
    cell = outer[2, 1].subgridspec(1, 2, width_ratios=[1.0, 0.8], wspace=0.06)
    ax = fig.add_subplot(cell[0, 0]); case_map(ax, xi, "redcap"); panel(ax, "e", f"REDCAP units holding the clusters of ({'abcd'[xi]})")
    nt = fig.add_subplot(cell[0, 1]); nt.axis("off")
    nt.text(0.0, 0.93, f"The {r_.n_clusters:,} clusters of ({'abcd'[xi]}) lie in\n{r_.redcap_units_holding} REDCAP units, one grey\nper unit, joined by its graph links.\n\n"
            f"These REDCAP units also hold\n{n_extra:,} clusters outside the VGAE\nunit: the partitions are not\nnested, so unit counts are not\na count-matched comparison.",
            fontsize=7.5, va="top", color=INK, linespacing=1.3)
    lg = fig.add_subplot(outer[2, 0]); lg.axis("off")
    lg.legend(handles=hd + [Line2D([], [], ls="", marker="o", ms=4.5, mfc="#77766f", mec="none", label="REDCAP units in (e), one grey per unit")],
              loc="center left", fontsize=7.5, ncol=1, title="Maps (a-e)", title_fontsize=8, alignment="left", labelspacing=0.7)
    het, xtr = (ex.set_index("role").loc[r] for r in ("technology_heterogeneous", "spatially_economically_extreme"))
    assert het.n_flags == 0 and xtr.n_flags == 0 and max(het.dominant_share, xtr.dominant_share) < 0.60
    B.save(fig, "F7_illustrative_units",
           "Four connected planning units of the representative VGAE run (K = 8), chosen by a rule fixed before the comparison was run; illustrative, not a "
           "representative sample. Roles: typical (closest to the median on size, population, LCOE spread and extent); highest newly electrified "
           "population (the most populous unit, also marked in Fig. 7a); lowest dominant-technology share; and spatially or economically extreme (largest "
           "extent and LCOE spread). Maps: the unit's "
           "settlement clusters in their GEP technology colour, joined by the graph links between them (geographic adjacency, not an electricity network); "
           "open markers: technology-heterogeneity flags (as in Fig. 5d, e); grey: other clusters in the square view; each map has a scale bar and north arrow, and the inset "
           "locates the view in Zambia (province boundaries; Lusaka: star; a dot marks a view too small to show as a square). Profiles: newly electrified "
           "population, population-weighted mean and standard deviation of cluster LCOE, extent (bounding-box diagonal), flags (which need one technology "
           "to hold at least 60% of the unit's population, so the two units without such a technology have none), technology shares of the unit's newly electrified population "
           "and the number of REDCAP and SKATER units (483 each nationally) holding the same clusters; the partitions are not nested and the VGAE run has 440 "
           "units, so these counts are not a count-matched comparison. (e) The REDCAP units that hold the clusters of the extreme unit (d), one grey per unit "
           "with its graph links, showing how the non-nested partitions divide the same clusters. Units are diagnostic regions, not project or service areas. "
           "Province boundaries: geoBoundaries (CC BY 4.0). Projection: Africa Albers equal-area.",
           [RES / "F7_examples.csv", RES / "F7_window_nodes.csv", RUN / "jobs" / MEDOID / "partitions.parquet", O / "data" / "fq2_nodes.parquet",
            O / "graph" / "primary_union8.parquet", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson"))] + [RUN / "jobs" / j / "partitions.parquet" for j in U483.values()],
           {"examples": ex, "selected_unit_technology": pd.DataFrame([{"example": i, "role": ex.role[i], **{f"clusters_{t}": int((tech[sel_idx[i]] == t).sum()) for t in TECHNAME}}
                                                                        for i in range(len(ex))]), "case_profiles": cp},
           examples=int(len(ex)), weighting="newly electrified population (profiles); counts (maps)", units="km; USD/kWh; people", layout_variant=variant)


ROLE5 = {"typical": "Typical unit", "high_population": "Most populous unit", "technology_heterogeneous": "Lowest-dominance unit",
         "spatially_economically_extreme": "Spatially or economically extreme unit"}        # concise panel titles


def box_crossings(S, x0, y0, x1, y1):
    """Number of segments S (n, 2, 2) that cross or lie in the box [x0, x1] x [y0, y1] (Liang-Barsky)."""
    if len(S) == 0:
        return 0
    a, b = S[:, 0], S[:, 1]; d = b - a; t0 = np.zeros(len(S)); t1 = np.ones(len(S)); ok = np.ones(len(S), bool)
    for p_, q_ in ((-d[:, 0], a[:, 0] - x0), (d[:, 0], x1 - a[:, 0]), (-d[:, 1], a[:, 1] - y0), (d[:, 1], y1 - a[:, 1])):
        z_ = p_ == 0; ok &= ~(z_ & (q_ < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r_ = np.where(z_, np.nan, q_ / np.where(z_, 1, p_))
        t0 = np.where((p_ < 0) & ~z_, np.maximum(t0, r_), t0); t1 = np.where((p_ > 0) & ~z_, np.minimum(t1, r_), t1)
    return int((ok & (t0 <= t1)).sum())


def boundary_segments(gdf):
    """Line segments of all polygon boundaries of a GeoDataFrame (projected km), for label placement."""
    out = []
    for g in gdf.boundary.explode(index_parts=False):
        c = np.asarray(g.coords); out.append(np.stack([c[:-1], c[1:]], axis=1))
    return np.concatenate(out)


def text_mm(s, fs=8, bold=False):
    """Ink width and height (mm) of a string: font outline extents, independent of the renderer."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    e = TextPath((0, 0), s, size=fs, prop=FontProperties(family=plt.rcParams["font.family"], weight="bold" if bold else "normal")).get_extents()
    return e.width * 25.4 / 72, e.height * 25.4 / 72


def f7(B, act, part, adm1=None, variant="R5", places=None):
    """Fig 8: the same four rule-selected units and the REDCAP comparison.
    Row 1: maps (a-c); row 2: map (d) beside the REDCAP map (e) at the same extent, (e) set apart by a tinted background and a dashed frame, and
    one shared legend above one shared locator (all case views lettered); bottom: one aligned profile table (one row per unit; values exactly as in
    case profiles of f7_cases) with compact technology-composition bars. Maps keep the technology colours, review candidate nodes as open
    markers, graph links, scale bars and north arrows. Explanatory text (the former profile lines and the note beside e) moves to the caption.
    The earlier layout is f7_round4 (kept for provenance).
    Marker diameter follows the median spacing of the unit's clusters (1.1-2.3 mm; it was 4-10 times the
    spacing, so markers piled into blobs); scale bar and north arrow go to the corners holding the fewest clusters; the locator is smaller so
    the legend clears it in the PDF (the old check measured text on the screen canvas, whose metrics differ from the PDF's); locator letters
    are placed where they cross no boundary. Layout is checked on the PDF itself (figure_layout_audit, strict for this figure)."""
    ex, cp, sel_idx, P = f7_cases(act, part); x, y = proj(act.lon_deg, act.lat_deg); ei, ej = graph_edges(act)
    u = part(MEDOID)["unit_K8_d0"].to_numpy(); fl = I.flags_of(u, act, I.shares(u, act)); flag = fl.flag.to_numpy(); tech = act.fe_technology.to_numpy()
    FW, GP = 188.4, 3.5; CW = (FW - 2 * GP) / 3                              # mm: content width (+ crop margins = 190 mm), gap, map side (= column width)
    cx = [i * (CW + GP) for i in range(3)]; assert abs(cx[2] + CW - FW) < 1e-9
    T1, T2 = 5.6, 76.0; TB = T2 + CW + 4.0; H = TB + 31.5                    # mm from the top: map rows, profile table, total height
    fig = plt.figure(figsize=(FW * MM, H * MM)); r_ = fig.canvas.get_renderer()
    X = lambda v: v / FW
    Y = lambda v: 1 - v / H
    box_ = lambda x0, top, w_, h_: [X(x0), Y(top + h_), w_ / FW, h_ / H]
    SC = (CW / 52.0) ** 2                                                    # marker areas follow the map area (reference map width about 52 mm)

    def view(i):
        idx = sel_idx[i]; x0, x1, y0, y1 = x[idx].min(), x[idx].max(), y[idx].min(), y[idx].max(); side = 1.12 * max(x1 - x0, y1 - y0)
        return (x0 + x1) / 2, (y0 + y1) / 2, side

    def case_map(ax, i, kind="vgae"):
        idx = sel_idx[i]; mx, my, side = view(i); inv = (np.abs(x - mx) <= side / 2) & (np.abs(y - my) <= side / 2)
        sel = np.zeros(len(act), bool); sel[idx] = True; n = len(idx); lw = 0.9 if n < 50 else 0.5
        nn_mm = float(np.median(cKDTree(np.c_[x[idx], y[idx]]).query(np.c_[x[idx], y[idx]], k=2)[0][:, 1])) * CW / side
        d_mm = float(np.clip(nn_mm, 1.1, 2.3)); s_sel = (d_mm * 72 / 25.4) ** 2; s_open = (max(1.35 * d_mm, 1.6) * 72 / 25.4) ** 2
        DMM[(i, kind)] = {"median_neighbour_spacing_mm": round(nn_mm, 3), "marker_diameter_mm": round(d_mm, 2)}
        if kind == "vgae":
            ax.scatter(x[inv & ~sel], y[inv & ~sel], s=1.6 * SC, c=LIGHT, lw=0, rasterized=True, zorder=1)
            m = sel[ei] & sel[ej]; draw_links(ax, x, y, ei[m], ej[m], INK2, lw=lw, z=2, alpha=0.75)
            for t in ("Grid", "SA_PV", "MG_PV_Hybrid"):                    # review candidate nodes: open markers (white fill, rim in the technology colour)
                q = sel & (tech == t) & ~flag; ax.scatter(x[q], y[q], s=s_sel, c=TECHCOL[t], edgecolors="white", linewidths=0.3, zorder=3, rasterized=True)
                q = sel & (tech == t) & flag; ax.scatter(x[q], y[q], s=s_open, facecolors="white", edgecolors=TECHCOL[t], linewidths=0.9, zorder=4, rasterized=True)
            q = sel & (tech == "MG_Hydro"); ax.scatter(x[q], y[q], s=s_sel * 2.2, marker="D", c=np.where(flag[q], "white", TECHCOL["MG_Hydro"]).tolist(),
                                                       edgecolors=np.where(flag[q], TECHCOL["MG_Hydro"], "white").tolist(), linewidths=0.4, zorder=3.5)
            frame(ax, AXIS, 0.6)
        else:                                                                # REDCAP comparison: tinted, dashed frame, one grey per REDCAP unit
            cu = P[kind]; hold = np.isin(cu, np.unique(cu[idx])); hit = inv & hold
            ax.set_facecolor("#f4f3ef")
            ax.scatter(x[inv & ~hold], y[inv & ~hold], s=1.6 * SC, c=LIGHT, lw=0, rasterized=True, zorder=1)
            m = (cu[ei] == cu[ej]) & hold[ei] & (inv[ei] | inv[ej]); nbr = hold[ei] & hold[ej] & inv[ei] & inv[ej] & (cu[ei] != cu[ej])
            gsh = greedy_greys(pd.Series(cu[hit]).value_counts().to_dict(), list(zip(cu[ei[nbr]].tolist(), cu[ej[nbr]].tolist())))
            gcol = {k_: ("#1f1f1d", "#77766f", "#b0afa8")[s_] for k_, s_ in gsh.items()}
            draw_links(ax, x, y, ei[m], ej[m], [gcol[int(cu[q])] for q in ei[m]], lw=lw * 0.9, z=2)
            ax.scatter(x[hit], y[hit], s=s_sel, c=[gcol[int(v)] for v in cu[hit]], edgecolors="white", linewidths=0.25, zorder=3, rasterized=True)
            frame(ax, INK2, 0.8)
            for sp_ in ax.spines.values():
                sp_.set_linestyle((0, (3, 2)))
        ax.set_xlim(mx - side / 2, mx + side / 2); ax.set_ylim(my - side / 2, my + side / 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        km = max(k for k in (1, 2, 5, 10, 20, 25, 50, 100) if k <= 0.3 * side)
        # scale bar and north arrow in the corners holding the fewest clusters (they sat on clusters in b-d); defaults first on ties
        fx, fy = (x[inv] - (mx - side / 2)) / side, (y[inv] - (my - side / 2)) / side; m_ = 1.2 / CW      # axes fraction per mm; margin 1.2 mm
        cnt = lambda b_: int(((fx > b_[0] - m_) & (fx < b_[2] + m_) & (fy > b_[1] - m_) & (fy < b_[3] + m_)).sum())  # noqa: E731
        hw = max(km / side, text_mm(f"{km} km", 7.5)[0] / CW) / 2
        sbs = [(x0_, 0.05, (x0_ + km / side / 2 - hw, 0.035, x0_ + km / side / 2 + hw, 0.05 + 4.6 / CW)) for x0_ in (0.05, 0.95 - km / side)]
        sbs += [(0.05, 0.86, (0.05 + km / side / 2 - hw, 0.845, 0.05 + km / side / 2 + hw, 0.86 + 4.6 / CW))]
        sb = min(sbs, key=lambda c_: cnt(c_[2]))
        nas = [((tx_, ty_), (tx_ - 1.6 / CW, ty_ - 6.0 / CW, tx_ + 1.6 / CW, ty_ + 0.3 / CW)) for tx_, ty_ in ((0.94, 0.965), (0.06, 0.965), (0.94, 0.30))]
        nas = [c_ for c_ in nas if not (c_[1][0] < sb[2][2] and c_[1][2] > sb[2][0] and c_[1][1] < sb[2][3] and c_[1][3] > sb[2][1])]
        na = min(nas, key=lambda c_: cnt(c_[1]))
        scalebar(ax, km=km, loc=sb[:2], lw=2.0, fs=7.5, zorder=9); north(ax, loc=na[0], offset_pt=10, bg=True)
        FURN[(i, kind)] = {"scale_bar": [round(v, 3) for v in sb[:2]], "clusters_under_scale_bar": cnt(sb[2]), "north_arrow": list(na[0]),
                           "clusters_under_north_arrow": cnt(na[1])}

    axs = []; DMM, FURN = {}, {}
    for i in range(4):                                                       # (a-c) in row 1, (d) at the start of row 2
        ax = fig.add_axes(box_(cx[i % 3], T1 if i < 3 else T2, CW, CW)); case_map(ax, i); panel(ax, "abcd"[i], ROLE5[ex.role[i]]); axs.append(ax)
    xi = int(np.flatnonzero(ex.role.to_numpy() == "spatially_economically_extreme")[0]); assert xi == 3, xi        # (e) sits beside the extreme unit
    r_x = cp.iloc[xi]; idx = sel_idx[xi]; hold = np.isin(P["redcap"], np.unique(P["redcap"][idx])); n_extra = int(hold.sum() - len(idx))
    assert n_extra == int((hold & ~np.isin(np.arange(len(act)), idx)).sum()) >= 0 and len(np.unique(P["redcap"][idx])) == r_x.redcap_units_holding
    ae = fig.add_axes(box_(cx[1], T2, CW, CW)); case_map(ae, xi, "redcap"); panel(ae, "e", f"REDCAP units holding the clusters of ({'abcd'[xi]})"); axs.append(ae)
    # one shared legend (top of column 3, row 2) and one shared locator below it
    hd = [Line2D([], [], ls="", marker="D" if t == "MG_Hydro" else "o", ms=5, mfc=TECHCOL[t], mec="none", label=TECHNAME[t]) for t in ("Grid", "MG_PV_Hybrid", "SA_PV", "MG_Hydro")
          if (cp[f"share_{t}"] > 0).any()]                                  # only technologies present in the four units
    hd += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.1, label="Review candidate node (open marker)"),
           Line2D([], [], color=INK2, lw=0.8, alpha=0.75, label="Graph link within a unit\n(adjacency, not an electricity network)"),
           Line2D([], [], ls="", marker="o", ms=3, mfc=LIGHT, mec="none", label="Other settlement clusters"),
           Line2D([], [], ls="", marker="o", ms=4.5, mfc="#77766f", mec="none", label="REDCAP units in (e): greys separate\nneighbouring units")]
    lgx = fig.add_axes(box_(cx[2], T2 - 4.4, CW, 29.0)); lgx.axis("off")
    lg = lgx.legend(handles=hd, loc="upper left", fontsize=7.5, ncol=1, title="Maps (a)–(e)", title_fontsize=8, alignment="left", labelspacing=0.38,
                    handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
    lg.get_title().set_fontweight("bold")
    LH = 28.0; lw_ = LH * (adm1.total_bounds[2] - adm1.total_bounds[0]) / (adm1.total_bounds[3] - adm1.total_bounds[1])   # 32 -> 28 mm
    lc = fig.add_axes(box_(cx[2] + 1.0, T2 + CW - LH, lw_, LH)); adm1.plot(ax=lc, color="#f4f3f0", edgecolor=MUTED, lw=0.3, zorder=1)
    mapaxes(lc); lc.set_xlim(*adm1.total_bounds[[0, 2]]); lc.set_ylim(*adm1.total_bounds[[1, 3]])
    # each letter goes to the first of eight positions around its square (or dot) whose box (ink + 0.5 mm) crosses no province or
    # national boundary and touches no other square, dot, letter, the star, the scale bar or the north arrow (asserted below)
    bx0, by0, bx1, by1 = adm1.total_bounds; kpm = (bx1 - bx0) / lw_; BS = boundary_segments(adm1); taken = []
    RX0, RX1, RY0 = bx0 - 0.8 * kpm, bx0 + (CW - 1.5) * kpm, by0 - 3.8 * kpm        # letters may use the empty column beside the locator and the 4.2 mm above the table
    lp = places[places.NAME == "Lusaka"]; lx, ly = proj(lp.LONGITUDE, lp.LATITUDE); lx, ly = float(np.ravel(lx)[0]), float(np.ravel(ly)[0])
    taken.append((lx - 1.5 * kpm, ly - 1.5 * kpm, lx + 1.5 * kpm, ly + 1.5 * kpm))                                     # star
    taken.append((bx0 + 0.66 * (bx1 - bx0), by0, bx1, by0 + 0.2 * (by1 - by0)))                                         # scale bar
    taken.append((bx0, by0 + 0.70 * (by1 - by0), bx0 + 0.16 * (bx1 - bx0), by1))                                         # north arrow
    shapes = []
    for i in range(4):
        mx, my, side = view(i); pad = max(side / 2, 20); shapes.append((mx, my, pad, side / 2 < 20))
    for mx, my, pad, dot in shapes:
        taken.append((mx - 0.8 * kpm, my - 0.8 * kpm, mx + 0.8 * kpm, my + 0.8 * kpm) if dot else (mx - pad, my - pad, mx + pad, my + pad))
    ovl = lambda a_, b_: a_[0] < b_[2] and a_[2] > b_[0] and a_[1] < b_[3] and a_[3] > b_[1]  # noqa: E731
    LPOS = {}
    for i, (mx, my, pad, dot) in enumerate(shapes):                          # each case view: a square (a dot if under 40 km wide), lettered
        if dot:
            lc.plot(mx, my, ls="", marker="o", ms=2.4, mfc=INK, mec="none", zorder=6); r0 = 0.6 * kpm
        else:
            lc.add_patch(plt.Rectangle((mx - pad, my - pad), 2 * pad, 2 * pad, fill=False, ec=INK, lw=0.9, zorder=5)); r0 = pad
        s_ = "d, e" if i == 3 else "abcd"[i]; tw, th = (v * kpm for v in text_mm(s_, 8, bold=True)); e_ = 0.5 * kpm
        own = taken[3 + i]; best = None
        for gi_, gmm in enumerate((0.9, 2.2, 3.6)):                          # nearest offsets first; beyond 0.9 mm a leader line joins letter and view
            for dxs, dys in ((1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (1, -1), (-1, 1), (-1, -1)):   # E, N, NE, W, S, SE, NW, SW
                g_ = gmm * kpm; cx_ = mx + dxs * (r0 + g_ + tw / 2); cy_ = my + dys * (r0 + g_ + th / 2)
                b_ = (cx_ - tw / 2 - e_, cy_ - th / 2 - e_, cx_ + tw / 2 + e_, cy_ + th / 2 + e_)
                inside = b_[0] >= RX0 and b_[2] <= RX1 and b_[1] >= RY0 and b_[3] <= by1
                if inside and not any(ovl(b_, o_) for o_ in taken) and box_crossings(BS, *b_) == 0:
                    best = (gi_, gmm, dxs, dys, cx_, cy_, b_); break
            if best:
                break
        assert best is not None, ("no clear position for locator letter", s_)
        gi_, gmm, dxs, dys, cx_, cy_, b_ = best; taken.append(b_)
        LPOS[s_] = {"offset_mm": gmm, "direction": [dxs, dys], "leader_line": gi_ > 0}
        if gi_ > 0:                                                          # leader from the view's edge (or dot) to 0.4 mm short of the letter box
            sx_, sy_ = mx + dxs * r0, my + dys * r0; ex_, ey_ = cx_ - dxs * (tw / 2 + 0.4 * kpm), cy_ - dys * (th / 2 + 0.4 * kpm)
            lc.plot([sx_, ex_], [sy_, ey_], color=INK, lw=0.5, zorder=6, solid_capstyle="butt")
        lc.text(cx_, cy_, s_, fontsize=8, fontweight="bold", ha="center", va="center", color=INK, zorder=7,
                path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")])
    lc.plot(lx, ly, ls="", marker="*", ms=6, mfc="white", mec=INK, mew=0.5, zorder=6)          # Lusaka (star; named in the caption)
    scalebar(lc, km=200, loc=(0.70, 0.03), lw=1.0, fs=7.5, zorder=9); north(lc, loc=(0.08, 0.95), offset_pt=8)
    # profile table: one row per unit, columns aligned; values formatted from the case profiles (unchanged statistics)
    tb = fig.add_axes(box_(0, TB, FW, H - TB)); tb.axis("off"); tb.set_xlim(0, FW); tb.set_ylim(H - TB, 0)
    C = [("case", "", 9, "left"), ("label", "Unit label", 25, "left"), ("clusters", "Settlement\nclusters", 15, "center"), ("people", "People newly\nelectrified", 18, "center"),
         ("lcoe", "Mean LCOE (SD)\n(USD/kWh)", 23, "center"), ("extent", "Extent\n(km)", 11, "center"), ("rc", "Review\ncandidate nodes", 21, "center"),
         ("rs", "REDCAP / SKATER\nunits holding them", 25, "center")]
    x0s = np.r_[0, np.cumsum([c_[2] for c_ in C])]; BX0 = x0s[-1] + 1.0; BXW = FW - BX0 - 0.5
    HY, R0, RH = 6.6, 10.4, 4.6                                              # header bottom, first row centre, row pitch (mm)
    for (k_, h_, w_, al), x0 in zip(C, x0s):
        if h_:
            tb.text(x0 + (w_ / 2 if al == "center" else 0.6), HY, h_, fontsize=7.5, color=INK2, ha=al, va="bottom", linespacing=1.05)
    tb.text(BX0, HY, "Technology (share of newly\nelectrified population)", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.05)
    for yy_, lw__ in ((0.2, 0.6), (HY + 0.9, 0.5), (R0 + 3 * RH + 2.6, 0.6)):
        tb.plot([0, FW], [yy_, yy_], color=INK2, lw=lw__, solid_capstyle="butt")
    mark = []
    for i, e in ex.iterrows():
        r = cp.iloc[i]; yc = R0 + i * RH
        small, mixed = int(e.n_clusters) < 30, float(e.dominant_share) < 0.60                 # the two conditions of the screening rule
        assert (int(e.n_flags) == 0) or (not small and not mixed), (i, e.n_flags)              # review candidate nodes need both conditions
        note = "†" if small else "*" if mixed else ""; mark.append(note)
        vals = {"case": f"({'abcd'[i]})", "label": LABNAME[r.planning_label], "clusters": f"{r.n_clusters:,}", "people": f"{r.fe_population:,.0f}",
                "lcoe": f"{r.mean_lcoe:.3f} ({r.lcoe_sd:.3f})", "extent": f"{r.extent_km:,.0f}", "rc": f"{r.n_flags}{note}",
                "rs": f"{r.redcap_units_holding} / {r.skater_units_holding}"}
        for (k_, h_, w_, al), x0 in zip(C, x0s):
            tb.text(x0 + (w_ / 2 if al == "center" else 0.6), yc, vals[k_], fontsize=7.5, color=INK, ha=al, va="center", fontweight="bold" if k_ == "case" else "normal")
        left = 0.0
        for t in ("Grid", "MG_PV_Hybrid", "SA_PV", "MG_Hydro"):
            s_ = float(r[f"share_{t}"])
            if s_ > 0:
                tb.add_patch(plt.Rectangle((BX0 + left * BXW, yc - 1.55), s_ * BXW, 3.1, fc=TECHCOL[t], ec="white", lw=0.5))
                lab_ = tb.text(BX0 + (left + s_ / 2) * BXW, yc, f"{100 * s_:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if t != "SA_PV" else INK)
                if lab_.get_window_extent(r_).width / fig.dpi * 25.4 > s_ * BXW - 0.8:          # print the share only where it fits inside its segment
                    lab_.remove()
                left += s_
    assert mark == ["†", "", "*", "*"], mark                                  # (a) under 30 clusters; (c), (d) no technology at 60%
    tb.text(0.6, R0 + 3 * RH + 3.4, "Review candidate nodes require at least 30 clusters (†: fewer) and a technology holding at least 60% of the "
            "unit's newly electrified population (*: none does).", fontsize=7.5, color=INK2, ha="left", va="top")
    fig.canvas.draw()                                                          # layout checks: titles inside their columns; legend and locator apart
    for i, a_ in enumerate(axs):
        tb_ = a_.title.get_window_extent(r_); c0 = cx[i % 3] if i < 4 else cx[1]
        assert tb_.x1 / fig.dpi * 25.4 <= c0 + CW + 0.3, (a_.title.get_text(), tb_.x1 / fig.dpi * 25.4, c0 + CW)
    # the legend/locator check moved to figure_layout_audit, which measures the PDF itself (this canvas check passed while the
    # PDF legend ran 1.2 mm under the locator: the PDF backend's 72-dpi text metrics make each line about 0.3 mm taller)
    assert all(tb.transData.transform((0, R0 + 3 * RH + 6.6))[1] > 0 for _ in [0]), "table runs off the figure"
    assert all(t_.get_fontsize() >= 7.0 for t_ in fig.findobj(matplotlib.text.Text) if t_.get_text().strip())
    het, xtr = (ex.set_index("role").loc[r] for r in ("technology_heterogeneous", "spatially_economically_extreme"))
    assert het.n_flags == 0 and xtr.n_flags == 0 and max(het.dominant_share, xtr.dominant_share) < 0.60
    B.save(fig, "F7_illustrative_units",
           "Four connected planning units of the representative VGAE run (K = 8), chosen by a rule fixed before the comparison was run; illustrative, not a "
           "representative sample. (a) Typical unit (closest to the median on size, population, LCOE spread and extent): a relatively compact unit. "
           "(b) Most populous unit (highest newly electrified population; also marked in Fig. 7a): geographic traceability and minority technology "
           f"assignments ({int(cp.n_flags[1])} review candidate nodes). (c) Lowest-dominance unit (lowest dominant-technology share): technology heterogeneity "
           "and the limits of screening; no technology holds 60% of its newly electrified population, so it has no review candidate nodes. (d) Spatially "
           "or economically extreme unit (largest extent and LCOE spread): large geographic extent and concealed cost variation. (e) The "
           f"{int(r_x.redcap_units_holding)} REDCAP units (483 nationally) that hold the {int(r_x.n_clusters):,} clusters of (d), at the same extent, "
           f"in greys that separate neighbouring units, with their graph links; these units also hold {n_extra:,} clusters outside the VGAE unit: the partitions are not nested, "
           "and the VGAE run has 440 units, so unit counts are not a count-matched comparison. Maps (a-d): the unit's settlement clusters in their GEP "
           "technology colour, joined by the graph links between them (geographic adjacency, not an electricity network); open markers: review "
           "candidate nodes (settlement clusters whose modelled technology differs from the dominant technology of their connected planning unit, in "
           "units with at least 30 clusters and a dominant technology holding at least 60% of the newly electrified population; as in Fig. 5d, e); "
           "light grey: other clusters in the square view; each map has a scale bar and north arrow. Locator: the views in Zambia (province "
           "boundaries; Lusaka: star; a dot marks a view too small to show as a square). Table: unit label, settlement clusters, newly electrified "
           "population, population-weighted mean and standard deviation of cluster LCOE, extent (bounding-box diagonal), review candidate nodes, the "
           "number of REDCAP and SKATER units (483 each nationally) holding the same clusters, and technology shares of the unit's newly electrified "
           "population (shares printed where they fit). Units are diagnostic regions, not project or service areas. Province boundaries: geoBoundaries "
           "(CC BY 4.0). Projection: Africa Albers equal-area.",
           [RES / "F7_examples.csv", RES / "F7_window_nodes.csv", RUN / "jobs" / MEDOID / "partitions.parquet", O / "data" / "fq2_nodes.parquet",
            O / "graph" / "primary_union8.parquet", next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson"))] + [RUN / "jobs" / j / "partitions.parquet" for j in U483.values()],
           {"examples": ex, "selected_unit_technology": pd.DataFrame([{"example": i, "role": ex.role[i], **{f"clusters_{t}": int((tech[sel_idx[i]] == t).sum()) for t in TECHNAME}}
                                                                        for i in range(len(ex))]), "case_profiles": cp},
           examples=int(len(ex)), weighting="newly electrified population (profiles); counts (maps)", units="km; USD/kWh; people", layout_variant=variant,
           redcap_comparison={"redcap_units_holding_extreme_unit": int(r_x.redcap_units_holding), "clusters_of_extreme_unit": int(r_x.n_clusters),
                              "other_clusters_in_those_redcap_units": n_extra},
           review_candidate_markers={"dagger": "fewer than 30 clusters", "asterisk": "no technology holds 60%"},
           markers={"abcde"[k_[0] if k_[1] == "vgae" else 4]: v for k_, v in DMM.items()},
           furniture={"abcde"[k_[0] if k_[1] == "vgae" else 4]: v for k_, v in FURN.items()}, locator_letters=LPOS)


# ------------------------------------------------------------------------------------------------------------ graphical abstract
def top_unit(act, part):
    """The most populous connected planning unit of the representative run (by newly electrified population): its unit index, members, population,
    mean LCOE and its step on the access-cost curve. It must be the 'highest newly electrified population' case of Fig 8 (F7_examples.csv, unchanged)."""
    w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float); u, sh, lab, fl = diag(partitions(part)["vgae_medoid"], act)
    fe = np.bincount(u, w); mean = np.bincount(u, w * l) / fe; o = np.argsort(mean, kind="stable"); cum = np.r_[0, np.cumsum(fe[o])]
    t = int(np.argmax(fe)); assert (fe == fe[t]).sum() == 1; r = int(np.flatnonzero(o == t)[0])
    e = pd.read_csv(RES / "F7_examples.csv").set_index("role").loc["high_population"]
    assert int(e.n_clusters) == int((u == t).sum()) and abs(float(e.fe_population) - fe[t]) < 1e-6 * fe[t] and abs(float(e.mean_lcoe) - mean[t]) < 1e-12
    return {"unit": t, "members": np.flatnonzero(u == t), "clusters": int((u == t).sum()), "fe_population": float(fe[t]), "mean_lcoe": float(mean[t]),
            "label": str(lab[t]), "curve_rank": r + 1, "cum_start": float(cum[r]), "cum_end": float(cum[r + 1])}


def ga_round4(B, act, adm1, part, places):   # earlier layout (render 20261126T105330Z); superseded by ga, kept for provenance (needs GA_MM_ROUND4)
    """Graphical abstract: four stages headed 'Settlement clusters', 'National tranches', 'Connected
    planning units' and 'Access-cost curves', drawn from the validated outputs of the representative run; the unit map is the square view around
    the most populous unit of the run (the unit of Fig 8b), highlighted there and on the access-cost curve. 
    drawn natively at 130 mm wide (the width at which the journal judges it), with every letter at least 7 pt at that width, the shortened
    stage descriptions, and the keys below the panels; same four stages, headline, colours and highlighted unit."""
    x, y = proj(act.lon_deg, act.lat_deg); ei, ej = graph_edges(act); tech = act.fe_technology.to_numpy()
    w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    u, sh, lab, fl = diag(partitions(part)["vgae_medoid"], act); T = top_unit(act, part); sel = u == T["unit"]
    mx_, my_ = (x[sel].min() + x[sel].max()) / 2, (y[sel].min() + y[sel].max()) / 2
    side = float(np.ceil(1.25 * max(np.ptp(x[sel]), np.ptp(y[sel])) / 10) * 10)          # square view, unit plus a margin (km)
    inw = (np.abs(x - mx_) <= side / 2) & (np.abs(y - my_) <= side / 2); sh_idx, n_units, n_conf, _ = membership_shades(u, lab, inw, ei, ej)
    r8, st8 = tranche_stats(part(MEDOID)["label_K8_d0"].to_numpy(), act, ei, ej); o_ = np.random.default_rng(0).permutation(len(act))
    fe = np.bincount(u, w); mean = np.bincount(u, w * l) / fe; o = np.argsort(mean, kind="stable"); cum = np.r_[0, np.cumsum(fe[o])] / 1e6
    GW, GH = GA_MM_ROUND4
    fig = plt.figure(figsize=(GW * MM, GH * MM)); r_ = fig.canvas.get_renderer()
    X = lambda mm: mm / GW                                                   # figure fractions from mm (x from the left, y from the top)
    Y = lambda mm: 1 - mm / GH
    FS_H, FS_T, FS_D, FS_A = 8.5, 7.5, 7.5, 7.2                               # headings, ordinary text, descriptions, annotations (pt at 130 mm)
    # headline: the reduction, in large type (sizes shrink together only if the line would not fit the width)
    pieces = [(f"{len(act):,}", 12.5, "bold", INK), (" settlement clusters ", 9.5, "bold", INK2), ("→", 12.5, "bold", INK), (f" {len(sh)}", 12.5, "bold", INK),
              (" connected planning units", 9.5, "bold", INK2), (" (representative run)", 7.5, "normal", INK2)]
    arts = [fig.text(0, Y(5.9), s_, fontsize=fs_, fontweight=fw_, color=c_, va="baseline") for s_, fs_, fw_, c_ in pieces]
    wid = [a_.get_window_extent(r_).width / fig.bbox.width for a_ in arts]; f_ = min(1.0, 0.985 / sum(wid))
    assert f_ >= 0.93, f_                                                     # the smallest headline piece stays at least 7 pt
    for a_, (s_, fs_, fw_, c_) in zip(arts, pieces):
        a_.set_fontsize(fs_ * f_)
    wid = [a_.get_window_extent(r_).width / fig.bbox.width for a_ in arts]; x_ = 0.5 - sum(wid) / 2
    for a_, w_ in zip(arts, wid):
        a_.set_x(x_); x_ += w_
    cw, gap = 29.75, 3.0; xs = [1.0 + i * (cw + gap) for i in range(4)]        # four columns (mm)
    heads = [("Settlement\nclusters", "Modelled technology,\ncost and newly\nelectrified population"),
             ("National\ntranches", "Neighbourhood-\ninformed grouping\ninto eight tranches"),
             ("Connected\nplanning units", "Connected components\nof each tranche on the\ngeographic graph"),
             ("Access-cost\ncurves", "Each step represents\none traceable\nplanning unit")]
    cols_txt = []
    for i, (x0, (hd_, sub)) in enumerate(zip(xs, heads)):
        fig.text(X(x0 + 1.7), Y(12.3), str(i + 1), fontsize=FS_H, fontweight="bold", color="white", ha="center", va="center",
                 bbox=dict(boxstyle="circle,pad=0.2", fc=INK2, ec="none"))
        cols_txt.append((i, fig.text(X(x0 + 4.2), Y(12.3), hd_, fontsize=FS_H, fontweight="bold", color=INK, va="center", linespacing=1.05)))
        cols_txt.append((i, fig.text(X(x0 + 0.2), Y(16.5), sub, fontsize=FS_D, color=INK2, va="top", linespacing=1.12)))
    MT, MB = 26.6, 50.4                                                       # map row (mm from the top)
    for x0 in xs[1:]:                                                          # arrows between the stages
        yc = (MT + MB) / 2
        fig.patches.append(plt.Polygon([[X(x0 - 2.4), Y(yc - 2.0)], [X(x0 - 0.6), Y(yc)], [X(x0 - 2.4), Y(yc + 2.0)]], closed=True, transform=fig.transFigure,
                                       fc=INK2, ec="none"))
    box_ = lambda x0, top, wmm, hmm: [X(x0), Y(top + hmm), wmm / GW, hmm / GH]
    a1 = fig.add_axes(box_(xs[0], MT, cw, MB - MT)); adm1.plot(ax=a1, color="#f4f3f0", edgecolor=AXIS, lw=0.25, zorder=0)
    a1.scatter(x[o_], y[o_], s=0.22, c=INK2, lw=0, rasterized=True, zorder=2); mapaxes(a1); a1.set_anchor("N")
    a2 = fig.add_axes(box_(xs[1], MT, cw, MB - MT)); adm1.plot(ax=a2, color="#f4f3f0", edgecolor=AXIS, lw=0.25, zorder=0)
    a2.scatter(x[o_], y[o_], s=0.55, c=[TR8[v - 1] for v in r8[o_]], lw=0, rasterized=True, zorder=2); mapaxes(a2); a2.set_anchor("N")
    a2.add_patch(plt.Rectangle((mx_ - side / 2, my_ - side / 2), side, side, fill=False, ec=INK, lw=0.9, zorder=5))
    a2.text(mx_, my_ - side / 2 - 25, "view in 3", ha="center", va="top", fontsize=FS_A, color=INK, zorder=6)
    a3 = fig.add_axes(box_(xs[2] + (cw - (MB - MT)) / 2, MT, MB - MT, MB - MT)); a3.set_anchor("N")
    m = (u[ei] == u[ej]) & (inw[ei] | inw[ej]); hi = sel[ei] & m; lo_ = m & ~hi
    draw_links(a3, x, y, ei[lo_], ej[lo_], [SHADES4[lab[u[q]]][sh_idx[int(u[q])]] for q in ei[lo_]], lw=0.35, alpha=0.55)
    draw_links(a3, x, y, ei[hi], ej[hi], INK, lw=0.4, z=4)
    q = inw & ~sel; a3.scatter(x[q], y[q], s=2.0, c=[SHADES4[lab[v]][sh_idx[int(v)]] for v in u[q]], edgecolors="white", linewidths=0.12, alpha=0.6, zorder=3,
                               rasterized=True)
    a3.scatter(x[sel], y[sel], s=3.2, c=LABCOL[T["label"]], edgecolors=INK, linewidths=0.3, zorder=5, rasterized=True)
    a3.set_xlim(mx_ - side / 2, mx_ + side / 2); a3.set_ylim(my_ - side / 2, my_ + side / 2); a3.set_aspect("equal"); a3.set_xticks([]); a3.set_yticks([])
    a3.grid(False); frame(a3, INK2, 0.6); scalebar(a3, km=50, loc=(0.05, 0.05), lw=1.2, fs=FS_A, zorder=9)
    a3.text(0.97, 0.03, "one shade =\none unit", transform=a3.transAxes, ha="right", va="bottom", fontsize=FS_A, color=INK2, zorder=10, linespacing=1.05,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.3))
    k_ = int(np.argmin(np.hypot(x[sel] - np.median(x[sel]), y[sel] - np.median(y[sel]))))     # the member nearest the unit's median location
    a3.annotate(f"most populous unit\n{T['clusters']} clusters\n{T['fe_population']:,.0f} people", (float(x[sel][k_]), float(y[sel][k_])), xytext=(0.025, 0.975),
                textcoords="axes fraction", ha="left", va="top", fontsize=FS_A, color=INK, zorder=10, linespacing=1.05,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3), arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=1))
    a4 = fig.add_axes(box_(xs[3] + 8.6, MT + 1.7, cw - 8.9, 13.1))
    a4.add_collection(LineCollection([[(cum[i], mean[o][i]), (cum[i + 1], mean[o][i])] for i in range(len(o))], colors=[LABCOL[v] for v in lab[o]], lw=2.6))
    s0, s1_ = T["cum_start"] / 1e6, T["cum_end"] / 1e6
    a4.add_patch(plt.Rectangle((s0, T["mean_lcoe"] - 0.012), s1_ - s0, 0.024, fill=False, ec=INK, lw=0.8, zorder=5))
    a4.annotate("most populous\nunit (in 3)", (s0 + (s1_ - s0) / 2, T["mean_lcoe"] + 0.012), xytext=(0.03, 0.97), textcoords="axes fraction", fontsize=FS_A,
                color=INK, ha="left", va="top", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=0), zorder=6)
    a4.set_xlim(0, cum[-1] * 1.02); a4.set_ylim(0, 0.35); a4.yaxis.set_major_locator(FixedLocator([0, 0.1, 0.2, 0.3]))
    a4.xaxis.set_major_locator(FixedLocator([0, 2, 4])); a4.tick_params(labelsize=FS_T, length=2, pad=1.5)
    a4.set_xlabel("Cumulative newly\nelectrified (million)", fontsize=FS_T, labelpad=1.5, linespacing=1.05, ha="right", x=1.0)
    a4.set_ylabel("LCOE (USD/kWh)", fontsize=FS_A, labelpad=1.5)
    # keys below the panels: tranche rank (2) and unit label (3, 4)
    fig.text(X(xs[1] + 0.2), Y(MB + 2.0), "Tranche rank by mean\nLCOE (1 = lowest)", fontsize=FS_T, color=INK, va="top", linespacing=1.12)
    ks = fig.add_axes(box_(xs[1] + 0.4, MB + 9.2, cw - 2.0, 3.4)); ks.imshow(np.arange(8)[None, :], cmap=ListedColormap(TR8), aspect="auto", vmin=-0.5, vmax=7.5)
    for i in range(8):
        ks.text(i, 0, str(i + 1), ha="center", va="center", fontsize=FS_A, fontweight="bold", color="white" if i >= 2 else INK)
    ks.set_xticks([]); ks.set_yticks([]); ks.grid(False)
    for sp_ in ks.spines.values():
        sp_.set_visible(False)
    shown = [L for L in LABORD if (lab == L).any()]                       # every label held by a unit on the curve (all 440 units are drawn)
    names = {L: LABNAME[L].replace("solar-favourable", "solar-\nfavourable") for L in shown}
    order_ = [L for L in ("grid_favourable", "offgrid_solar_favourable", "mini_grid_candidate", "mixed_transition") if L in shown]   # rows read in label order
    fig.legend(handles=[Line2D([], [], color=LABCOL[L], lw=3.0, label=names[L]) for L in order_], loc="upper left", bbox_to_anchor=(X(xs[2] + 0.2), Y(MB + 2.0)),
               ncol=2, fontsize=FS_T, handlelength=1.0, handletextpad=0.4, borderaxespad=0.0, borderpad=0.0, labelspacing=0.25, columnspacing=1.2,
               title="Unit label (3, 4)", title_fontsize=FS_T, alignment="left")
    fig.canvas.draw()                                                          # layout check: stage texts stay inside their columns
    for i, t_ in cols_txt:
        bb = t_.get_window_extent(r_); x1_mm = bb.x1 / fig.bbox.width * GW
        assert x1_mm <= xs[i] + cw + 0.6, (t_.get_text(), x1_mm, xs[i] + cw)
    steps = pd.DataFrame({"unit_rank": np.arange(1, len(o) + 1), "fe_population": fe[o], "unit_mean_lcoe": mean[o], "label": lab[o]})
    assert np.isclose(steps.fe_population.iloc[T["curve_rank"] - 1], T["fe_population"]) and np.isclose(steps.unit_mean_lcoe.iloc[T["curve_rank"] - 1], T["mean_lcoe"])
    hl = pd.DataFrame([{k: v for k, v in T.items() if k != "members"} | {"view_side_km": side, "view_centre_x_km": mx_, "view_centre_y_km": my_,
                                                                         "units_in_view": n_units, "clusters_in_view": int(inw.sum())}])
    lab_view = sorted({str(v) for v in lab[np.unique(u[inw])]}); tech_hydro_plotted = False
    B.save(fig, "GA_graphical_abstract",
           f"Graphical abstract: {len(act):,} settlement clusters become {len(sh)} connected planning units in the representative run (the run most "
           "similar to the other 29 training runs). (1) The settlement clusters in the analysis, each with a GEP technology, LCOE and newly electrified "
           "population. (2) The eight national tranches of the VGAE run, coloured by rank of population-weighted mean LCOE. (3) The "
           f"{side:.0f} km square around the run's most populous connected planning unit ({T['clusters']} clusters, {T['fe_population']:,.0f} people; "
           "Fig. 8b), outlined in black with its graph links; other units in one shade of their label colour each, joined by links of the geographic "
           "nearest-neighbour graph (adjacency, not an electricity network). (4) The access-cost curve of all units, each step coloured by the unit's "
           "descriptive label; the box marks the most populous unit. All panels drawn from the analysed outputs.",
           [O / "data" / "fq2_nodes.parquet", O / "graph" / "primary_union8.parquet", RUN / "jobs" / MEDOID / "partitions.parquet", RES / "F7_examples.csv",
            next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")), next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))],
           {"technology_counts": pd.Series(tech).value_counts().rename_axis("fe_technology").reset_index(name="clusters"), "label_steps": steps,
            "tranche_stats": st8, "highlight_unit": hl}, print_mm=float(GW), weighting="newly electrified population (curve, tranche ranks)",
           units="USD/kWh; million people", size_px=[0, 0], labels_on_curve=shown, labels_in_unit_view=lab_view,
           technology_colours_plotted=tech_hydro_plotted, unit_view={"side_km": side, "same_label_neighbour_pairs_sharing_a_shade": n_conf},
           native_size_mm=[GW, GH])


GA_MM_ROUND4 = (130.0, 64.0)


def ga(B, act, adm1, part, places):
    """Graphical abstract: four stages headed 'Settlement clusters', 'National tranches', 'Connected
    planning units' and 'Access-cost curves', drawn from the validated outputs of the representative run; the unit map is the square view around
    the most populous unit of the run (the unit of Fig 8b), highlighted there and on the access-cost curve. Drawn natively
    at 130 mm wide, every letter at least 7 pt at that width.
    No headline, no circled stage numbers and no stage descriptions; the four stage titles only, centred over
    equal map panels on one baseline; arrows centred in the gaps between the drawn content, on the centre line of the maps; compact keys (tranche
    rank strip; unit labels in two columns); the highlighted unit linked by colour (black: the view square, the frame and outlines of the unit
    view, the box on the curve) and one short label; scale bar and north arrow on every map. No
    footer; the boundary attribution and the journal's map note are given in the manuscript (captions of Figs 1, 3, 5 and 8 and the references), and
    the height ends just below the keys. Same data, run, colours and highlighted unit; height follows from the map aspect."""
    x, y = proj(act.lon_deg, act.lat_deg); ei, ej = graph_edges(act); tech = act.fe_technology.to_numpy()
    w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float)
    u, sh, lab, fl = diag(partitions(part)["vgae_medoid"], act); T = top_unit(act, part); sel = u == T["unit"]
    mx_, my_ = (x[sel].min() + x[sel].max()) / 2, (y[sel].min() + y[sel].max()) / 2
    side = float(np.ceil(1.25 * max(np.ptp(x[sel]), np.ptp(y[sel])) / 10) * 10)          # square view, unit plus a margin (km)
    inw = (np.abs(x - mx_) <= side / 2) & (np.abs(y - my_) <= side / 2); sh_idx, n_units, n_conf, _ = membership_shades(u, lab, inw, ei, ej)
    r8, st8 = tranche_stats(part(MEDOID)["label_K8_d0"].to_numpy(), act, ei, ej); o_ = np.random.default_rng(0).permutation(len(act))
    fe = np.bincount(u, w); mean = np.bincount(u, w * l) / fe; o = np.argsort(mean, kind="stable"); cum = np.r_[0, np.cumsum(fe[o])] / 1e6
    GW = GA_MM[0]; bx0, by0, bx1, by1 = adm1.total_bounds
    ML, MW, CW4, G = 0.75, 26.5, 32.5, 5.5                                   # mm: margin (+ crop margin = 1.5 mm), map column, curve column, gap
    xs = [ML + i * (MW + G) for i in range(4)]; assert abs(xs[3] + CW4 + ML - GW) < 1e-9
    MH = MW * (by1 - by0) / (bx1 - bx0)                                      # map height (the national maps fill their boxes exactly)
    T0 = 8.4; T1 = T0 + MH; GH = T1 + 13.0                                   # map row (mm from the top); total height
    fig = plt.figure(figsize=(GW * MM, GH * MM)); r_ = fig.canvas.get_renderer()
    X = lambda mm: mm / GW                                                   # figure fractions from mm (x from the left, y from the top)
    Y = lambda mm: 1 - mm / GH
    FS_H, FS_T, FS_A, FS_F = 8.5, 7.5, 7.2, 7.1                               # stage titles, key text, annotations, footer (pt at 130 mm; all >= 7)
    HL = INK                                                                 # highlight of the most populous unit and its view, in every panel
    box_ = lambda x0, top, wmm, hmm: [X(x0), Y(top + hmm), wmm / GW, hmm / GH]

    def natmap(i):
        ax = fig.add_axes(box_(xs[i], T0, MW, MH)); adm1.plot(ax=ax, color="#f4f3f0", edgecolor=AXIS, lw=0.25, zorder=0)
        mapaxes(ax); ax.set_xlim(bx0, bx1); ax.set_ylim(by0, by1)
        scalebar(ax, km=200, loc=(0.79, 0.035), lw=1.0, fs=FS_F, zorder=9); north(ax, loc=(0.07, 0.95), offset_pt=7)   # lower right: clear of the map
        return ax
    a1 = natmap(0); a1.scatter(x[o_], y[o_], s=0.22, c=INK2, lw=0, rasterized=True, zorder=2)
    a2 = natmap(1); a2.scatter(x[o_], y[o_], s=0.55, c=[TR8[v - 1] for v in r8[o_]], lw=0, rasterized=True, zorder=2)
    a2.add_patch(plt.Rectangle((mx_ - side / 2, my_ - side / 2), side, side, fill=False, ec=HL, lw=0.9, zorder=5))
    a3 = fig.add_axes(box_(xs[2] + (MW - MH) / 2, T0, MH, MH))
    m = (u[ei] == u[ej]) & (inw[ei] | inw[ej]); hi = sel[ei] & m; lo_ = m & ~hi
    draw_links(a3, x, y, ei[lo_], ej[lo_], [SHADES4[lab[u[q]]][sh_idx[int(u[q])]] for q in ei[lo_]], lw=0.35, alpha=0.55)
    draw_links(a3, x, y, ei[hi], ej[hi], HL, lw=0.4, z=4)
    q = inw & ~sel; a3.scatter(x[q], y[q], s=2.0, c=[SHADES4[lab[v]][sh_idx[int(v)]] for v in u[q]], edgecolors="white", linewidths=0.12, alpha=0.6, zorder=3,
                               rasterized=True)
    a3.scatter(x[sel], y[sel], s=3.2, c=LABCOL[T["label"]], edgecolors=HL, linewidths=0.3, zorder=5, rasterized=True)
    a3.set_xlim(mx_ - side / 2, mx_ + side / 2); a3.set_ylim(my_ - side / 2, my_ + side / 2); a3.set_aspect("equal"); a3.set_xticks([]); a3.set_yticks([])
    a3.grid(False); frame(a3, HL, 0.9); scalebar(a3, km=50, loc=(0.05, 0.05), lw=1.0, fs=FS_F, zorder=9); north(a3, loc=(0.92, 0.95), offset_pt=7, bg=True)
    k_ = int(np.argmin(np.hypot(x[sel] - np.median(x[sel]), y[sel] - np.median(y[sel]))))     # the member nearest the unit's median location
    a3.annotate("most populous\nunit", (float(x[sel][k_]), float(y[sel][k_])), xytext=(0.04, 0.96), textcoords="axes fraction", ha="left", va="top",
                fontsize=FS_A, color=INK, zorder=10, linespacing=1.05, bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3),
                arrowprops=dict(arrowstyle="-", color=HL, lw=0.6, shrinkA=0, shrinkB=1))
    a4 = fig.add_axes(box_(xs[3] + 8.4, T0 + 0.6, CW4 - 8.6, MH - 9.6))
    a4.add_collection(LineCollection([[(cum[i], mean[o][i]), (cum[i + 1], mean[o][i])] for i in range(len(o))], colors=[LABCOL[v] for v in lab[o]], lw=2.6))
    s0, s1_ = T["cum_start"] / 1e6, T["cum_end"] / 1e6
    a4.add_patch(plt.Rectangle((s0, T["mean_lcoe"] - 0.014), s1_ - s0, 0.028, fill=False, ec=HL, lw=0.8, zorder=5))
    a4.annotate("most populous\nunit", (s0 + (s1_ - s0) / 2, T["mean_lcoe"] + 0.014), xytext=(0.03, 0.97), textcoords="axes fraction", fontsize=FS_A,
                color=INK, ha="left", va="top", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=HL, lw=0.5, shrinkA=1, shrinkB=0), zorder=6)
    a4.set_xlim(0, cum[-1] * 1.02); a4.set_ylim(0, 0.35); a4.yaxis.set_major_locator(FixedLocator([0, 0.1, 0.2, 0.3]))
    a4.xaxis.set_major_locator(FixedLocator([0, 2, 4])); a4.tick_params(labelsize=FS_T, length=2, pad=1.5)
    a4.set_xlabel("Cumulative newly\nelectrified (million)", fontsize=FS_T, labelpad=1.5, linespacing=1.05)
    a4.set_ylabel("LCOE (USD/kWh)", fontsize=FS_T, labelpad=1.5)
    fig.canvas.draw()
    # stage titles, centred over the drawn panels (the curve column: over its plotting area)
    pos = [a_.get_position() for a_ in (a1, a2, a3, a4)]
    cen = [(p_.x0 + p_.x1) / 2 * GW for p_ in pos]
    heads = ["Settlement\nclusters", "National\ntranches", "Connected\nplanning units", "Access-cost\ncurves"]
    tt = [fig.text(X(c_), Y(T0 - 1.3), h_, fontsize=FS_H, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.05) for c_, h_ in zip(cen, heads)]
    # arrows between the stages: centred in the gap between the drawn content of neighbouring panels, on the centre line of the map row
    ext = [(p_.x0 * GW, p_.x1 * GW) for p_ in pos[:3]] + [(a4.get_tightbbox(r_).x0 / fig.bbox.width * GW, pos[3].x1 * GW)]
    yc, arr = (T0 + T1) / 2, []
    for i in range(3):
        g0, g1 = ext[i][1], ext[i + 1][0]; mid = (g0 + g1) / 2; half = min(2.1, (g1 - g0) / 2 - 0.8); assert half >= 1.4, (i, g0, g1)
        fig.patches.append(FancyArrowPatch((X(mid - half), Y(yc)), (X(mid + half), Y(yc)), transform=fig.transFigure, color="#8f8e88", lw=0,
                                           arrowstyle="simple,head_length=0.62,head_width=0.78,tail_width=0.3", mutation_scale=7.5, shrinkA=0, shrinkB=0))
        arr.append({"from_mm": round(mid - half, 2), "to_mm": round(mid + half, 2), "gap_mm": (round(g0, 2), round(g1, 2))})
    # keys: tranche rank under the tranche map; unit labels under the unit view and the curve
    c2 = cen[1]; SW = 2.6
    kt1 = fig.text(X(c2), Y(T1 + 1.9), "Tranche rank", fontsize=FS_T, color=INK, ha="center", va="top")
    ks = fig.add_axes(box_(c2 - 4 * SW, T1 + 5.3, 8 * SW, SW)); ks.imshow(np.arange(8)[None, :], cmap=ListedColormap(TR8), aspect="auto", vmin=-0.5, vmax=7.5)
    for i in range(8):
        ks.text(i, 0, str(i + 1), ha="center", va="center", fontsize=FS_F, fontweight="bold", color="white" if i >= 2 else INK)
    ks.set_xticks([]); ks.set_yticks([]); ks.grid(False)
    for sp_ in ks.spines.values():
        sp_.set_visible(False)
    kt2 = fig.text(X(c2), Y(T1 + 8.5), "1 = lowest mean LCOE", fontsize=FS_T, color=INK2, ha="center", va="top")
    shown = [L for L in LABORD if (lab == L).any()]                       # every label held by a unit on the curve (all 440 units are drawn)
    order_ = [L for L in ("grid_favourable", "offgrid_solar_favourable", "mini_grid_candidate", "mixed_transition") if L in shown]   # rows read in label order
    lg = fig.legend(handles=[Line2D([], [], color=LABCOL[L], lw=3.0, label=LABNAME[L]) for L in order_], loc="upper left",
                    bbox_to_anchor=(X(pos[2].x0 * GW - 0.2), Y(T1 + 1.5)), ncol=2, fontsize=FS_T, handlelength=1.0, handletextpad=0.4, borderaxespad=0.0,
                    borderpad=0.0, labelspacing=0.3, columnspacing=1.0, title="Unit label (shades separate neighbouring units)", title_fontsize=FS_T, alignment="left")
    fig.canvas.draw()                                                          # layout checks (mm)
    bb = lambda a_: a_.get_window_extent(r_)
    mm_ = lambda v: v / fig.bbox.width * GW
    for i, t_ in enumerate(tt):                                                # titles inside their columns and above the maps
        lim = (xs[i] - 0.3, xs[i] + (CW4 if i == 3 else MW) + 0.3)
        assert lim[0] <= mm_(bb(t_).x0) and mm_(bb(t_).x1) <= lim[1], (t_.get_text(), mm_(bb(t_).x0), mm_(bb(t_).x1), lim)
        assert bb(t_).y0 > pos[i].y1 * fig.bbox.height and bb(t_).y1 < fig.bbox.height, t_.get_text()
    assert mm_(bb(kt2).x1) + 1.0 < mm_(bb(lg).x0) and mm_(bb(kt1).x1) + 1.0 < mm_(bb(lg).x0)        # the two keys stay apart
    low_mm = min(bb(lg).y0, bb(kt2).y0) / fig.bbox.height * GH                 # space left below the lowest key (mm)
    assert mm_(bb(lg).x1) <= GW - 0.2 and 0.8 <= low_mm <= 2.5, ("keys outside or too much space below them", round(low_mm, 2))
    assert bb(a4.xaxis.label).y0 > bb(lg).y1, "curve axis label runs into the label key"
    assert all(t_.get_fontsize() >= 7.0 for t_ in fig.findobj(matplotlib.text.Text) if t_.get_text().strip())
    steps = pd.DataFrame({"unit_rank": np.arange(1, len(o) + 1), "fe_population": fe[o], "unit_mean_lcoe": mean[o], "label": lab[o]})
    assert np.isclose(steps.fe_population.iloc[T["curve_rank"] - 1], T["fe_population"]) and np.isclose(steps.unit_mean_lcoe.iloc[T["curve_rank"] - 1], T["mean_lcoe"])
    hl = pd.DataFrame([{k: v for k, v in T.items() if k != "members"} | {"view_side_km": side, "view_centre_x_km": mx_, "view_centre_y_km": my_,
                                                                         "units_in_view": n_units, "clusters_in_view": int(inw.sum())}])
    lab_view = sorted({str(v) for v in lab[np.unique(u[inw])]}); tech_hydro_plotted = False
    B.save(fig, "GA_graphical_abstract",
           f"Graphical abstract: {len(act):,} settlement clusters become {len(sh)} connected planning units in the representative run (the run most "
           "similar to the other 29 training runs). Settlement clusters: the clusters in the analysis, each with a GEP technology, LCOE and newly "
           "electrified population. National tranches: the eight tranches of the VGAE run, coloured by rank of population-weighted mean LCOE (1 = lowest); "
           f"the black square marks the view of the next stage. Connected planning units: the {side:.0f} km square around the run's most populous "
           f"connected planning unit ({T['clusters']} clusters, {T['fe_population']:,.0f} people; Fig. 8b), drawn with black outlines and its graph "
           "links; other units in shades of their label colour (neighbouring units of the same label differ; shades are reused), joined by links of the geographic nearest-neighbour graph (adjacency, not an "
           "electricity network). Access-cost curves: the curve of all units, each step coloured by the unit's descriptive label; the black box marks "
           "the most populous unit. Each map has a scale bar and north arrow. All panels drawn from the analysed outputs. Boundaries: geoBoundaries "
           "(CC BY 4.0); map lines delineate study areas and do not necessarily depict accepted national boundaries.",
           [O / "data" / "fq2_nodes.parquet", O / "graph" / "primary_union8.parquet", RUN / "jobs" / MEDOID / "partitions.parquet", RES / "F7_examples.csv",
            next((LAY / "geoboundaries_ZMB_ADM1").glob("*.geojson")), next((LAY / "naturalearth_10m_populated_places").glob("*.zip"))],
           {"technology_counts": pd.Series(tech).value_counts().rename_axis("fe_technology").reset_index(name="clusters"), "label_steps": steps,
            "tranche_stats": st8, "highlight_unit": hl}, print_mm=float(GW), weighting="newly electrified population (curve, tranche ranks)",
           units="USD/kWh; million people", size_px=[0, 0], labels_on_curve=shown, labels_in_unit_view=lab_view,
           technology_colours_plotted=tech_hydro_plotted, unit_view={"side_km": side, "same_label_neighbour_pairs_sharing_a_shade": n_conf},
           native_size_mm=[GW, round(GH, 2)], stage_arrows_mm=arr)


GA_MM = (130.0, None)                                                         # 130 mm wide (the journal's judging width); height from the map aspect


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else AN / f"R1-matrix_figures_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)                     # an explicit path is for draft renders outside the outputs tree
    B = Book(out); n, act, adm1, adm2, places, part = load()
    only = set(os.environ.get("ZVR_ONLY", "").split(",")) - {""}      # draft renders of a subset
    jobs = (("F1", lambda: f1(B, n, adm1, adm2, places)), ("F3", lambda: f3(B, act, part)), ("F4", lambda: f4(B)), ("F5", lambda: f5(B)), ("F6", lambda: f6(B)),
            ("F7", lambda: f7(B, act, part, adm1, places=places)), ("F8", lambda: f8(B)), ("F9", lambda: f9(B, part)), ("F10", lambda: f10(B, act, adm1, places, part)),
            ("F11", lambda: f11(B, act, part)), ("F12", lambda: f12(B, act, adm1, part, places)), ("S1", lambda: s1(B)), ("S2", lambda: s2(B)), ("S3", lambda: s3(B)),
            ("S8", lambda: s8(B, act, part)), ("GA", lambda: ga(B, act, adm1, part, places)))   # F2 retired; F11, F12, S8 added; GA
    # alternative layouts, rendered only when named in ZVR_ONLY
    proposals = (("F1P", lambda: f1(B, n, adm1, adm2, places, variant="proposal_two_panel")), ("SCP", lambda: s_coverage_proposal(B)))
    for name, f in jobs + tuple(p_ for p_ in proposals if p_[0] in only):
        if only and name not in only:
            continue
        t = time.time(); f(); print(name, f"{time.time() - t:.0f} s", flush=True)
    for k, m in B.meta.items():
        m["manuscript_number"] = FIGNUM.get(k, "")
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    (out / "FIGURES.json").write_text(json.dumps({"code_commit": commit, "uncommitted": dirty, "results": RES.name, "audit": AUD.name, "evidence": S7.name,
                                                  "figures": B.meta}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"out {out}")


if __name__ == "__main__":
    main()
