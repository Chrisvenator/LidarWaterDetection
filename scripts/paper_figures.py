"""Figures of the methods paper. Called by ``scripts/make_paper.py``.

Every function re-plots labels that already exist on disk; none scores or
fits anything. Each figure is written as a vector PDF (point layers
rasterised inside it, so the files stay small) and a 300 dpi PNG.

Colour follows the class, the same in every figure: water blue, land orange,
abstained dark grey, unlabelled light grey. The three hues used (blue,
orange, aqua) pass the dataviz validator for all pairs on a white surface;
strata and single points are told apart by outline, marker and direct label
rather than by further hues.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap   # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from scipy.spatial import ConvexHull                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "diagnostics")]

import diagnose_bootstrap as db                                         # noqa: E402
import evaluate_inn_testset as ts                                       # noqa: E402

WATER, LAND, ABSTAINED, UNLABELLED = 1, 0, 2, -1

INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDLINE, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
CONTEXT = "#dddcd6"
MIDPOINT = "#f0efec"
CLASS_COLOUR = {WATER: BLUE, LAND: ORANGE, ABSTAINED: SECONDARY, UNLABELLED: CONTEXT}
CLASS_NAME = {WATER: "water", LAND: "land", ABSTAINED: "abstained (uncertain)",
              UNLABELLED: "not labelled"}

PAGE_WIDTH_IN = 7.2
PNG_DPI = 300
POINT_SIZE = 0.35                 # plan-view points
SECTION_POINT_SIZE = 2.2
SCALE_BAR_M = 20.0
HEIGHT_CLIP_M = 3.0               # cell-surface colour scale saturates at the canopy probe
BLOCK_M = 10.0


@dataclasses.dataclass
class SiteView:
    """One cloud with everything the figures colour it by."""
    name: str
    xyz: np.ndarray
    level: float                  # modal water level (m)
    truth: np.ndarray             # WATER / LAND / UNLABELLED per point
    pipeline: np.ndarray          # WATER / LAND / ABSTAINED
    elevation: np.ndarray         # WATER / LAND


@dataclasses.dataclass(frozen=True)
class Section:
    """A straight swath through a cloud, viewed from the side."""
    title: str
    start: tuple[float, float]
    end: tuple[float, float]
    half_width_m: float
    z_range: tuple[float, float]  # relative to the water level


# Inn: both run south to north. C starts in the land below the water level,
# climbs the bank and ends in the channel; D crosses the gravel spit.
SECTION_BELOW = Section("C  land below the water level", (478.0, -31.4), (478.0, 22.0),
                        1.0, (-3.6, 6.0))
SECTION_SPIT = Section("D  gravel spit at the water level", (334.0, 6.0), (334.0, 48.0),
                       1.0, (-2.2, 0.8))
# E: across the north bank, wide enough to hold most of the 36 points.
SECTION_SHALLOW = Section("E  bright shallow water at the bank (Inn)", (386.0, 52.0),
                          (386.0, 69.2), 13.0, (-1.6, 1.4))
# Pielach: across the channel through the southern margin.
SECTION_MARGIN = Section("Pielach channel margin", (-236.0, 108.0), (-242.5, 133.0),
                         1.5, (-1.8, 1.4))


def use_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 7.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 7.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def save(fig: plt.Figure, out_dir: Path, name: str, extra: tuple[str, ...] = ()) -> None:
    for suffix in ("pdf", "png") + extra:
        fig.savefig(out_dir / f"{name}.{suffix}", dpi=PNG_DPI)
    plt.close(fig)
    print(f"wrote {(out_dir / name).relative_to(ROOT)}.pdf / .png")


def swatch(colour: str, label: str, marker: str = "o", **kwargs) -> Line2D:
    return Line2D([], [], linestyle="none", marker=marker, markersize=5,
                  markerfacecolor=colour, markeredgecolor=colour, label=label, **kwargs)


def class_handles(classes: tuple[int, ...]) -> list[Line2D]:
    return [swatch(CLASS_COLOUR[c], CLASS_NAME[c]) for c in classes]


# --------------------------------------------------------------------------
# Plan views
# --------------------------------------------------------------------------

def plan_axis(ax: plt.Axes, xy: np.ndarray, title: str) -> None:
    """A map panel around the points ``xy``: equal aspect, no ticks, a scale
    bar instead."""
    ax.set_aspect("equal")
    ax.set_xlim(xy[:, 0].min() - 1, xy[:, 0].max() + 1)
    ax.set_ylim(xy[:, 1].min() - 6, xy[:, 1].max() + 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    x0, y0 = xy[:, 0].min() + 1, xy[:, 1].min() - 3.5
    ax.plot([x0, x0 + SCALE_BAR_M], [y0, y0], color=INK, linewidth=1.2, solid_capstyle="butt")
    ax.text(x0 + SCALE_BAR_M + 1.5, y0, f"{SCALE_BAR_M:g} m", va="center", fontsize=6.5,
            color=SECONDARY)


def scatter_plan(ax: plt.Axes, xyz: np.ndarray, mask: np.ndarray, colour: str,
                 size: float = POINT_SIZE) -> None:
    ax.scatter(xyz[mask, 0], xyz[mask, 1], s=size, c=colour, linewidths=0, rasterized=True)


def scatter_classes(ax: plt.Axes, xyz: np.ndarray, classes: np.ndarray,
                    subset: np.ndarray | None = None) -> None:
    """Context points underneath, then land, then water."""
    subset = np.ones(len(xyz), dtype=bool) if subset is None else subset
    scatter_plan(ax, xyz, ~subset | (classes == UNLABELLED), CONTEXT)
    for value in (LAND, WATER):
        scatter_plan(ax, xyz, subset & (classes == value), CLASS_COLOUR[value])


def outline(ax: plt.Axes, xy: np.ndarray, label: str, offset: tuple[float, float]) -> None:
    """Convex outline of a stratum with a direct label beside it."""
    hull = xy[ConvexHull(xy).vertices]
    ax.add_patch(Polygon(hull, closed=True, fill=False, edgecolor=INK, linewidth=0.9))
    centre = hull.mean(axis=0)
    ax.annotate(label, centre, xytext=(centre[0] + offset[0], centre[1] + offset[1]),
                fontsize=7, ha="center", va="center",
                arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6},
                bbox={"boxstyle": "round,pad=0.2", "facecolor": SURFACE, "edgecolor": "none",
                      "alpha": 0.85})


def draw_swath(ax: plt.Axes, section: Section, label: str) -> None:
    start, end = np.array(section.start), np.array(section.end)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0]]) * section.half_width_m
    ax.add_patch(Polygon([start - across, start + across, end + across, end - across],
                         closed=True, fill=False, edgecolor=INK, linewidth=0.9))
    ax.text(*(end + along * 2.0), label, fontsize=7, ha="center", va="bottom", fontweight="bold")


def study_sites(pielach: SiteView, blocks: np.ndarray, inn: SiteView,
                strata: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure 1: the two clouds and the label sets they were scored on."""
    use_style()
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH_IN, 4.9),
                             gridspec_kw={"width_ratios": [1, 1], "hspace": 0.12, "wspace": 0.04})
    (ax_pielach, ax_legend), (ax_inn, ax_new) = axes

    block_corners = np.concatenate([blocks, blocks + BLOCK_M])
    plan_axis(ax_pielach, np.concatenate([pielach.xyz[:, :2], block_corners]),
              f"a  Pielach: reference matches in {len(blocks)} ten-metre blocks")
    scatter_classes(ax_pielach, pielach.xyz, pielach.truth)
    for corner in blocks:
        ax_pielach.add_patch(Rectangle(corner, BLOCK_M, BLOCK_M, fill=False,
                                       edgecolor=SECONDARY, linewidth=0.45))

    plan_axis(ax_inn, inn.xyz, "b  Inn: no-look regions and strata")
    scatter_classes(ax_inn, inn.xyz, inn.truth)
    outline(ax_inn, inn.xyz[strata[ts.STRATUM_BELOW], :2], "C  land below level", (-34, 12))
    outline(ax_inn, inn.xyz[strata[ts.STRATUM_SPIT], :2], "D  gravel spit", (34, -9))
    shallow = inn.xyz[strata[ts.STRATUM_SHALLOW]]
    ax_inn.scatter(shallow[:, 0], shallow[:, 1], s=9, facecolors="none", edgecolors=INK,
                   linewidths=0.6)
    ax_inn.annotate("E  36 shallow points", shallow[:, :2].mean(axis=0),
                    xytext=(shallow[:, 0].mean() + 52, shallow[:, 1].mean() - 9), fontsize=7,
                    ha="center", arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6},
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": SURFACE,
                          "edgecolor": "none", "alpha": 0.85})

    new = np.zeros(len(inn.xyz), dtype=bool)
    new[strata[ts.STRATUM_NEW]] = True
    plan_axis(ax_new, inn.xyz, f"c  Inn: stratum B, the {new.sum():,} points outside old labels")
    scatter_classes(ax_new, inn.xyz, inn.truth, subset=new)

    ax_legend.axis("off")
    handles = class_handles((WATER, LAND)) + [
        swatch(CONTEXT, "no label (a: no coincident reference return)"),
        Line2D([], [], color=SECONDARY, linewidth=0.8, label="10 m block holding a match (a)"),
        Line2D([], [], color=INK, linewidth=0.9, label="stratum outline (b)"),
        Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="none",
               markeredgecolor=INK, label="stratum E point (b)")]
    ax_legend.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.98),
                     title="Label of each point", title_fontsize=8, alignment="left",
                     labelspacing=0.6)
    counts = [(pielach, "Pielach"), (inn, "Inn")]
    text = "\n".join(
        f"{name}: {(view.truth == WATER).sum():,} water, {(view.truth == LAND).sum():,} land "
        f"of {len(view.xyz):,} points" for view, name in counts)
    ax_legend.text(0.02, 0.0, text, transform=ax_legend.transAxes, fontsize=7, color=SECONDARY,
                   va="bottom")
    save(fig, out_dir, "fig1_study_sites")


# --------------------------------------------------------------------------
# Figure 2: top surface against dense sheet
# --------------------------------------------------------------------------

HEIGHT_CMAP = LinearSegmentedColormap.from_list("level", [BLUE, MIDPOINT, RED])
SHEET_CMAP = ListedColormap([CONTEXT, ORANGE, BLUE])
SHEET_NAMES = ("no coherent sheet (land, or unlabelled beneath)", "bright coherent sheet: land",
               "dark coherent sheet: water")
METHOD_TITLE = {db.BOOTSTRAP_SURFACE: "top of each cell (\"surface\")",
                db.BOOTSTRAP_SHEET: "highest dense layer (\"sheet\")"}


def raster_axis(ax: plt.Axes, title: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=7.5)


def layer_note(layers: list[dict], method: str) -> str:
    rows = [r for r in layers if r["site"] == "pielach" and r["surface"] == method]
    high = next(r for r in rows if r["lands"] == db.LAYER_HIGH)
    at_level = next(r for r in rows if r["lands"] == db.LAYER_AT)
    total = sum(r["cells"] for r in rows)
    return f"{high['cells']} of {total} cells >= 3 m above the level, {at_level['cells']} at it"


def bootstrap_diagnosis(features: pd.DataFrame, layers: list[dict], out_dir: Path) -> None:
    """Figure 2: on Pielach the top of a cell is a crown, its dense layer is not."""
    use_style()
    cell_m = db.bootstrap_config(db.BOOTSTRAP_SHEET).cell_m
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH_IN, 5.3))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.17, hspace=0.3, wspace=0.05)
    for row, method in zip(axes, db.METHODS):
        height, classes = db.cell_classes(features, method)
        extent = (0, height.shape[0] * cell_m, 0, height.shape[1] * cell_m)
        shown = row[0].imshow(height.T, origin="lower", cmap=HEIGHT_CMAP, extent=extent,
                              vmin=-HEIGHT_CLIP_M, vmax=HEIGHT_CLIP_M)
        raster_axis(row[0], f"{METHOD_TITLE[method]}\n{layer_note(layers, method)}")
        row[1].imshow(classes.T, origin="lower", cmap=SHEET_CMAP, extent=extent, vmin=0, vmax=2)
        raster_axis(row[1], "what the bootstrap makes of that surface")
    bar = fig.colorbar(shown, cax=fig.add_axes((0.08, 0.105, 0.36, 0.022)),
                       orientation="horizontal", extend="both")
    bar.set_label("cell surface above the modal water level (m)")
    bar.outline.set_visible(False)
    handles = [swatch(SHEET_CMAP(i), name, marker="s") for i, name in enumerate(SHEET_NAMES)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.52, 0.02), fontsize=7)
    fig.suptitle("Pielach, 3 m cells: canopy is as dark as water, so the top surface labels "
                 "crowns as water", x=0.02, ha="left", fontsize=8.5, fontweight="bold")
    save(fig, out_dir, "fig2_bootstrap_diagnosis")


# --------------------------------------------------------------------------
# Cross-sections
# --------------------------------------------------------------------------

def section_points(xyz: np.ndarray, section: Section) -> tuple[np.ndarray, np.ndarray]:
    """Points inside the swath, and their distance along it."""
    start, end = np.array(section.start), np.array(section.end)
    length = np.linalg.norm(end - start)
    along = (end - start) / length
    relative = xyz[:, :2] - start
    distance = relative @ along
    offset = relative @ np.array([-along[1], along[0]])
    inside = (distance >= 0) & (distance <= length) & (np.abs(offset) <= section.half_width_m)
    return inside, distance


SECTION_ROWS = (("truth", "reference labels", (UNLABELLED, LAND, WATER)),
                ("pipeline", "pipeline", (ABSTAINED, LAND, WATER)),
                ("elevation", "elevation rule", (LAND, WATER)))


def draw_section(axes: np.ndarray, view: SiteView, section: Section,
                 highlight: np.ndarray | None = None) -> None:
    """Three stacked side views of one swath: truth, pipeline, elevation rule."""
    inside, distance = section_points(view.xyz, section)
    height = view.xyz[:, 2] - view.level
    for ax, (field, name, order) in zip(axes, SECTION_ROWS):
        classes = getattr(view, field)
        for value in order:
            chosen = inside & (classes == value)
            ax.scatter(distance[chosen], height[chosen], s=SECTION_POINT_SIZE,
                       c=CLASS_COLOUR[value], linewidths=0, rasterized=True)
        if highlight is not None:
            ring = np.intersect1d(np.flatnonzero(inside), highlight)
            ax.scatter(distance[ring], height[ring], s=16, facecolors="none", edgecolors=INK,
                       linewidths=0.6)
        ax.axhline(0.0, color=INK, linewidth=0.6)
        ax.set_ylim(*section.z_range)
        ax.set_xlim(0, distance[inside].max())
        ax.grid(axis="y", color=GRIDLINE, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.text(0.012, 0.93, name, transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                va="top", bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
        ax.tick_params(labelbottom=ax is axes[-1])
    axes[0].set_title(section.title)
    axes[0].text(distance[inside].max(), 0.0, "water level ", fontsize=6.5, color=SECONDARY,
                 ha="right", va="bottom")
    axes[-1].set_xlabel("distance along the section (m)")
    axes[1].set_ylabel("height above the modal water level (m)")


def locator(ax: plt.Axes, view: SiteView, sections: dict[str, Section], title: str) -> None:
    plan_axis(ax, view.xyz, title)
    scatter_classes(ax, view.xyz, view.truth)
    for label, section in sections.items():
        draw_swath(ax, section, label)


def section_legend(fig: plt.Figure, extra: list[Line2D] | None = None) -> None:
    handles = class_handles((WATER, LAND, ABSTAINED, UNLABELLED)) + (extra or [])
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), columnspacing=1.6,
               handletextpad=0.3)


def where_elevation_fails(inn: SiteView, out_dir: Path) -> None:
    """Figure 3: two Inn sections where the elevation rule is wrong by construction."""
    use_style()
    fig = plt.figure(figsize=(PAGE_WIDTH_IN, 7.4))
    grid = fig.add_gridspec(4, 2, height_ratios=[1.75, 1, 1, 1], hspace=0.16, wspace=0.16,
                            left=0.07, right=0.985, top=0.965, bottom=0.085)
    locator(fig.add_subplot(grid[0, :]), inn, {"C": SECTION_BELOW, "D": SECTION_SPIT},
            "Inn: where the two sections lie (south at the bottom)")
    for column, section in enumerate((SECTION_BELOW, SECTION_SPIT)):
        axes = np.array([fig.add_subplot(grid[row, column]) for row in (1, 2, 3)])
        draw_section(axes, inn, section)
        if column:
            axes[1].set_ylabel("")
    section_legend(fig)
    save(fig, out_dir, "fig3_where_elevation_fails")


def the_limit(inn: SiteView, strata: dict[str, np.ndarray], pielach: SiteView,
              out_dir: Path) -> None:
    """Figure 4: bright shallow water at the bank, where the pipeline loses."""
    use_style()
    fig = plt.figure(figsize=(PAGE_WIDTH_IN, 5.6))
    grid = fig.add_gridspec(3, 2, hspace=0.16, wspace=0.16, left=0.07, right=0.985,
                            top=0.95, bottom=0.115)
    shallow = strata[ts.STRATUM_SHALLOW]
    for column, (view, section, ring) in enumerate(((inn, SECTION_SHALLOW, shallow),
                                                    (pielach, SECTION_MARGIN, None))):
        axes = np.array([fig.add_subplot(grid[row, column]) for row in range(3)])
        draw_section(axes, view, section, highlight=ring)
        if column:
            axes[1].set_ylabel("")
    ring = Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="none",
                  markeredgecolor=INK, label="stratum E point")
    section_legend(fig, [ring])
    save(fig, out_dir, "fig4_the_limit")


# --------------------------------------------------------------------------
# Figure 5: Pielach result map
# --------------------------------------------------------------------------

OUTCOMES = (("agree: land", SECONDARY), ("agree: water", BLUE),
            ("false negative: reference water, not called water", ORANGE),
            ("false positive: reference land, called water", AQUA))


def outcome_masks(view: SiteView) -> list[np.ndarray]:
    """Per matched point, in OUTCOMES order. An abstention is not a water call."""
    called = view.pipeline == WATER
    is_water, is_land = view.truth == WATER, view.truth == LAND
    return [is_land & ~called, is_water & called, is_water & ~called, is_land & called]


def pielach_result_map(view: SiteView, out_dir: Path) -> None:
    """Figure 5: the unified pipeline against the Mandlburger reference."""
    use_style()
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, 5.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.13)
    plan_axis(ax, view.xyz, "Pielach: pipeline against the Mandlburger reference, per matched point")
    scatter_plan(ax, view.xyz, view.truth == UNLABELLED, CONTEXT, size=0.5)
    handles = [swatch(CONTEXT, "no coincident reference return")]
    for (name, colour), mask in zip(OUTCOMES, outcome_masks(view)):
        scatter_plan(ax, view.xyz, mask, colour, size=1.3)
        handles.append(swatch(colour, f"{name} ({mask.sum():,})"))
    draw_swath(ax, SECTION_MARGIN, "section of Fig. 4")
    fig.legend(handles=handles, loc="lower center", ncol=2, columnspacing=2.0)
    save(fig, out_dir, "fig5_pielach_result_map")


# --------------------------------------------------------------------------
# Figure 7: no baseline works on both sites
# --------------------------------------------------------------------------

BASELINE_PANELS = (("Pielach", "pielach", "F1 against the reference matches"),
                   ("Inn", "inn", "balanced accuracy, no-look labels"))
OUR_METHOD = "our pipeline (recorded)"      # as evaluate_baselines names it
OUR_LABEL = "our pipeline, one configuration"
BASELINE_COLOUR = {"ours": BLUE, "published surface": AQUA, "reimplemented": ORANGE}
BASELINE_KIND = {"B1": "published surface", "B2": "reimplemented", "B3": "reimplemented"}
BASELINE_SHORT = {"B1a": "B1a  published water surface, +0.00 m",
                  "B1b": "B1b  published water surface, +0.30 m",
                  "B2a": "B2a  GMM on elevation and reflectance",
                  "B2b": "B2b  GMM labels, our model",
                  "B3a": "B3a  k-means on the waveform",
                  "B3b": "B3b  k-means, DBSCAN cleaned"}
NOT_AVAILABLE = "no published surface for this site"


def baseline_rows(results: dict, panel: str) -> dict[str, dict]:
    """Scored rows for one site, keyed by the label the figure prints.

    Inn carries one row per fit; the figure shows the first seed, as T5 does.
    """
    on_site = [r for r in results[panel]
               if panel == "pielach" or (r["stratum"].startswith("A all")
                                         and r["fit"] == ts.FIT_NAMES[0])]
    labelled = {}
    for row in on_site:
        code = row["method"][:3]
        name = BASELINE_SHORT.get(code)
        if name is not None:
            labelled[name] = {**row, "kind": BASELINE_KIND[code[:2]]}
        elif row["method"] == OUR_METHOD:
            labelled[OUR_LABEL] = {**row, "kind": "ours"}
    return labelled


def baseline_axis(ax: plt.Axes, labels: list[str], rows: dict[str, dict],
                  title: str, xlabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0.0, 1.08)            # headroom so a 0.99 value label still fits
    ax.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(axis="x", color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for y, label in enumerate(labels):
        row = rows.get(label)
        if row is None:
            ax.annotate(NOT_AVAILABLE, (0.03, y), va="center", color=MUTED, fontsize=6.5)
            continue
        colour = BASELINE_COLOUR[row["kind"]]
        low, high = row.get("value_ci95", (row["value"], row["value"]))
        ax.plot([low, high], [y, y], color=colour, linewidth=1.4, solid_capstyle="round")
        ax.plot(row["value"], y, marker="o", markersize=5, color=colour)
        ax.annotate(f"{row['value']:.3f}", (row["value"], y), xytext=(0, 6),
                    textcoords="offset points", ha="center", color=SECONDARY, fontsize=6.5)


def baseline_comparison(results: dict, out_dir: Path) -> None:
    """Figure 7: every label-free method on both sites, intervals included."""
    use_style()
    sites = {site: baseline_rows(results, panel) for site, panel, _ in BASELINE_PANELS}
    labels = list(BASELINE_SHORT.values()) + [OUR_LABEL]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.2), sharey=True)
    fig.subplots_adjust(left=0.31, right=0.99, top=0.88, bottom=0.29, wspace=0.07)
    for ax, (site, _, xlabel) in zip(axes, BASELINE_PANELS):
        baseline_axis(ax, labels, sites[site], site, xlabel)
    handles = [swatch(BASELINE_COLOUR[kind], name) for name, kind in
               (("our pipeline", "ours"),
                ("the provider's published water surface", "published surface"),
                ("published design, reimplemented here", "reimplemented"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, columnspacing=2.0)
    save(fig, out_dir, "fig7_baseline_comparison")


# --------------------------------------------------------------------------
# Figure 6: method schematic
# --------------------------------------------------------------------------

STAGES = (
    ("Site profile", "water level,\nreflectance scale,\nrecord type,\ncanopy share", MIDPOINT),
    ("Sheet bootstrap", "highest dense layer\nper 3 m cell; a dark\ncoherent sheet is\nwater",
     MIDPOINT),
    ("Waveform models", "waveform network\nand XGBoost, taught\nby the bootstrap\nlabels",
     MIDPOINT),
    ("Geometry", "footprint and local\nwater surface,\nmerged with the\nmodel votes", MIDPOINT),
    ("Canopy", "only where trees\nstand: relabel land\nabove water-aware\nground", SURFACE),
)
STAGE_WIDTH, STAGE_HEIGHT, STAGE_GAP = 1.0, 0.8, 0.14


def stage_box(ax: plt.Axes, x: float, title: str, body: str, fill: str, dashed: bool) -> None:
    ax.add_patch(FancyBboxPatch((x, 0), STAGE_WIDTH, STAGE_HEIGHT,
                                boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=fill,
                                edgecolor=SECONDARY, linewidth=0.8,
                                linestyle="--" if dashed else "-"))
    ax.text(x + STAGE_WIDTH / 2, STAGE_HEIGHT - 0.07, title, ha="center", va="top",
            fontsize=6.6, fontweight="bold")
    ax.text(x + STAGE_WIDTH / 2, STAGE_HEIGHT - 0.25, body, ha="center", va="top",
            fontsize=6.2, color=SECONDARY, linespacing=1.35)


def arrow(ax: plt.Axes, x_from: float, x_to: float, y: float) -> None:
    ax.add_patch(FancyArrowPatch((x_from, y), (x_to, y), arrowstyle="-|>", mutation_scale=8,
                                 color=INK, linewidth=0.8, shrinkA=1.5, shrinkB=1.5))


def method_schematic(out_dir: Path) -> None:
    """Figure 6: bootstrap -> model -> geometry -> (canopy)."""
    use_style()
    step = STAGE_WIDTH + STAGE_GAP
    total = len(STAGES) * step - STAGE_GAP
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, 1.9))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    ax.set_xlim(-0.8, total + 0.8)
    ax.set_ylim(-0.3, STAGE_HEIGHT + 0.08)
    ax.axis("off")
    middle = STAGE_HEIGHT / 2
    for i, (title, body, fill) in enumerate(STAGES):
        stage_box(ax, i * step, title, body, fill, dashed=i == len(STAGES) - 1)
        if i:
            arrow(ax, i * step - STAGE_GAP, i * step, middle)
    ax.text(-0.78, middle, "point cloud\n+ full\nwaveforms", ha="left", va="center", fontsize=7)
    arrow(ax, -0.14, 0.0, middle)
    arrow(ax, total, total + 0.14, middle)
    ax.text(total + 0.78, middle, "water\nland\nuncertain", ha="right", va="center", fontsize=7)
    ax.text(total / 2, -0.17, "Water and land: no elevation band and no label enters; per-site values "
            "come from the site profile. Dashed: the canopy stage still uses elevation bands.",
            ha="center", va="center", fontsize=6.8, color=SECONDARY)
    save(fig, out_dir, "fig6_method_schematic", extra=("svg",))
