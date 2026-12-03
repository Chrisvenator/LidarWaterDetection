"""What do the canopy stage's elevation bands buy, and can an elevation-free
bootstrap replace them?

    python src/diagnostics/diagnose_canopy_bootstrap.py           # Pielach diagnosis + both bootstraps
    python src/diagnostics/diagnose_canopy_bootstrap.py --inn     # + Inn, replayed from the test-set fits

Nothing here reads a test set. Pielach is judged against the shipped canopy
model's own calls (``pointclouds/labeled_pointcloud_canopy.csv``) and its
eye-checked elevation bands; Inn by the stage's own behaviour on the saved
test-set fits, whose geometry is replayed exactly as
``diagnose_inn_margin.py`` does. Neither the Mandlburger matches nor the
no-look regions are opened.

Because the canopy merge only relabels land and uncertain points and every
scorer counts canopy as not-water, water F1 cannot move with the canopy
bootstrap. The script checks that on both sites and counts the points that
move between "uncertain" and "canopy", the only change a strict
balanced-accuracy score could see.

Writes ``runs/canopy_elevation_free/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "diagnostics"),
                str(ROOT / "src" / "training"), str(ROOT / "scripts")]

from baseline_model import spatial_cv_split                             # noqa: E402
from lidarwater._stages import canopy                                   # noqa: E402
from lidarwater.config import (                                        # noqa: E402
    CANOPY_BOOTSTRAP_STRUCTURE,
    CanopyConfig,
)

OUT_DIR = ROOT / "runs" / "canopy_elevation_free"
FEATURES_PATH = ROOT / "data_processed" / "canopy_features.csv"
V10_PATH = ROOT / "pointclouds" / "labeled_pointcloud_v10.csv"
CANOPY_PATH = ROOT / "pointclouds" / "labeled_pointcloud_canopy.csv"
FINAL_PATH = ROOT / "pointclouds" / "labeled_pointcloud_final.csv"

LABEL_UNLABELLED, LABEL_CLEAR, LABEL_CANOPY = -1, 0, 1
LABEL_SURFACE_NEG, LABEL_OPEN_SKY_NEG = 2, 3
LABEL_NAMES = {LABEL_UNLABELLED: "unlabelled", LABEL_CLEAR: "band/sub-reference clear",
               LABEL_CANOPY: "canopy", LABEL_SURFACE_NEG: "water-surface pseudo-negative",
               LABEL_OPEN_SKY_NEG: "open-sky-low pseudo-negative"}
FINAL_CANOPY, FINAL_UNCERTAIN = 4, 2
WATER_FINAL = (1, 3)
TRANSITION_Z_MIN = 260.408     # the user's gap band ends here (context/canopy_plan.md)

# Positive height cut-offs swept for sensitivity only; the design uses
# CanopyConfig.probe_height_m and was fixed before this sweep was read.
SWEEP_HEIGHTS_M = (1.2, 1.5, 2.0, 3.0, 4.0)
CELL_SUMMARY_M = 5.0
CHARACTERISE_COLS = ("height_above_ref", "height_above_dtm", "depth_below_dsm", "n_above_2m",
                     "n_echoes", "echo_rank", "echo_ratio", "z_range_cyl", "reflectance_dB",
                     "n_peaks", "planarity")

# Cross-section through both wooded banks of the Pielach, south to north.
SECTION_START, SECTION_END, SECTION_HALF_WIDTH_M = (-236.0, 85.0), (-236.0, 150.0), 1.0


# ── loading ──────────────────────────────────────────────────────────────

def load_pielach() -> tuple[pd.DataFrame, SimpleNamespace, pd.DataFrame]:
    """Canopy features, the v10 state the stage reads, and the shipped outputs."""
    df = pd.read_csv(FEATURES_PATH)
    v10 = pd.read_csv(V10_PATH, usecols=["X", "Y", "Z", "merged_label", "in_footprint",
                                         "local_surface_z", "reconstructed_label"])
    ship = pd.read_csv(CANOPY_PATH, usecols=["label_src", "canopy_proba", "canopy_pred"])
    final = pd.read_csv(FINAL_PATH, usecols=["X", "Y", "Z", "final_label"])
    for other in (v10, final):
        if not np.allclose(other[["X", "Y", "Z"]].to_numpy(), df[["x", "y", "z"]].to_numpy()):
            raise ValueError("pointcloud row order does not match canopy_features.csv")
    state = SimpleNamespace(merged_label=v10["merged_label"].to_numpy(),
                            in_footprint=v10["in_footprint"].to_numpy().astype(bool),
                            local_surface_z=v10["local_surface_z"].to_numpy(),
                            reconstructed_label=v10["reconstructed_label"].to_numpy())
    shipped = pd.DataFrame({"label_src": ship["label_src"], "pred": ship["canopy_pred"],
                            "final_label": final["final_label"]})
    return df, state, shipped


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in canopy._NON_FEATURE_COLS]
    return canopy._xgb_input(df, cols)


# ── training, as the library stage does it ───────────────────────────────

def fit_predict(x: pd.DataFrame, labels: np.ndarray, threshold: float) -> np.ndarray:
    """The library's fit(): XGBoost on the labelled points, predict all."""
    labeled = labels >= 0
    y = (labels == LABEL_CANOPY).astype(int)
    n_pos = int(y[labeled].sum())
    if n_pos == 0:
        return np.zeros(len(x), dtype=bool)
    model = xgb.XGBClassifier(**canopy._XGB_PARAMS,
                              scale_pos_weight=(y[labeled] == 0).sum() / n_pos)
    model.fit(x[labeled], y[labeled])
    return model.predict_proba(x)[:, 1] > threshold


def cross_validate(df: pd.DataFrame, x: pd.DataFrame, labels: np.ndarray,
                   config: CanopyConfig) -> dict:
    """Spatial (y-strip) CV within the bootstrap's own labels, as train_canopy.py."""
    labeled = np.flatnonzero(labels >= 0)
    y = (labels[labeled] == LABEL_CANOPY).astype(int)
    xl = x.iloc[labeled].reset_index(drop=True)
    f1s, aucs = [], []
    for tr, va in spatial_cv_split(df.iloc[labeled].reset_index(drop=True), config.n_folds):
        model = xgb.XGBClassifier(**canopy._XGB_PARAMS,
                                  scale_pos_weight=(y[tr] == 0).sum() / max(y[tr].sum(), 1))
        model.fit(xl.iloc[tr], y[tr])
        proba = model.predict_proba(xl.iloc[va])[:, 1]
        f1s.append(f1_score(y[va], proba > config.threshold, average="macro"))
        aucs.append(roc_auc_score(y[va], proba))
    return {"cv_macro_f1": float(np.mean(f1s)), "cv_auc": float(np.mean(aucs)),
            "cv_f1_per_fold": [round(float(v), 4) for v in f1s]}


# ── measurements ─────────────────────────────────────────────────────────

def elevation_bands(z: np.ndarray, config: CanopyConfig) -> dict[str, np.ndarray]:
    return {
        f"canopy band z > {config.z_canopy_min}": z > config.z_canopy_min,
        f"transition {TRANSITION_Z_MIN} < z <= {config.z_canopy_min}":
            (z > TRANSITION_Z_MIN) & (z <= config.z_canopy_min),
        f"gap {config.z_clear_max} < z <= {TRANSITION_Z_MIN}":
            (z > config.z_clear_max) & (z <= TRANSITION_Z_MIN),
        f"clear band z <= {config.z_clear_max}": z <= config.z_clear_max,
    }


def label_table(labels: np.ndarray, reference_pred: np.ndarray) -> dict:
    """Per label source: count and share the reference model calls canopy."""
    return {LABEL_NAMES[k]: {"n": int((labels == k).sum()),
                             "reference_canopy_share": round(float(reference_pred[labels == k].mean()), 4)}
            for k in LABEL_NAMES if (labels == k).any()}


def agreement(pred: np.ndarray, reference: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    out = {"agreement": round(float((pred == reference).mean()), 4),
           "canopy_fraction": round(float(pred.mean()), 4),
           "reference_canopy_fraction": round(float(reference.mean()), 4),
           "recall_of_reference_canopy": round(float(pred[reference].mean()), 4),
           "kept_reference_clear": round(float((~pred[~reference]).mean()), 4),
           "n_reference_canopy_missed": int((reference & ~pred).sum()),
           "n_extra_canopy": int((pred & ~reference).sum())}
    out["by_band"] = {name: {"n": int(m.sum()), "canopy_share": round(float(pred[m].mean()), 4),
                             "reference_share": round(float(reference[m].mean()), 4)}
                      for name, m in masks.items()}
    return out


def characterise(df: pd.DataFrame, groups: dict[str, np.ndarray]) -> dict:
    """Median feature values per group of points, and how clumped each group is."""
    cells = (np.floor(df["x"] / CELL_SUMMARY_M).astype(np.int64) * 1_000_003
             + np.floor(df["y"] / CELL_SUMMARY_M).astype(np.int64)).to_numpy()
    out = {}
    for name, m in groups.items():
        if not m.any():
            continue
        share = pd.Series(m).groupby(cells).mean()
        out[name] = {"n": int(m.sum()),
                     "median": {c: round(float(df.loc[m, c].median()), 3) for c in CHARACTERISE_COLS},
                     "height_above_ref_p5_25_50_75_95":
                         np.percentile(df.loc[m, "height_above_ref"], [5, 25, 50, 75, 95]).round(2).tolist(),
                     "z_p5_50_95": np.percentile(df.loc[m, "z"], [5, 50, 95]).round(2).tolist(),
                     f"cells_{CELL_SUMMARY_M:g}m_touched": int((share > 0).sum()),
                     f"cells_{CELL_SUMMARY_M:g}m_majority": int((share > 0.5).sum())}
    return out


def merge_final(reconstructed: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """canopy.merge(): canopy overrides land and uncertain, never water."""
    state = SimpleNamespace(reconstructed_label=reconstructed, canopy_pred=pred.astype(np.int8),
                            metrics={})
    return canopy.merge(state).final_label


def merge_impact(final_a: np.ndarray, final_b: np.ndarray) -> dict:
    """What a change of canopy bootstrap can do to the scored output."""
    water_a, water_b = np.isin(final_a, WATER_FINAL), np.isin(final_b, WATER_FINAL)
    moved = pd.crosstab(pd.Series(final_a, name="from"), pd.Series(final_b, name="to"))
    return {"water_mask_identical": bool(np.array_equal(water_a, water_b)),
            "n_changed": int((final_a != final_b).sum()),
            "uncertain_to_canopy": int(((final_a == FINAL_UNCERTAIN) & (final_b == FINAL_CANOPY)).sum()),
            "canopy_to_uncertain": int(((final_a == FINAL_CANOPY) & (final_b == FINAL_UNCERTAIN)).sum()),
            "transitions": {f"{i}->{j}": int(moved.loc[i, j]) for i in moved.index
                            for j in moved.columns if i != j and moved.loc[i, j] > 0}}


# ── Pielach ──────────────────────────────────────────────────────────────

def labels_for(df: pd.DataFrame, state: SimpleNamespace, config: CanopyConfig) -> np.ndarray:
    return canopy._make_labels(df, state, config)


def diagnose_bands(df: pd.DataFrame, state: SimpleNamespace, shipped: pd.DataFrame,
                   zones: CanopyConfig) -> tuple[dict, np.ndarray]:
    """What the elevation bands label, how pure that is, and what is left without them."""
    labels = labels_for(df, state, zones)
    if not np.array_equal(labels, shipped["label_src"].to_numpy()):
        raise ValueError("library z-band labels do not reproduce the shipped label_src")
    ref = shipped["pred"].to_numpy().astype(bool)
    z, height = df["z"].to_numpy(), df["height_above_ref"].to_numpy()
    canopy_band = z > zones.z_canopy_min
    no_bands = labels.copy()
    no_bands[np.isin(labels, (LABEL_CLEAR, LABEL_CANOPY))] = LABEL_UNLABELLED
    report = {
        "labels_reproduce_shipped_label_src": True,
        "label_table": label_table(labels, ref),
        "bands_vs_shipped_model": {n: {"n": int(m.sum()), "shipped_canopy_share": round(float(ref[m].mean()), 4)}
                                   for n, m in elevation_bands(z, zones).items()},
        "share_of_positives_from_canopy_band": round(float(canopy_band[labels == LABEL_CANOPY].mean()), 4),
        "share_of_negatives_from_clear_band": round(float(
            (labels == LABEL_CLEAR).sum() / np.isin(labels, (LABEL_CLEAR, LABEL_SURFACE_NEG, LABEL_OPEN_SKY_NEG)).sum()), 4),
        "without_bands": {"n_positive": int((no_bands == LABEL_CANOPY).sum()),
                          "n_negative": int(np.isin(no_bands, (LABEL_SURFACE_NEG, LABEL_OPEN_SKY_NEG)).sum()),
                          "consequence": "no positive labels: fit() short-circuits to no canopy"},
        "canopy_band_height_above_ref_p1_5_10_50": np.percentile(height[canopy_band], [1, 5, 10, 50]).round(2).tolist(),
        "canopy_band_share_below_probe_height": round(float((height[canopy_band] <= zones.probe_height_m).mean()), 4),
        "clear_band_height_above_ref_p50_90_99": np.percentile(height[z <= zones.z_clear_max], [50, 90, 99]).round(2).tolist(),
    }
    return report, labels


def candidate_rules(df: pd.DataFrame, ref: np.ndarray, zones: CanopyConfig) -> dict:
    """Elevation-free seed rules, their purity against the shipped calls and coverage of the bands."""
    z, h = df["z"].to_numpy(), df["height_above_ref"].to_numpy()
    multi = df["n_echoes"].to_numpy() > 1
    canopy_band = z > zones.z_canopy_min
    rules = {f"positive: height > {hh:g} m": h > hh for hh in SWEEP_HEIGHTS_M}
    rules |= {f"positive: height > {hh:g} m and multi-echo pulse": (h > hh) & multi for hh in (2.0, 3.0)}
    rules |= {f"negative: height < -{zones.surface_tol_m:g} m": h < -zones.surface_tol_m,
              "negative: open-sky-low": canopy._open_sky_low_mask(df, zones)}
    return {name: {"n": int(m.sum()), "shipped_canopy_share": round(float(ref[m].mean()), 4),
                   "covers_canopy_band": round(float(m[canopy_band].mean()), 4),
                   "covers_clear_band": round(float(m[z <= zones.z_clear_max].mean()), 4)}
            for name, m in rules.items()}


def compare_labels(zone_labels: np.ndarray, struct_labels: np.ndarray) -> dict:
    """Label-for-label cross-table of the two bootstraps' seeds."""
    table = pd.crosstab(pd.Series(zone_labels, name="zones"), pd.Series(struct_labels, name="structure"))
    both = (zone_labels >= 0) & (struct_labels >= 0)
    same = (zone_labels == LABEL_CANOPY) == (struct_labels == LABEL_CANOPY)
    return {"crosstab": {f"{i}|{j}": int(table.loc[i, j]) for i in table.index for j in table.columns},
            "n_labelled_by_both": int(both.sum()),
            "canopy_vs_not_agreement_where_both_label": round(float(same[both].mean()), 4)}


def sweep(df: pd.DataFrame, state: SimpleNamespace, x: pd.DataFrame, ref: np.ndarray,
          structure: CanopyConfig) -> dict:
    """Agreement with the shipped calls across positive cut-offs (not used to choose)."""
    out = {}
    for hh in SWEEP_HEIGHTS_M:
        config = dataclasses.replace(structure, probe_height_m=hh)
        pred = fit_predict(x, labels_for(df, state, config), config.threshold)
        out[f"{hh:g}"] = {"agreement": round(float((pred == ref).mean()), 4),
                          "canopy_fraction": round(float(pred.mean()), 4),
                          "recall_of_shipped_canopy": round(float(pred[ref].mean()), 4)}
        print(f"  sweep height > {hh:g} m: {out[f'{hh:g}']}", flush=True)
    return out


def run_pielach(args: argparse.Namespace) -> tuple[dict, dict]:
    zones = CanopyConfig()
    structure = CanopyConfig(bootstrap=CANOPY_BOOTSTRAP_STRUCTURE)
    df, state, shipped = load_pielach()
    ref = shipped["pred"].to_numpy().astype(bool)
    x = feature_matrix(df)
    masks = elevation_bands(df["z"].to_numpy(), zones)

    print("diagnosis", flush=True)
    report, zone_labels = diagnose_bands(df, state, shipped, zones)
    report["candidate_rules"] = candidate_rules(df, ref, zones)
    struct_labels = labels_for(df, state, structure)
    report["structure_labels"] = label_table(struct_labels, ref)
    report["seed_comparison"] = compare_labels(zone_labels, struct_labels)

    print("fits", flush=True)
    pred_zones = fit_predict(x, zone_labels, zones.threshold)
    pred_struct = fit_predict(x, struct_labels, structure.threshold)
    report["zones_refit_vs_shipped"] = agreement(pred_zones, ref, masks)
    report["structure_vs_shipped"] = agreement(pred_struct, ref, masks)
    report["structure_vs_zones_refit"] = agreement(pred_struct, pred_zones, masks)
    report["disagreements"] = characterise(df, {
        "shipped canopy, structure clear": ref & ~pred_struct,
        "shipped clear, structure canopy": ~ref & pred_struct,
        "both canopy": ref & pred_struct,
        "both clear, above clear band": ~ref & ~pred_struct & (df["z"].to_numpy() > zones.z_clear_max)})

    print("cross-validation", flush=True)
    report["cv"] = {"zones": cross_validate(df, x, zone_labels, zones),
                    "structure": cross_validate(df, x, struct_labels, structure)}

    shipped_final = shipped["final_label"].to_numpy()
    zone_final = merge_final(state.reconstructed_label, pred_zones)
    report["merge"] = {
        "zones_refit_reproduces_shipped_final": bool(np.array_equal(zone_final, shipped_final)),
        "shipped_to_structure": merge_impact(shipped_final, merge_final(state.reconstructed_label, pred_struct)),
        "shipped_to_no_canopy": merge_impact(shipped_final, state.reconstructed_label)}
    if args.sweep:
        print("sensitivity sweep", flush=True)
        report["sweep_positive_height"] = sweep(df, state, x, ref, structure)
    views = {"df": df, "zones_labels": zone_labels, "struct_labels": struct_labels,
             "pred_ship": ref, "pred_struct": pred_struct}
    return report, views


# ── Inn ──────────────────────────────────────────────────────────────────

def run_inn() -> dict:
    """The stage on Inn under both bootstraps, from each test-set fit's replayed geometry."""
    import ablate_models as ab
    import diagnose_inn_margin as dm
    import evaluate_inn_testset as ts

    ab.OUT_DIR = ts.OUT_DIR
    features = pd.read_parquet(dm.FEATURES)
    out = {}
    for spec in ts.FITS:
        cloud = ab.mt.raw_cloud(spec.site)
        config = ab.build_config(spec, cloud)
        state = dm.replay_geometry(spec, features, config)
        state.cloud = cloud
        out[spec.name] = inn_fit_report(spec, state, config.canopy)
        print(f"  {spec.name}: {json.dumps(out[spec.name], default=float)}", flush=True)
    return out


def inn_fit_report(spec, state, zones: CanopyConfig) -> dict:
    df = canopy.build_canopy_features(state, zones)
    present, frac = canopy._canopy_present(df, zones)
    saved_final = np.load(spec.dir / "fit.npz")["final_label"]
    report = {"canopy_present": present, "frac_above_probe": round(frac, 5),
              "min_canopy_frac": zones.min_canopy_frac,
              "z_canopy_min_rebased": zones.z_canopy_min, "z_clear_max_rebased": zones.z_clear_max}
    if not present:
        return report
    x = feature_matrix(df)
    structure = dataclasses.replace(zones, bootstrap=CANOPY_BOOTSTRAP_STRUCTURE)
    zone_labels, struct_labels = labels_for(df, state, zones), labels_for(df, state, structure)
    pred_zones = fit_predict(x, zone_labels, zones.threshold)
    pred_struct = fit_predict(x, struct_labels, structure.threshold)
    zone_final = merge_final(state.reconstructed_label, pred_zones)
    report |= {
        "zones_labels": label_table(zone_labels, pred_zones),
        "structure_labels": label_table(struct_labels, pred_zones),
        "structure_vs_zones": agreement(pred_struct, pred_zones, {}),
        "zones_refit_reproduces_saved_final": bool(np.array_equal(zone_final, saved_final)),
        "zones_to_structure": merge_impact(zone_final, merge_final(state.reconstructed_label, pred_struct)),
        "zones_to_no_canopy": merge_impact(zone_final, state.reconstructed_label),
        "zones_canopy_height_above_ref_p5_50_95":
            np.percentile(df.loc[pred_zones, "height_above_ref"], [5, 50, 95]).round(2).tolist(),
    }
    return report


# ── figure ───────────────────────────────────────────────────────────────

def section_figure(views: dict) -> None:
    """Pielach cross-section: each bootstrap's seed labels and its model's calls."""
    import paper_figures as pf

    pf.use_style()
    df = views["df"]
    xyz = df[["x", "y", "z"]].to_numpy()
    section = pf.Section("", SECTION_START, SECTION_END, SECTION_HALF_WIDTH_M, (0.0, 0.0))
    inside, distance = pf.section_points(xyz, section)
    seed_colour = {LABEL_UNLABELLED: pf.CONTEXT, LABEL_CLEAR: pf.BLUE, LABEL_CANOPY: pf.AQUA,
                   LABEL_SURFACE_NEG: pf.BLUE, LABEL_OPEN_SKY_NEG: pf.ORANGE}
    panels = (("A  z-band bootstrap: seed labels", views["zones_labels"], "seed"),
              ("B  structure bootstrap: seed labels", views["struct_labels"], "seed"),
              ("C  z-band model (shipped)", views["pred_ship"], "pred"),
              ("D  structure model", views["pred_struct"], "pred"))
    fig, axes = plt.subplots(2, 2, figsize=(pf.PAGE_WIDTH_IN, 4.4), sharex=True, sharey=True)
    for ax, (title, values, kind) in zip(axes.ravel(), panels):
        v = values[inside]
        colours = ([seed_colour[int(k)] for k in v] if kind == "seed"
                   else np.where(v, pf.AQUA, pf.ORANGE))
        ax.scatter(distance[inside], xyz[inside, 2], s=pf.SECTION_POINT_SIZE, c=colours,
                   linewidths=0, rasterized=True)
        ax.axhline(CanopyConfig().z_canopy_min, color=pf.MUTED, lw=0.6, ls="--")
        ax.axhline(CanopyConfig().z_clear_max, color=pf.MUTED, lw=0.6, ls=":")
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("distance along section (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("z (m)")
    handles = [pf.swatch(pf.AQUA, "canopy"),
               pf.swatch(pf.BLUE, "seed: not canopy (water surface, below reference, clear band)"),
               pf.swatch(pf.ORANGE, "seed: open-sky-low; model: not canopy"),
               pf.swatch(pf.CONTEXT, "seed: not labelled"),
               plt.Line2D([], [], color=pf.MUTED, lw=0.6, ls="--", label="z-band limits 263.283 / 260.1 m")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    pf.save(fig, OUT_DIR, "canopy_bootstrap_cross_section")


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inn", action="store_true", help="also replay the Inn test-set fits")
    parser.add_argument("--no-sweep", dest="sweep", action="store_false",
                        help="skip the positive-height sensitivity sweep")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report, views = run_pielach(args)
    section_figure(views)
    out = {"pielach": report}
    if args.inn:
        print("Inn", flush=True)
        out["inn"] = run_inn()
    name = "diagnosis_with_inn.json" if args.inn else "diagnosis.json"
    (OUT_DIR / name).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
