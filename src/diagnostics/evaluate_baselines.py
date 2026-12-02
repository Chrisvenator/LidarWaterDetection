"""Score the external label-free baselines once, on both sites.

    python src/diagnostics/evaluate_baselines.py

Implements ``context/baseline_protocol.md`` and nothing else: that file fixes
the baselines, their label-assignment rules, the tolerances and the scoring,
and it was committed before this script ran. Do not edit either after a score
exists.

Needs no fit. Pielach is scored on the reference matches already on disk,
Inn on the no-look strata of ``context/inn_testset_protocol.md`` using the
saved per-point labels of the recorded runs. Writes
``runs/baselines/baseline_results.json`` and ``baseline_tables.txt``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "diagnostics"))

import audit_pielach_validation as pv                                   # noqa: E402
import evaluate_inn_testset as ts                                       # noqa: E402
import measure_transfer as mt                                           # noqa: E402
from lidarwater.config import WCN_SCALAR_FEATURES                       # noqa: E402

OUT_DIR = ROOT / "runs" / "baselines"
WSM_TIF = ROOT / "data" / "Pielach" / "mandlburger_pielach_2024" / "Pielach_20241024_WSM.tif"
PIELACH_CLOUD = ROOT / "data" / "Pielach" / "point_cloud_df.txt"
PIELACH_GRIDS = ROOT / "data_processed" / "waveform_grids_norm.npy"
PIELACH_FEATURES = ROOT / "data_processed" / "features_v9.csv"
INN_CACHE = ROOT / "runs" / "inn_testset" / "cache" / "inn_derived"
INN_FITS = ("inn_unified_seed42_rep0", "inn_unified_seed43_rep0")

WSM_NODATA_MIN = 1e30          # the raster stores no-data as ~3.4e38
B1_TOLERANCES_M = (0.00, 0.30)  # protocol section 3: B1a, B1b
B1_PRIMARY_M = 0.30
GMM_COMPONENTS = 2
KMEANS_CLUSTERS = 2
KMEANS_SUBSAMPLE = 50_000
KMEANS_INIT = 10
DBSCAN_EPS_M = 1.0
DBSCAN_MIN_SAMPLES = 10
SEED = 42
XGB_PARAMS = dict(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, eval_metric="logloss", random_state=SEED,
                  n_jobs=-1, verbosity=0)

B1A, B1B = f"B1a WSM, tol {B1_TOLERANCES_M[0]:.2f} m", f"B1b WSM, tol {B1_TOLERANCES_M[1]:.2f} m"
B2A, B2B = "B2a GMM labels", "B2b GMM labels + our XGBoost head"
B3A, B3B = "B3a k-means waveform", "B3b k-means + DBSCAN"
OURS = "our pipeline (recorded)"
SCALARS = WCN_SCALAR_FEATURES + ("reflectance_dB",)   # as derive_site_config appends it


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

def wsm_water(utm_xy: np.ndarray, z: np.ndarray, tol_m: float) -> np.ndarray:
    """B1: water where z <= published water surface + tol; no cell -> land."""
    with rasterio.open(WSM_TIF) as src:
        grid = src.read(1)
        rows, cols = (np.asarray(v) for v in rowcol(src.transform, utm_xy[:, 0], utm_xy[:, 1]))
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    safe = (np.clip(rows, 0, grid.shape[0] - 1), np.clip(cols, 0, grid.shape[1] - 1))
    surface = np.where(inside, grid[safe], np.inf)
    has_value = inside & (surface < WSM_NODATA_MIN)
    return (has_value & (z <= surface + tol_m)).astype(np.int8)


def lower_z_component(labels: np.ndarray, z: np.ndarray, n_groups: int) -> np.ndarray:
    """Label-free assignment: the group with the lower median z is water."""
    medians = [np.median(z[labels == g]) if (labels == g).any() else np.inf
               for g in range(n_groups)]
    return (labels == int(np.argmin(medians))).astype(np.int8)


def gmm_water(z: np.ndarray, reflectance: np.ndarray) -> np.ndarray:
    """B2a: two-component GMM on standardised elevation and reflectance."""
    features = np.column_stack([z, reflectance])
    standardised = (features - features.mean(axis=0)) / features.std(axis=0)
    model = GaussianMixture(n_components=GMM_COMPONENTS, covariance_type="full",
                            random_state=SEED)
    return lower_z_component(model.fit_predict(standardised), z, GMM_COMPONENTS)


def xgb_on_labels(scalars: np.ndarray, water: np.ndarray) -> np.ndarray:
    """B2b: our own head, trained on the baseline's labels instead of ours."""
    n_water, n_land = int(water.sum()), int((water == 0).sum())
    model = xgb.XGBClassifier(scale_pos_weight=round(n_land / max(n_water, 1), 3), **XGB_PARAMS)
    model.fit(scalars, water)
    return (model.predict_proba(scalars)[:, 1] >= 0.5).astype(np.int8)


def kmeans_water(grids: np.ndarray, z: np.ndarray) -> np.ndarray:
    """B3a: k-means on the normalised waveform, fitted on a subsample."""
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(grids), size=min(KMEANS_SUBSAMPLE, len(grids)), replace=False)
    model = KMeans(n_clusters=KMEANS_CLUSTERS, n_init=KMEANS_INIT, random_state=SEED)
    model.fit(np.asarray(grids[np.sort(sample)], dtype=np.float32))
    return lower_z_component(model.predict(np.asarray(grids, dtype=np.float32)),
                             z, KMEANS_CLUSTERS)


def dbscan_cleanup(water: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """B3b: flip the points DBSCAN calls noise within their own class."""
    out = water.copy()
    for value in (0, 1):
        members = np.flatnonzero(water == value)
        if members.size < DBSCAN_MIN_SAMPLES:
            continue
        found = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit(xy[members])
        out[members[found.labels_ == -1]] = 1 - value
    return out


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def pielach_inputs() -> dict:
    """The reference matches, joined to the cloud row each one came from."""
    cloud = pd.read_csv(PIELACH_CLOUD, index_col=0).rename(
        columns={"_riegl.reflectance": "reflectance_dB"})
    matches = pd.read_csv(pv.TABLES / "per_point_matches.csv")
    offset = json.loads(pv.REGISTRATION.read_text())
    local = matches[["utm_x", "utm_y", "z"]].to_numpy() - [offset["dx"], offset["dy"], 0.0]
    row = cKDTree(cloud[["x", "y", "z"]].to_numpy()).query(local)[1]
    features = pd.read_csv(PIELACH_FEATURES)
    scalars = np.column_stack([features[list(WCN_SCALAR_FEATURES)].to_numpy(),
                               cloud["reflectance_dB"].to_numpy()])
    return {"matches": matches, "cloud": cloud, "row": row, "scalars": scalars,
            "grids": np.load(PIELACH_GRIDS, mmap_mode="r")}


def inn_inputs() -> dict:
    """The saved per-point labels of the recorded fits, plus cached features."""
    features = pd.read_parquet(INN_CACHE / "features.parquet")
    methods = {fit: dict(np.load(ROOT / "runs" / "inn_testset" / fit / ts.METHODS_FILE,
                                 allow_pickle=False)) for fit in INN_FITS}
    xyz = methods[INN_FITS[0]]["xyz"]
    return {"features": features, "methods": methods, "xyz": xyz,
            "scalars": features[list(SCALARS)].to_numpy(),
            "grids": np.load(INN_CACHE / "waveform_grids_norm.npy", mmap_mode="r")}


def pielach_predictions(data: dict) -> dict[str, np.ndarray]:
    """Each baseline, evaluated on the matched points only."""
    matches, row = data["matches"], data["row"]
    cloud, z = data["cloud"], data["cloud"]["z"].to_numpy()
    utm_xy, utm_z = matches[["utm_x", "utm_y"]].to_numpy(), matches["z"].to_numpy()
    gmm = gmm_water(z, cloud["reflectance_dB"].to_numpy())
    kmeans = kmeans_water(data["grids"], z)
    full = {B2A: gmm, B2B: xgb_on_labels(data["scalars"], gmm), B3A: kmeans,
            B3B: dbscan_cleanup(kmeans, cloud[["x", "y"]].to_numpy())}
    at_match = {name: values[row] for name, values in full.items()}
    at_match.update({name: wsm_water(utm_xy, utm_z, tol)
                     for name, tol in zip((B1A, B1B), B1_TOLERANCES_M)})
    at_match[OURS] = (matches["our_water"].to_numpy() == 1).astype(np.int8)
    return at_match


def inn_predictions(data: dict) -> dict[str, np.ndarray]:
    """Each baseline on the whole Inn cloud; B1 has no Inn equivalent."""
    features, z = data["features"], data["features"]["z"].to_numpy()
    gmm = gmm_water(z, features["reflectance_dB"].to_numpy())
    kmeans = kmeans_water(data["grids"], z)
    return {B2A: gmm, B2B: xgb_on_labels(data["scalars"], gmm), B3A: kmeans,
            B3B: dbscan_cleanup(kmeans, features[["x", "y"]].to_numpy())}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def pielach_blocks(matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cells = np.floor(matches[["utm_x", "utm_y"]].to_numpy() / pv.BLOCK_SIZE_M).astype(np.int64)
    blocks = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    draws = np.random.default_rng(pv.SEED).integers(0, blocks.max() + 1,
                                                    (pv.N_BOOTSTRAP, blocks.max() + 1))
    return blocks, draws


def pielach_score(water: np.ndarray, ref_water: np.ndarray, blocks: np.ndarray,
                  draws: np.ndarray) -> dict:
    """F1 as in section 11, with the block-bootstrap samples kept for pairing."""
    ours, ref = water == 1, ref_water == 1
    per_point = np.column_stack([ours & ref, ours & ~ref, ~ours & ref])
    per_block = np.zeros((blocks.max() + 1, 3))
    np.add.at(per_block, blocks, per_point)
    tp, fp, fn = (int(v) for v in per_point.sum(axis=0))
    tn = int(len(water) - tp - fp - fn)
    samples = pv.f1_from_tallies(per_block[draws].sum(axis=1))
    return {"n": int(len(water)), "n_blocks": int(len(per_block)), "metric": "F1",
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "water_recall": tp / (tp + fn), "land_recall": tn / (tn + fp),
            "value": float(pv.f1_from_tallies(np.array([tp, fp, fn]))),
            "value_ci95": mt.interval(samples), ts.SAMPLES: samples}


def score_pielach(data: dict, predictions: dict[str, np.ndarray]) -> list[dict]:
    ref_water = data["matches"]["ref_water"].to_numpy()
    blocks, draws = pielach_blocks(data["matches"])
    return [{"site": "Pielach", "stratum": "reference matches", "method": name,
             **pielach_score(values, ref_water, blocks, draws)}
            for name, values in predictions.items()]


def score_inn(data: dict, predictions: dict[str, np.ndarray]) -> list[dict]:
    strata = ts.build_strata(data["xyz"])
    rows = []
    for fit, methods in data["methods"].items():
        given = dict(predictions)
        given[OURS] = methods[ts.PIPELINE_OFF]
        rows += [{"site": "Inn", "fit": fit, "stratum": stratum, "method": name,
                  **ts.score(values[ref.labels.idx], ref, ts.STRICT)}
                 for stratum, ref in strata.items()
                 for name, values in given.items()]
    return rows


def paired(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Each baseline minus our recorded pipeline, on the same block draws."""
    table = {tuple(r[k] for k in keys) + (r["method"],): r for r in rows}
    out = []
    for key, row in table.items():
        if row["method"] == OURS:
            continue
        ours = table[key[:-1] + (OURS,)]
        out.append({**{k: row[k] for k in keys}, "contrast": f"{row['method']}  minus  {OURS}",
                    "method": row["method"], "metric": row["metric"], "n": row["n"],
                    "n_blocks": row["n_blocks"], "baseline": row["value"], "ours": ours["value"],
                    "value": row["value"] - ours["value"],
                    "value_ci95": mt.interval(row[ts.SAMPLES] - ours[ts.SAMPLES])})
    return out


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def plain(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != ts.SAMPLES} for row in rows]


def interval_text(row: dict) -> str:
    if "value_ci95" not in row or row["stratum"] in ts.COUNT_ONLY:
        return f"{row['value']:.3f}"
    low, high = row["value_ci95"]
    return f"{row['value']:.3f} [{low:.3f}, {high:.3f}]"


def table_text(rows: list[dict], title: str, group: str) -> str:
    lines = [title, "=" * len(title)]
    for value in dict.fromkeys(row[group] for row in rows):
        lines.append(f"\n{value}")
        for row in (r for r in rows if r[group] == value):
            label = row.get("contrast", row["method"])
            lines.append(f"  {label:42s} {row['metric']:16s} {interval_text(row)}"
                         f"   n={row['n']} blocks={row['n_blocks']}")
    return "\n".join(lines) + "\n"


def write_outputs(results: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "baseline_results.json").write_text(json.dumps(results, indent=2, default=float))
    text = "".join([
        table_text(results["pielach"], "Pielach, reference matches (F1)", "stratum"),
        "\n", table_text(results["pielach_paired"], "Pielach, paired", "stratum"),
        "\n", table_text([r for r in results["inn"] if r["fit"] == INN_FITS[0]],
                         f"Inn strata, strict, {INN_FITS[0]}", "stratum"),
        "\n", table_text([r for r in results["inn_paired"] if r["fit"] == INN_FITS[0]],
                         f"Inn paired, {INN_FITS[0]}", "stratum"),
        "\n", table_text([r for r in results["inn"] if r["fit"] == INN_FITS[1]],
                         f"Inn strata, strict, {INN_FITS[1]}", "stratum"),
    ])
    (OUT_DIR / "baseline_tables.txt").write_text(text)
    print(text)


def main() -> int:
    pielach, inn = pielach_inputs(), inn_inputs()
    pielach_rows = score_pielach(pielach, pielach_predictions(pielach))
    inn_rows = score_inn(inn, inn_predictions(inn))
    results = {
        "protocol": "context/baseline_protocol.md",
        "b1_primary_tolerance_m": B1_PRIMARY_M,
        "pielach": plain(pielach_rows),
        "pielach_paired": plain(paired(pielach_rows, ("site", "stratum"))),
        "inn": plain(ts.drop_intervals(inn_rows)),
        "inn_paired": plain(ts.drop_intervals(paired(inn_rows, ("site", "fit", "stratum")))),
    }
    write_outputs(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
