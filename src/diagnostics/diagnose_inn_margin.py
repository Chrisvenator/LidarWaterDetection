"""Why does the pipeline call the 36 bright shallow Inn points land?

    python src/diagnostics/diagnose_inn_margin.py

Diagnosis only: nothing is fitted, changed or re-scored. Stratum E of the
no-look test (``geometry-water``, 36 points the author believes lie under a
few centimetres of water at the bank) is read back out of the two saved
fits of ``runs/inn_testset``. The geometry stage is replayed on each fit's
own probabilities, which reproduces its labels exactly and exposes what the
fit did not save: the footprint, the local surface and the ensemble vote.

Each point is then put on the branch of ``surface.classify_points`` that
decided it, so the question "is this the same 0.5 ``deep_proba`` guard as on
Pielach" (``paper_context.md`` section 11 Q5) has a count for an answer.

Writes ``paper/tables/inn_stratum_E_diagnosis.json`` and ``.csv``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ablate_models as ab                                              # noqa: E402
import evaluate_inn_testset as ts                                       # noqa: E402
from lidarwater import PipelineConfig                                   # noqa: E402
from lidarwater._stages import surface                                  # noqa: E402
from lidarwater.types import PipelineState, PointCloud                  # noqa: E402

OUT_DIR = ROOT / "paper" / "tables"
OUT_NAME = "inn_stratum_E_diagnosis"
FEATURES = ts.OUT_DIR / "cache" / "inn_derived" / "features.parquet"
CONFIG_KEYS = ("water_tol_m", "fallback_tol_m")

# The branch of surface.classify_points that decided a point.
OUTSIDE_LAND = "outside footprint, both heads say land"
OUTSIDE_OTHER = "outside footprint, a head says water -> uncertain"
ABOVE_SURFACE = "inside footprint, above surface + tolerance -> land"
VETO = "inside footprint, at or under the surface, both heads say land (the 0.5 guard)"
SPLIT = "inside footprint, near the surface, heads disagree -> uncertain"
ACCEPTED = "inside footprint, accepted as water"
MEDIAN_COLUMNS = ("z", "z_minus_level", "reflectance_dB", "wcn_proba", "wcn_xgb_proba",
                  "z_above_surface", "n_peaks", "energy_concentration")


def cloud_stub(features: pd.DataFrame) -> PointCloud:
    """The geometry stage reads features only; it needs no waveforms."""
    empty = np.array([], dtype=np.float32)
    return PointCloud(xyz=features[["x", "y", "z"]].to_numpy(dtype=np.float64),
                      reflectance_db=features["reflectance_dB"].to_numpy(),
                      waveform_times=empty.astype(np.int32), waveform_amps=empty,
                      waveform_offsets=np.zeros(len(features) + 1, dtype=np.int64))


def replay_geometry(spec: ab.FitSpec, features: pd.DataFrame,
                    config: PipelineConfig) -> PipelineState:
    """Re-run the geometry stage on the fit's saved probabilities and check
    that it gives back the fit's own geometry labels."""
    fit = np.load(spec.dir / "fit.npz")
    state = PipelineState(cloud=cloud_stub(features), features=features,
                          wcn_proba=fit["wcn_proba"], wcn_xgb_proba=fit["wcn_xgb_proba"])
    surface.run(state, config.surface, geometry_only=True)
    if not np.array_equal(state.reconstructed_label, fit["reconstructed_label"]):
        raise ValueError(f"{spec.name}: geometry replay does not reproduce the saved labels")
    return state


def tolerance(state: PipelineState, features: pd.DataFrame,
              config: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-point headroom above the surface (and the height above it), as
    classify_points applies it:
    wider where the surface cell was plane-filled rather than measured. The
    stage does not keep that mask, so it is recovered from the labels: an
    in-footprint point above ``water_tol_m`` that was not forced to land can
    only have had the wider tolerance."""
    z_above = features["z"].to_numpy() - state.local_surface_z
    wide = max(config.surface.water_tol_m, config.surface.fallback_tol_m)
    forced_land_everywhere = (state.in_footprint & (z_above > config.surface.water_tol_m)
                              & (z_above <= wide))
    narrow = forced_land_everywhere & (state.merged_label == surface.LABEL_LAND)
    return np.where(narrow, config.surface.water_tol_m, wide), z_above


def branch(state: PipelineState, z_above: np.ndarray, tol: np.ndarray) -> np.ndarray:
    ensemble = surface._ensemble_from_probas(state.wcn_xgb_proba, state.wcn_proba)
    inside, land = state.in_footprint, ensemble == surface.LABEL_LAND
    under = z_above <= tol
    return np.select(
        [~inside & land, ~inside, inside & ~under, inside & land,
         inside & (state.merged_label == surface.LABEL_UNCERTAIN)],
        [OUTSIDE_LAND, OUTSIDE_OTHER, ABOVE_SURFACE, VETO, SPLIT], ACCEPTED)


def point_table(spec: ab.FitSpec, idx: np.ndarray, features: pd.DataFrame,
                config: PipelineConfig) -> pd.DataFrame:
    state = replay_geometry(spec, features, config)
    methods = np.load(spec.dir / ts.METHODS_FILE)
    tol, z_above = tolerance(state, features, config)
    table = features.iloc[idx][["x", "y", "z", "reflectance_dB", "n_peaks",
                                "energy_concentration"]].copy()
    table["z_minus_level"] = table.z - float(methods["water_level_z"])
    table["wcn_proba"] = state.wcn_proba[idx]
    table["wcn_xgb_proba"] = state.wcn_xgb_proba[idx]
    table["in_footprint"] = state.in_footprint[idx]
    table["z_above_surface"] = z_above[idx]
    table["tolerance_m"] = tol[idx]
    table["bootstrap_label"] = methods[ts.BOOTSTRAP][idx]
    table["geometry_label"] = state.merged_label[idx]
    table["final_label"] = methods[ts.PIPELINE_OFF][idx]
    table["final_label_flags_on"] = methods[ts.PIPELINE_ON][idx]
    table["branch"] = branch(state, z_above, tol)[idx]
    table.insert(0, "fit", spec.name)
    return table


def summarise(table: pd.DataFrame) -> dict:
    land = table[table.final_label == ts.LAND]
    return {
        "n": len(table),
        "final_label_counts": table.final_label.value_counts().to_dict(),
        "bootstrap_label_counts": table.bootstrap_label.value_counts().to_dict(),
        "branch_counts": table.branch.value_counts().to_dict(),
        "branch_counts_among_called_land": land.branch.value_counts().to_dict(),
        "in_footprint": int(table.in_footprint.sum()),
        "wcn_proba_below_0.5": int((table.wcn_proba < 0.5).sum()),
        "xgb_proba_below_0.5": int((table.wcn_xgb_proba < 0.5).sum()),
        "both_heads_below_0.5": int(((table.wcn_proba < 0.5)
                                     & (table.wcn_xgb_proba < 0.5)).sum()),
        "under_surface_plus_tolerance": int((table.z_above_surface <= table.tolerance_m).sum()),
        "median": table[list(MEDIAN_COLUMNS)].median().to_dict(),
        "quartiles_wcn_proba": table.wcn_proba.quantile([0.25, 0.5, 0.75]).tolist(),
        "max_wcn_proba_among_called_land": float(land.wcn_proba.max()),
    }


def main() -> int:
    ab.OUT_DIR = ts.OUT_DIR       # FitSpec.dir reads this global
    features = pd.read_parquet(FEATURES)
    xyz = features[["x", "y", "z"]].to_numpy(dtype=np.float64)
    idx = ts.build_strata(xyz)[ts.STRATUM_SHALLOW].labels.idx
    report, tables = {}, []
    for spec in ts.FITS:
        cloud = ab.mt.raw_cloud(spec.site)
        config = ab.build_config(spec, cloud)
        table = point_table(spec, idx, features, config)
        tables.append(table)
        report[spec.name] = {**summarise(table),
                             **{key: getattr(config.surface, key) for key in CONFIG_KEYS}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(OUT_DIR / f"{OUT_NAME}.csv", index=False, float_format="%.4f")
    (OUT_DIR / f"{OUT_NAME}.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
