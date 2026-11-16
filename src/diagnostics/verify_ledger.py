"""Re-measure the label-free magnitudes quoted in CLAUDE.md and the ledger.

    python src/diagnostics/verify_ledger.py

Nothing here fits a model or reads a test label. It measures, on the raw
clouds, the feature caches and the saved fit of ``runs/inn_testset``:

* the two site profiles (``derive_site_config``);
* the five failure-mode magnitudes of CLAUDE.md "Running on a Different
  Survey" (energy capture, energy gate, RANSAC candidates, noise pedestal,
  invented bed);
* the reflectance-histogram and flatness figures of the bootstrap paragraph,
  on the 65 picked Inn points they were first quoted on;
* whether the shipped Pielach v6 checkpoint loads in the library.

Where the original measurement's exact setup is not recorded, every
plausible variant is reported side by side rather than one being picked.
Writes ``paper/tables/ledger_checks.json``.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ablate_models as ab                                              # noqa: E402
import audit_inn_labels as au                                           # noqa: E402
import evaluate_inn_testset as ts                                       # noqa: E402
import measure_transfer as mt                                           # noqa: E402
from lidarwater import PipelineConfig, derive_site_config               # noqa: E402
from lidarwater import site as site_module                              # noqa: E402
from lidarwater._stages import autolabel, surface, wcn                  # noqa: E402
from lidarwater._stages import features as feature_stage                # noqa: E402
from lidarwater.artifacts import LocalArtifactResolver                  # noqa: E402
from lidarwater.config import (                                         # noqa: E402
    BOOTSTRAP_SURFACE,
    GRID_ORIGIN_FIRST_RETURN,
    STANDARDIZE_ARTIFACT,
    STANDARDIZE_SITE,
    BootstrapConfig,
    FeatureConfig,
)
from lidarwater.types import PipelineState, PointCloud                  # noqa: E402

OUT_PATH = ROOT / "paper" / "tables" / "ledger_checks.json"
SHIPPED_MODELS = ROOT / "models"
CANOPY_METRICS = SHIPPED_MODELS / "canopy_v1" / "metrics.json"
TESTSET_FIT = ts.FITS[0]                      # Inn, sheet bootstrap, seed 42
FEATURE_CACHES = {mt.PIELACH: ROOT / "runs" / "ablation" / "cache" / "pielach_shipped",
                  mt.INN: ts.OUT_DIR / "cache" / "inn_derived"}

REFLECTANCE_PERCENTILES = (5, 50, 95)
NOISE_PROBE_POINTS = 20_000                   # evenly spaced records for the un-gated extraction
NOISE_FEATURES = ("n_gaps", "n_clusters", "energy_ratio_late", "active_bins_ratio")
GRID_BINS = FeatureConfig().grid_size


def load_features(site: str) -> pd.DataFrame:
    return pd.read_parquet(FEATURE_CACHES[site] / "features.parquet")


# --------------------------------------------------------------------------
# Site profiles
# --------------------------------------------------------------------------

def site_profile(cloud: PointCloud) -> dict:
    """Everything the "Measured site profiles" paragraph quotes for one site."""
    config, profile = derive_site_config(cloud)
    low, mid, high = np.percentile(cloud.reflectance_db, REFLECTANCE_PERCENTILES)
    return {**dataclasses.asdict(profile),
            "reflectance_p5_db": float(low), "reflectance_p50_db": float(mid),
            "reflectance_p95_db": float(high),
            "bootstrap_method": config.bootstrap.method,
            "n_scalar": config.wcn.arch.n_scalar,
            "fallback_tol_m": config.surface.fallback_tol_m,
            "bed_reconstruction": config.surface.bed.enabled,
            "noise_gate": config.features.noise_gate}


# --------------------------------------------------------------------------
# Failure mode 1: where the grid is anchored
# --------------------------------------------------------------------------

def window_share(times: np.ndarray, amps: np.ndarray, origin: int) -> float:
    """Share of a record's summed amplitude inside the grid anchored at ``origin``."""
    inside = (times >= origin) & (times < origin + GRID_BINS)
    return float(amps[inside].sum() / amps.sum())


def energy_capture(cloud: PointCloud) -> dict:
    """Median share of record energy the 200-bin grid holds, by anchor, with
    the amplitudes as recorded and with the record's noise floor removed."""
    config = FeatureConfig(grid_origin=GRID_ORIGIN_FIRST_RETURN)
    rows = []
    for times, amps in site_module._iter_probe_waveforms(cloud, site_module.ENERGY_PROBE_WAVEFORMS):
        first_return = feature_stage._first_return_time(times, amps, config)
        signal = np.clip(amps - feature_stage._noise_floor(amps, config), 0, None)
        if signal.sum() <= 0:
            continue
        rows.append({"first_sample_raw": window_share(times, amps, int(times[0])),
                     "first_return_raw": window_share(times, amps, first_return),
                     "first_sample_above_floor": window_share(times, signal, int(times[0])),
                     "first_return_above_floor": window_share(times, signal, first_return),
                     "n_samples": len(times), "first_return_si": first_return - int(times[0]),
                     "record_span_si": int(times[-1] - times[0]),
                     "noise_floor_adc": feature_stage._noise_floor(amps, config)})
    return {"n_probe": len(rows), "median": pd.DataFrame(rows).median().to_dict()}


# --------------------------------------------------------------------------
# Failure mode 2: the fixed-window energy gate and the RANSAC candidates
# --------------------------------------------------------------------------

def probe_energy_concentration(cloud: PointCloud, config: FeatureConfig) -> np.ndarray:
    """``energy_concentration`` of the probe records exactly as
    ``site.energy_concentration_gate`` computes it (no noise gate)."""
    grids = (feature_stage._waveform_to_grid(
        times, amps, config, feature_stage._grid_origin_time(times, amps, config))
        for times, amps in site_module._iter_probe_waveforms(
            cloud, site_module.ENERGY_PROBE_WAVEFORMS))
    return np.array([g[:feature_stage.ENERGY_CONCENTRATION_BINS].sum() / g.sum()
                     for g in grids if g.sum() > 0])


def energy_gate(site: str, cloud: PointCloud, features: pd.DataFrame) -> dict:
    """Share of the cloud passing Pielach's 0.85 gate and the site's own."""
    config, profile = derive_site_config(cloud)
    gate = profile.energy_concentration_gate
    cached = features["energy_concentration"].to_numpy()
    probe = probe_energy_concentration(cloud, config.features)
    return {"site": site, "derived_gate": gate,
            "cache_pass_pielach_gate": float((cached > site_module.PIELACH_ENERGY_GATE).mean()),
            "cache_pass_derived_gate": float((cached > gate).mean()),
            "probe_pass_pielach_gate": float((probe > site_module.PIELACH_ENERGY_GATE).mean()),
            "probe_pass_derived_gate": float((probe > gate).mean()),
            "cache_max": float(cached.max()), "cache_median": float(np.median(cached)),
            "median_active_bins": float(np.median(features["active_bins_ratio"]) * GRID_BINS)}


def surface_candidates(features: pd.DataFrame, deep_proba: np.ndarray,
                       config: PipelineConfig, energy_gate_value: float) -> int:
    """How many points ``surface.build_surface_grid`` would hand to RANSAC."""
    grid = config.surface.surface_grid
    z = features["z"].to_numpy()
    return int(((deep_proba >= surface._RANSAC_CANDIDATE_CONF_MIN)
                & (z >= grid.ransac_z_lo) & (z <= grid.ransac_z_hi)
                & (features["n_peaks"].to_numpy() <= surface._RANSAC_N_PEAKS_MAX)
                & (features["energy_concentration"].to_numpy() > energy_gate_value)
                & (features["reflectance_dB"].to_numpy() < grid.ransac_reflectance_max_db)).sum())


def ransac_candidates(cloud: PointCloud, features: pd.DataFrame) -> dict:
    """RANSAC plane candidates on Inn under either gate, with the saved fit's
    WCN probabilities (the September models behind 79 / 13,481 are stale)."""
    config, profile = derive_site_config(cloud)
    deep = np.load(TESTSET_FIT.dir / "fit.npz")["wcn_proba"]
    return {"fit": TESTSET_FIT.name,
            "pielach_gate_0.85": surface_candidates(features, deep, config,
                                                    site_module.PIELACH_ENERGY_GATE),
            "derived_gate": surface_candidates(features, deep, config,
                                               profile.energy_concentration_gate)}


# --------------------------------------------------------------------------
# Failure mode 3: the noise pedestal
# --------------------------------------------------------------------------

def subsample(cloud: PointCloud, n: int) -> PointCloud:
    """Every k-th record of ``cloud`` as its own cloud."""
    picks = np.linspace(0, len(cloud) - 1, n).astype(np.int64)
    records = [cloud.waveform(int(i)) for i in picks]
    offsets = np.concatenate([[0], np.cumsum([len(t) for t, _ in records])])
    return PointCloud(xyz=cloud.xyz[picks], reflectance_db=cloud.reflectance_db[picks],
                      waveform_times=np.concatenate([t for t, _ in records]),
                      waveform_amps=np.concatenate([a for _, a in records]),
                      waveform_offsets=offsets.astype(np.int64))


def waveform_scalars(cloud: PointCloud, noise_gate: bool) -> pd.DataFrame:
    config = FeatureConfig(grid_origin=GRID_ORIGIN_FIRST_RETURN, noise_gate=noise_gate)
    scalars, grids = feature_stage._extract_all_waveforms(cloud, config)
    return pd.concat([scalars, feature_stage._waveform_shape_features(grids)], axis=1)


def noise_pedestal(cloud: PointCloud) -> dict:
    """Mean of each gap/cluster feature on Inn, in standard deviations of the
    shipped Pielach model's training statistics, without and with the gate."""
    stats = json.loads((SHIPPED_MODELS / "wcn_v9" / "wcn_stats.json").read_text())
    columns = stats["scalar_features"]
    mean = dict(zip(columns, stats["scalar_stats"]["mean"][0]))
    std = dict(zip(columns, stats["scalar_stats"]["std"][0]))
    probe = subsample(cloud, NOISE_PROBE_POINTS)
    out = {"n_probe": len(probe)}
    for gated in (False, True):
        scalars = waveform_scalars(probe, gated)
        out["gated" if gated else "ungated"] = {
            name: float((scalars[name].mean() - mean[name]) / std[name])
            for name in NOISE_FEATURES}
        out["occupied_bins_share_gated" if gated else "occupied_bins_share_ungated"] = float(
            scalars["active_bins_ratio"].mean())
    return out


def force_bed(config: PipelineConfig) -> PipelineConfig:
    """``config`` with Phase 3b switched on whatever the site's canopy share."""
    return dataclasses.replace(config, surface=dataclasses.replace(
        config.surface, bed=dataclasses.replace(config.surface.bed, enabled=True)))


def reconstructed_share(state: PipelineState, config: PipelineConfig,
                        xgb_proba: np.ndarray, deep_proba: np.ndarray) -> float:
    labels = ab.geometry_labels(state, force_bed(config), xgb_proba, deep_proba)
    return float((labels == config.surface.bed.recon_label).mean())


def shipped_model_on_inn(cloud: PointCloud, features: pd.DataFrame) -> dict:
    """The shipped Pielach WCN run on Inn under either scalar standardisation:
    the cross-site smoke test the candidate counts and the invented-bed share
    in CLAUDE.md were first measured in."""
    grids_norm = np.load(FEATURE_CACHES[mt.INN] / "waveform_grids_norm.npy")
    resolver = LocalArtifactResolver(root=SHIPPED_MODELS)
    config, profile = derive_site_config(cloud)
    out = {}
    for mode in (STANDARDIZE_ARTIFACT, STANDARDIZE_SITE):
        state = PipelineState(cloud=cloud, features=features, waveform_grids_norm=grids_norm)
        wcn.predict(state, dataclasses.replace(PipelineConfig().wcn, standardize=mode), resolver)
        deep, xgb = state.wcn_proba >= 0.5, state.wcn_xgb_proba >= 0.5
        out[mode] = {
            "wcn_water_share": float(deep.mean()), "xgb_water_share": float(xgb.mean()),
            "head_agreement": float((deep == xgb).mean()),
            "ransac_candidates_pielach_gate": surface_candidates(
                features, state.wcn_proba, config, site_module.PIELACH_ENERGY_GATE),
            "ransac_candidates_derived_gate": surface_candidates(
                features, state.wcn_proba, config, profile.energy_concentration_gate),
            "bed_reconstruction_share_if_forced": reconstructed_share(
                state, config, state.wcn_xgb_proba, state.wcn_proba)}
    return out


# --------------------------------------------------------------------------
# Failure mode 5: bed reconstruction on a site without canopy
# --------------------------------------------------------------------------

def invented_bed(cloud: PointCloud, features: pd.DataFrame) -> dict:
    """Share of Inn that Phase 3b relabels when it is forced on, with the
    saved per-site fit's probabilities."""
    config = derive_site_config(cloud)[0]
    fit = np.load(TESTSET_FIT.dir / "fit.npz")
    state = PipelineState(cloud=cloud, features=features)
    return {"fit": TESTSET_FIT.name, "enabled_by_derivation": config.surface.bed.enabled,
            "share_of_cloud_if_forced": reconstructed_share(
                state, config, fit["wcn_xgb_proba"], fit["wcn_proba"])}


# --------------------------------------------------------------------------
# Bootstrap paragraph: reflectance histogram and flatness, on the 65 points
# --------------------------------------------------------------------------

def balanced(called_water: np.ndarray, is_water: np.ndarray) -> dict:
    water, land = float(called_water[is_water].mean()), float((~called_water[~is_water]).mean())
    return {"balanced_accuracy": 0.5 * (water + land), "water_recall": water, "land_recall": land}


def reflectance_splits(features: pd.DataFrame, picked: pd.DataFrame) -> dict:
    """Otsu over every point against Otsu over coherent surface layers."""
    config = dataclasses.replace(BootstrapConfig(), method=BOOTSTRAP_SURFACE)
    reflectance = features["reflectance_dB"].to_numpy()
    idx, is_water = picked.idx.to_numpy(), picked.is_water.to_numpy()
    top, cell_reflectance, cell_of_point = autolabel._cell_surfaces(features, config)
    coherent = autolabel._sheet_coherence(top, config) < config.coherence_max_m
    usable = coherent & np.isfinite(cell_reflectance)
    all_points = autolabel._otsu(reflectance)
    labels = autolabel.create_surface_labels(features, config)
    return {
        "otsu_all_points_db": all_points,
        "otsu_all_points_on_65": balanced(reflectance[idx] < all_points, is_water),
        "otsu_surface_layers_db": autolabel._otsu(cell_reflectance[usable]),
        "surface_bootstrap_on_65": balanced(labels[idx] == 1, is_water),
        "coherent_sheet_alone_on_65": balanced(coherent[cell_of_point][idx], is_water),
        "planarity_mean_on_65": {"water": float(features["planarity"].to_numpy()[idx[is_water]].mean()),
                                 "land": float(features["planarity"].to_numpy()[idx[~is_water]].mean())},
    }


# --------------------------------------------------------------------------
# Known issue: the shipped v6 checkpoint
# --------------------------------------------------------------------------

def shipped_v6_loads() -> dict:
    """Does ``models/labeling/v6_deep.pt`` load into the library's network?"""
    import torch

    from lidarwater._models.nets import WaveformCnnNet

    stats = json.loads((SHIPPED_MODELS / "labeling" / "v6_deep_stats.json").read_text())
    weights = torch.load(SHIPPED_MODELS / "labeling" / "v6_deep.pt", map_location="cpu",
                         weights_only=True)
    model = WaveformCnnNet(n_spatial=len(stats["spatial_cols"]))
    result = model.load_state_dict(weights, strict=False)
    return {"loads": not (result.missing_keys or result.unexpected_keys),
            "missing_keys": list(result.missing_keys)[:6],
            "unexpected_keys": list(result.unexpected_keys)[:6],
            "n_missing": len(result.missing_keys), "n_unexpected": len(result.unexpected_keys)}


def main() -> int:
    ab.OUT_DIR = ts.OUT_DIR       # FitSpec.dir reads this global
    clouds = {site: mt.raw_cloud(site) for site in (mt.PIELACH, mt.INN)}
    features = {site: load_features(site) for site in clouds}
    inn, inn_features = clouds[mt.INN], features[mt.INN]
    picked = au.load_blind(cKDTree(inn.xyz))
    report = {
        "site_profiles": {site: site_profile(cloud) for site, cloud in clouds.items()},
        "energy_capture": {site: energy_capture(cloud) for site, cloud in clouds.items()},
        "energy_gate": [energy_gate(site, clouds[site], features[site]) for site in clouds],
        "ransac_candidates_inn": ransac_candidates(inn, inn_features),
        "noise_pedestal_inn": noise_pedestal(inn),
        "shipped_model_on_inn": shipped_model_on_inn(inn, inn_features),
        "invented_bed_inn": invented_bed(inn, inn_features),
        "reflectance_splits_inn": reflectance_splits(inn_features, picked),
        "canopy_metrics_file": json.loads(CANOPY_METRICS.read_text()),
        "shipped_v6_checkpoint": shipped_v6_loads(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
