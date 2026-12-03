"""Regenerate every table and figure of the methods paper, and check them.

    python scripts/make_paper.py                # everything
    python scripts/make_paper.py --no-figures   # scores, checks and tables only

Nothing here fits a model. The script re-scores saved model outputs with the
scoring functions of the diagnostic scripts that first produced each number
(``evaluate_inn_testset``, ``diagnose_bootstrap``, ``ablate_models``,
``audit_pielach_validation``), re-measures the two site profiles on the raw
clouds, asserts that every headline number equals the value recorded in
``context/paper_context.md`` sections 11 and 13-17 to the printed precision,
and writes ``paper/tables/`` and ``paper/figures/``.

Section 12 (the supplementary transfer study) is the one group that is read
from its saved report rather than re-scored: reproducing it means training
XGBoost per cell of the transfer matrix. Those checks therefore assert that
the draft quotes the saved run, not that the run reproduces.

It fails loudly, before writing anything, if a saved output it needs is
missing (that number cannot be regenerated without a fit) or if a
regenerated number differs from the recorded one.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "diagnostics"), str(ROOT / "scripts")]

import ablate_models as ab                                              # noqa: E402
import audit_pielach_validation as pv
import evaluate_baselines as bl                                   # noqa: E402
import diagnose_bootstrap as db                                         # noqa: E402
import evaluate_inn_testset as ts                                       # noqa: E402
import measure_transfer as mt                                           # noqa: E402
import paper_figures as figs                                            # noqa: E402
import verify_ledger as vl                                              # noqa: E402
from lidarwater.site import estimate_water_level                        # noqa: E402

PAPER_DIR = ROOT / "paper"
TABLE_DIR = PAPER_DIR / "tables"
FIGURE_DIR = PAPER_DIR / "figures"
ABLATION_DIR = ROOT / "runs" / "ablation"
TRANSFER_RESULTS = ROOT / "runs" / "transfer" / "transfer_results.json"
TRANSFER_VARIANT = "native"       # the export each section 12 headline was measured on
NOT_REPRODUCIBLE = "[NOT REPRODUCIBLE WITHOUT FIT]"

SEED_42, SEED_43 = ts.FIT_NAMES
PIELACH_UNIFIED = tuple(ab.FitSpec(mt.PIELACH, ab.UNIFIED, seed, 0)
                        for seed in (ab.BASE_SEED, ab.OTHER_SEED))
INN_UNIFIED = tuple(ab.FitSpec(mt.INN, ab.UNIFIED, seed, 0)
                    for seed in (ab.BASE_SEED, ab.OTHER_SEED))
PIELACH_ZBAND = tuple(ab.FitSpec(mt.PIELACH, ab.SHIPPED, seed, 0)
                      for seed in (ab.BASE_SEED, ab.OTHER_SEED))
PIELACH_PRETRAINED = ab.FitSpec(mt.PIELACH, ab.PRETRAINED, ab.BASE_SEED, 0)
PIELACH_SURFACE = ab.FitSpec(mt.PIELACH, ab.DERIVED, ab.BASE_SEED, 0)
INN_SURFACE = ab.FitSpec(mt.INN, ab.DERIVED, ab.BASE_SEED, 0)
ELEVATION_ARM = ab.ARM_ELEVATION.format(ab.ELEVATION_MARGINS_M[0])
BALANCED, F1 = ab.METRICS
STRATA = (ts.STRATUM_ALL, ts.STRATUM_NEW, ts.STRATUM_BELOW, ts.STRATUM_SPIT, ts.STRATUM_SHALLOW)
NOT_RUN = "not run"
TABLE_DIGITS = 3


@contextlib.contextmanager
def fits_under(root: Path):
    """``ablate_models.FitSpec.dir`` reads a module global; point it at the
    tree a group of fits was saved under for the duration of one scoring."""
    previous, ab.OUT_DIR = ab.OUT_DIR, root
    try:
        yield
    finally:
        ab.OUT_DIR = previous


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def required_inputs() -> dict[str, list[Path]]:
    """Saved outputs each group of numbers is regenerated from."""
    unified = PIELACH_UNIFIED + INN_UNIFIED
    incumbents = PIELACH_ZBAND + tuple(db.incumbent_of(spec) for spec in INN_UNIFIED)
    return {
        "section 15 (Inn no-look test)": [ts.OUT_DIR / name / ts.METHODS_FILE
                                          for name in ts.FIT_NAMES],
        "section 14 (unified bootstrap)": [ABLATION_DIR / spec.name / "arms.npz"
                                           for spec in unified + incumbents],
        "section 13 (ablation)": [ABLATION_DIR / spec.name / "arms.npz" for spec in ab.FITS],
        "section 14 (bootstrap diagnosis)": [
            ABLATION_DIR / "cache" / f"{site}_{ab.DERIVED}" / "features.parquet"
            for site in db.SITES],
        "section 11 (Pielach reference)": [mt.PIELACH_MATCHES, mt.PIELACH_REGISTRATION,
                                           pv.FINAL_CSV, pv.V10_CSV],
        "site profiles": list(mt.DATA_DIRS.values()),
        "Inn labels": [ts.NOLOOK_DIR, ROOT / "data" / "Inn_DeepLearning_labels"],
        "section 17 (baselines)": [bl.WSM_TIF, bl.PIELACH_GRIDS, bl.PIELACH_FEATURES,
                                   bl.INN_CACHE / "features.parquet",
                                   bl.INN_CACHE / "waveform_grids_norm.npy"],
        "section 12 (transfer study)": [TRANSFER_RESULTS] + [
            transfer_cache(site, suffix) for site in figs.SITES
            for suffix in (".parquet", "_grids.npy")],
    }


def transfer_cache(site: str, suffix: str) -> Path:
    """The feature table and waveform grids ``measure_transfer`` scored."""
    return mt.CACHE_DIR / f"{site}_{TRANSFER_VARIANT}{suffix}"


def require_inputs() -> None:
    missing = {group: [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
               for group, paths in required_inputs().items()}
    missing = {group: paths for group, paths in missing.items() if paths}
    if missing:
        lines = [f"{NOT_REPRODUCIBLE} {group}: missing {', '.join(paths)}"
                 for group, paths in missing.items()]
        raise SystemExit("\n".join(lines))


# --------------------------------------------------------------------------
# Regeneration: saved labels in, scores out
# --------------------------------------------------------------------------

@dataclasses.dataclass
class Results:
    testset: dict                 # evaluate_inn_testset report (section 15)
    unified: dict                 # diagnose_bootstrap --score report (section 14)
    ablation: dict                # ablate_models report (section 13)
    pielach_audit: dict           # audit_pielach_validation (section 11)
    diagnosis: dict               # diagnose_bootstrap diagnosis (section 14)
    profiles: dict                # verify_ledger.site_profile per site
    baselines: dict               # evaluate_baselines report (section 17)
    gmm: dict                     # why B2 collapses on Pielach (section 17)
    transfer: dict                # measure_transfer report, read from disk (section 12)


def without_samples(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != ab.SAMPLES} for row in rows]


def score_testset() -> dict:
    with fits_under(ts.OUT_DIR):
        return ts.evaluate()


def score_unified() -> dict:
    with fits_under(ABLATION_DIR):
        return {key: without_samples(rows) for key, rows in db.evaluation().items()}


def score_ablation() -> dict:
    with fits_under(ABLATION_DIR):
        fits = {spec: dict(np.load(spec.dir / "arms.npz")) for spec in ab.FITS}
        scores = ab.score_all(fits)
        report = {"arms": ab.score_rows(scores), "contrasts": ab.arm_contrasts(scores),
                  "noise_floor": ab.noise_floor(fits, scores)}
    return {key: without_samples(rows) for key, rows in report.items()}


def audit_pielach() -> dict:
    matches = pv.load_matches()
    return {"point_level": pv.point_level(matches),
            "margin_diagnosis": pv.margin_diagnosis(matches)}


def diagnose_bootstrap() -> dict:
    with fits_under(ABLATION_DIR):
        features = {site: db.load_features(site) for site in db.SITES}
        return db.diagnosis(features, db.inn_regions(features[mt.INN]))


def score_baselines() -> dict:
    """Section 17: the external label-free baselines, re-run from saved inputs."""
    pielach, inn = bl.pielach_inputs(), bl.inn_inputs()
    pielach_rows = bl.score_pielach(pielach, bl.pielach_predictions(pielach))
    inn_rows = bl.score_inn(inn, bl.inn_predictions(inn))
    return {"pielach": bl.plain(pielach_rows),
            "pielach_paired": bl.plain(bl.paired(pielach_rows, ("site", "stratum"))),
            "inn": bl.plain(ts.drop_intervals(inn_rows)),
            "inn_paired": bl.plain(ts.drop_intervals(
                bl.paired(inn_rows, ("site", "fit", "stratum"))))}


GMM_BANK_Z_M = 260.75          # top of the Pielach water surface model (section 17)


def gmm_diagnosis() -> dict:
    """Why B2 collapses on Pielach: its split is bright against dark."""
    data = bl.pielach_inputs()
    z = data["cloud"]["z"].to_numpy()
    reflectance = data["cloud"]["reflectance_dB"].to_numpy()
    called_water = bl.gmm_water(z, reflectance) == 1
    return {"water_reflectance_p50": float(np.median(reflectance[called_water])),
            "land_reflectance_p50": float(np.median(reflectance[~called_water])),
            "water_above_bank_share": float(np.mean(z[called_water] > GMM_BANK_Z_M))}


def read_transfer() -> dict:
    """Section 12, the supplementary transfer study.

    Read, not re-scored: ``measure_transfer`` trains XGBoost per cell of its
    matrix, and nothing here fits a model. The checks below therefore assert
    that the numbers the draft quotes are the ones the saved run produced,
    not that the run reproduces.
    """
    return json.loads(TRANSFER_RESULTS.read_text())


def regenerate() -> Results:
    profiles = {site: vl.site_profile(mt.raw_cloud(site)) for site in (mt.PIELACH, mt.INN)}
    return Results(testset=score_testset(), unified=score_unified(), ablation=score_ablation(),
                   pielach_audit=audit_pielach(), diagnosis=diagnose_bootstrap(),
                   profiles=profiles, baselines=score_baselines(), gmm=gmm_diagnosis(),
                   transfer=read_transfer())


# --------------------------------------------------------------------------
# Lookups
# --------------------------------------------------------------------------

def test_score(r: Results, fit: str, stratum: str, method: str,
               scoring: str = ts.STRICT) -> dict:
    return mt.pick(r.testset["scores"], fit=fit, scoring=scoring, stratum=stratum, method=method)


def test_contrast(r: Results, fit: str, stratum: str, method: str = ts.PIPELINE_OFF,
                  scoring: str = ts.STRICT) -> dict:
    return mt.pick(r.testset["contrasts"], fit=fit, scoring=scoring, stratum=stratum,
                   method=method)


def arm(report: dict, spec: ab.FitSpec, name: str, labels: str = mt.HONEST) -> dict:
    return mt.pick(report["arms"], fit=spec.name, labels=labels, arm=name)


def unified_contrast(r: Results, spec: ab.FitSpec, against: str) -> dict:
    """The unified full pipeline minus ``against`` (an arm name, or a fit name)."""
    (row,) = [c for c in r.unified["contrasts"]
              if c["fit"] == spec.name and c["labels"] == mt.HONEST
              and c["contrast"].startswith(f"unified {ab.ARM_FULL}  minus")
              and against in c["contrast"].split("  minus  ")[1]]
    return row


def ablation_contrast(r: Results, spec: ab.FitSpec, arm_name: str) -> dict:
    return mt.pick(r.ablation["contrasts"], fit=spec.name, labels=mt.HONEST,
                   contrast=f"{arm_name}  minus  {ab.ARM_FULL}")


def baseline(r: Results, where: str, method: str, **keys) -> dict:
    return mt.pick(r.baselines[where], method=method, **keys)


def with_interval(row: dict, key: str = "value") -> tuple[float, ...]:
    return (row[key], *row[f"{key}_ci95"])


def layer(r: Results, site: str, method: str, lands: str) -> dict:
    return mt.pick(r.diagnosis["layers"], site=site, surface=method, lands=lands)


def development(r: Results, site: str, method: str) -> dict:
    return mt.pick(r.diagnosis["development"], site=site, bootstrap=method, override="{}")


# --------------------------------------------------------------------------
# Headline numbers: recorded value, precision, where to read the regenerated one
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Headline:
    source: str                                   # paper_context.md section
    what: str
    recorded: tuple[float, ...] | str
    digits: int
    regenerated: Callable[[Results], tuple[float, ...] | float | str]


def test_headlines() -> list[Headline]:
    """Section 15: the Inn no-look test."""
    a, b, c, d, e = STRATA
    off, on = ts.PIPELINE_OFF, ts.PIPELINE_ON

    def value(fit, stratum, method, scoring=ts.STRICT):
        return lambda r: with_interval(test_score(r, fit, stratum, method, scoring))

    def delta(fit, stratum, scoring=ts.STRICT):
        return lambda r: with_interval(test_contrast(r, fit, stratum, scoring=scoring))

    def count(fit, method, key="water_correct"):
        return lambda r: test_score(r, fit, e, method)[key]

    s15 = "15"
    return [
        Headline(s15, "A pipeline flags off, seed 42", (0.9856, 0.9817, 0.9891), 4,
                 value(SEED_42, a, off)),
        Headline(s15, "A pipeline flags off, seed 43", (0.9848, 0.9808, 0.9883), 4,
                 value(SEED_43, a, off)),
        Headline(s15, "A pipeline flags on, seed 42", (0.9971, 0.9957, 0.9984), 4,
                 value(SEED_42, a, on)),
        Headline(s15, "A pipeline flags on, seed 43", (0.9964, 0.9947, 0.9979), 4,
                 value(SEED_43, a, on)),
        Headline(s15, "A bootstrap alone", (0.6952, 0.6635, 0.7411), 4,
                 value(SEED_42, a, ts.BOOTSTRAP)),
        Headline(s15, "A elevation rule", (0.9517, 0.9139, 0.9785), 4,
                 value(SEED_42, a, ts.ELEVATION)),
        Headline(s15, "A reflectance rule", (0.6931, 0.6372, 0.7742), 4,
                 value(SEED_42, a, ts.REFLECTANCE)),
        Headline(s15, "A pipeline - elevation, seed 42", (0.034, 0.007, 0.070), 3,
                 delta(SEED_42, a)),
        Headline(s15, "A pipeline - elevation, seed 43", (0.033, 0.006, 0.070), 3,
                 delta(SEED_43, a)),
        Headline(s15, "A pipeline, water-vs-rest scoring", (0.9947, 0.9917, 0.9971), 4,
                 value(SEED_42, a, off, ts.WATER_VS_REST)),
        Headline(s15, "A bootstrap, water-vs-rest scoring", (0.9763, 0.9587, 0.9911), 4,
                 value(SEED_42, a, ts.BOOTSTRAP, ts.WATER_VS_REST)),
        Headline(s15, "A pipeline - elevation, water-vs-rest", (0.043, 0.016, 0.079), 3,
                 delta(SEED_42, a, ts.WATER_VS_REST)),
        Headline(s15, "A points / water / land", (175650, 129980, 45670), 0,
                 lambda r: tuple(test_score(r, SEED_42, a, off)[k]
                                 for k in ("n", "n_water", "n_land"))),
        Headline(s15, "B pipeline flags off", (0.971, 0.953, 0.986), 3, value(SEED_42, b, off)),
        Headline(s15, "B elevation rule", (0.947, 0.876, 0.999), 3,
                 value(SEED_42, b, ts.ELEVATION)),
        Headline(s15, "B pipeline - elevation", (0.024, -0.032, 0.102), 3, delta(SEED_42, b)),
        Headline(s15, "B points", (10826,), 0, lambda r: (test_score(r, SEED_42, b, off)["n"],)),
        Headline(s15, "C pipeline flags off, seed 42", (0.920, 0.879, 0.946), 3,
                 value(SEED_42, c, off)),
        Headline(s15, "C pipeline flags off, seed 43", (0.922, 0.873, 0.951), 3,
                 value(SEED_43, c, off)),
        Headline(s15, "C elevation rule, points right", (0,), 0,
                 lambda r: (test_score(r, SEED_42, c, ts.ELEVATION)["land_correct"],)),
        Headline(s15, "C bootstrap alone", (0.374, 0.224, 0.486), 3,
                 value(SEED_42, c, ts.BOOTSTRAP)),
        Headline(s15, "C reflectance rule", (0.410, 0.237, 0.522), 3,
                 value(SEED_42, c, ts.REFLECTANCE)),
        Headline(s15, "D pipeline flags off", (1.000,), 3,
                 lambda r: (test_score(r, SEED_42, d, off)["value"],)),
        Headline(s15, "D elevation rule", (0.040, 0.000, 0.092), 3,
                 value(SEED_42, d, ts.ELEVATION)),
        Headline(s15, "D pipeline - elevation", (0.960, 0.908, 1.000), 3, delta(SEED_42, d)),
        Headline(s15, "E of 36: pipeline off s42 / s43, on s42 / s43", (3, 2, 5, 6), 0,
                 lambda r: (count(SEED_42, off)(r), count(SEED_43, off)(r),
                            count(SEED_42, on)(r), count(SEED_43, on)(r))),
        Headline(s15, "E of 36: bootstrap / elevation / reflectance", (21, 36, 13), 0,
                 lambda r: tuple(count(SEED_42, m)(r)
                                 for m in (ts.BOOTSTRAP, ts.ELEVATION, ts.REFLECTANCE))),
        Headline(s15, "pre-registered criterion", "holds", 0,
                 lambda r: r.testset["verdict"]["outcome"]),
    ]


def unified_headlines() -> list[Headline]:
    """Section 14: one configuration on both sites."""
    p42, p43 = PIELACH_UNIFIED
    z42, z43 = PIELACH_ZBAND
    i42, i43 = INN_UNIFIED

    def score(spec, name, metric=F1, report="unified"):
        return lambda r: with_interval(arm(getattr(r, report), spec, name), metric)

    def delta(spec, against, metric=F1):
        return lambda r: with_interval(unified_contrast(r, spec, against), f"delta_{metric}")

    s14 = "14"
    return [
        Headline(s14, "Pielach unified F1, seed 42", (0.903, 0.821, 0.946), 3,
                 score(p42, ab.ARM_FULL)),
        Headline(s14, "Pielach unified F1, seed 43", (0.906, 0.825, 0.949), 3,
                 score(p43, ab.ARM_FULL)),
        Headline(s14, "Pielach z-band config F1, seed 42", (0.862, 0.774, 0.909), 3,
                 score(z42, ab.ARM_FULL)),
        Headline(s14, "Pielach z-band config F1, seed 43", (0.880, 0.791, 0.927), 3,
                 score(z43, ab.ARM_FULL)),
        Headline(s14, "unified - z-band F1, seed 42", (0.041, 0.024, 0.059), 3,
                 delta(p42, z42.name)),
        Headline(s14, "unified - z-band F1, seed 43", (0.026, 0.019, 0.040), 3,
                 delta(p43, z43.name)),
        Headline(s14, "Pielach elevation rule F1", (0.928, 0.868, 0.968), 3,
                 score(p42, ELEVATION_ARM)),
        Headline(s14, "unified - elevation F1, seed 42", (-0.025, -0.074, 0.008), 3,
                 delta(p42, ELEVATION_ARM)),
        Headline(s14, "unified - elevation F1, seed 43", (-0.021, -0.071, 0.012), 3,
                 delta(p43, ELEVATION_ARM)),
        Headline(s14, "unified - elevation balanced accuracy, seed 42", (0.025, -0.046, 0.091),
                 3, delta(p42, ELEVATION_ARM, BALANCED)),
        Headline(s14, "Pielach unified balanced accuracy", (0.879, 0.808, 0.934), 3,
                 score(p42, ab.ARM_FULL, BALANCED)),
        Headline(s14, "Pielach sheet bootstrap alone F1", (0.755, 0.604, 0.846), 3,
                 score(p42, ab.ARM_BOOT)),
        Headline(s14, "Pielach z-band bootstrap alone F1", (0.634, 0.564, 0.676), 3,
                 score(z42, ab.ARM_BOOT)),
        Headline(s14, "Pielach bootstrap -> geometry F1", (0.808,), 3,
                 lambda r: (arm(r.unified, p42, ab.ARM_BOOT_GEOMETRY)[F1],)),
        Headline(s14, "Inn regions unified F1, seeds 42 / 43", (0.9943, 0.9948), 4,
                 lambda r: (arm(r.unified, i42, ab.ARM_FULL)[F1],
                            arm(r.unified, i43, ab.ARM_FULL)[F1])),
        Headline(s14, "Inn regions sheet bootstrap, balanced accuracy / F1", (0.9755, 0.9912), 4,
                 lambda r: (arm(r.unified, i42, ab.ARM_BOOT)[BALANCED],
                            arm(r.unified, i42, ab.ARM_BOOT)[F1])),
        Headline(s14, "Pielach cells with top >= 3 m / at the level (share)", (0.495, 0.266), 3,
                 lambda r: (layer(r, mt.PIELACH, db.BOOTSTRAP_SURFACE, db.LAYER_HIGH)["share"],
                            layer(r, mt.PIELACH, db.BOOTSTRAP_SURFACE, db.LAYER_AT)["share"])),
        Headline(s14, "Pielach reflectance p50, canopy / water band (dB)", (-23.1, -24.6), 1,
                 lambda r: tuple(mt.pick(r.diagnosis["pielach_points"], band=band)["refl_p50"]
                                 for band in (db.BAND_CANOPY, db.BAND_WATER))),
        Headline(s14, "Pielach water band labelled water, surface / sheet", (0.152, 0.598), 3,
                 lambda r: tuple(development(r, mt.PIELACH, m)["water_water"]
                                 for m in db.METHODS)),
    ]


def ablation_headlines() -> list[Headline]:
    """Sections 13 and 11: the ablation and the shipped Pielach result."""
    def score(spec, name, metric):
        return lambda r: with_interval(arm(r.ablation, spec, name), metric)

    def delta(spec, name, metric):
        return lambda r: with_interval(ablation_contrast(r, spec, name), f"delta_{metric}")

    z42, s13 = PIELACH_ZBAND[0], "13"
    audit = "abstention_counted_as_not_water"
    return [
        Headline(s13, "Inn arm 1 balanced accuracy", (0.9938, 0.9907, 0.9964), 4,
                 score(INN_SURFACE, ab.ARM_FULL, BALANCED)),
        Headline(s13, "Inn arm 1 F1", (0.9943, 0.9915, 0.9967), 4,
                 score(INN_SURFACE, ab.ARM_FULL, F1)),
        Headline(s13, "Inn arm 4 (no learned model) balanced accuracy",
                 (0.9932, 0.9900, 0.9962), 4, score(INN_SURFACE, ab.ARM_BOOT_GEOMETRY, BALANCED)),
        Headline(s13, "Inn arm 4 - arm 1", (-0.0005, -0.0025, 0.0017), 4,
                 delta(INN_SURFACE, ab.ARM_BOOT_GEOMETRY, BALANCED)),
        Headline(s13, "Inn elevation rule balanced accuracy", (0.950, 0.913, 0.976), 3,
                 score(INN_SURFACE, ELEVATION_ARM, BALANCED)),
        Headline(s13, "Pielach z-band arm 1 balanced accuracy", (0.850, 0.783, 0.902), 3,
                 score(z42, ab.ARM_FULL, BALANCED)),
        Headline(s13, "Pielach z-band XGBoost only - arm 1, F1", (0.026, 0.009, 0.048), 3,
                 delta(z42, ab.ARM_XGB, F1)),
        Headline(s13, "Pielach z-band logistic - arm 1, F1", (-0.008, -0.061, 0.048), 3,
                 delta(z42, ab.ARM_LOGISTIC, F1)),
        Headline(s13, "Pielach pretrained arm 1 F1", (0.906, 0.835, 0.950), 3,
                 score(PIELACH_PRETRAINED, ab.ARM_FULL, F1)),
        Headline(s13, "Pielach surface-bootstrap fit F1", (0.415, 0.278, 0.586), 3,
                 score(PIELACH_SURFACE, ab.ARM_FULL, F1)),
        Headline(s13, "Pielach surface bootstrap alone F1", (0.290,), 3,
                 lambda r: (arm(r.ablation, PIELACH_SURFACE, ab.ARM_BOOT)[F1],)),
        Headline(s13, "same-seed fits identical (cloud agreement)", (1.0,), 6,
                 lambda r: (min(row["cloud_agreement"] for row in r.ablation["noise_floor"]
                                if row["cause"] == "same seed"),)),
        Headline("11", "Pielach shipped output F1, abstention counted", (0.911, 0.842, 0.953), 3,
                 lambda r: (r.pielach_audit["point_level"][audit]["f1"],
                            *r.pielach_audit["point_level"][audit]["f1_ci95_block_bootstrap"])),
        Headline("11", "Pielach matches / blocks / missed water", (26645, 28, 1803), 0,
                 lambda r: tuple(r.pielach_audit["point_level"][audit][k]
                                 for k in ("n", "n_blocks", "fn"))),
    ]


def profile_headlines() -> list[Headline]:
    """CLAUDE.md "Measured site profiles"."""
    def profile(site, *keys):
        return lambda r: tuple(r.profiles[site][key] for key in keys)

    doc = "CLAUDE.md"
    return [
        Headline(doc, "Pielach water level (m)", (260.29,), 2,
                 profile(mt.PIELACH, "water_level_z")),
        Headline(doc, "Pielach reflectance p5 / p50 / p95 (dB)", (-28.6, -22.3, -12.3), 1,
                 profile(mt.PIELACH, "reflectance_p5_db", "reflectance_p50_db",
                         "reflectance_p95_db")),
        Headline(doc, "Pielach energy gate / share above 3 m", (0.845, 0.461), 3,
                 profile(mt.PIELACH, "energy_concentration_gate", "canopy_fraction_above_probe")),
        Headline(doc, "Inn water level (m)", (380.76,), 2, profile(mt.INN, "water_level_z")),
        Headline(doc, "Inn z shift (m) / reflectance shift, p95 (dB)", (120.5, 14.1, 5.6), 1,
                 profile(mt.INN, "z_shift_m", "reflectance_shift_db", "reflectance_p95_db")),
        Headline(doc, "Inn energy gate / share above 3 m", (0.294, 0.013), 3,
                 profile(mt.INN, "energy_concentration_gate", "canopy_fraction_above_probe")),
    ]


def baseline_headlines() -> list[Headline]:
    """Section 17: the external baselines, scored once."""
    def pielach(method, key="pielach"):
        return lambda r: with_interval(baseline(r, key, method))

    def inn(method, stratum, fit=None, key="inn"):
        return lambda r: with_interval(baseline(r, key, method, fit=fit or SEED_42,
                                                stratum=stratum))

    def inn_count(method, stratum):
        return lambda r: baseline(r, "inn", method, fit=SEED_42,
                                  stratum=stratum)["water_correct"]

    return [
        Headline("17", "Pielach B1b (published WSM, 0.30 m) F1",
                 (0.909, 0.854, 0.947), 3, pielach(bl.B1B)),
        Headline("17", "Pielach B1a (published WSM, 0.00 m) F1",
                 (0.667, 0.596, 0.703), 3, pielach(bl.B1A)),
        Headline("17", "Pielach B1b minus our pipeline, F1",
                 (-0.002, -0.023, 0.031), 3, pielach(bl.B1B, "pielach_paired")),
        Headline("17", "Pielach B2a F1", (0.454, 0.318, 0.539), 3, pielach(bl.B2A)),
        Headline("17", "Pielach B2b F1", (0.443, 0.306, 0.528), 3, pielach(bl.B2B)),
        Headline("17", "Pielach B3a F1", (0.484, 0.366, 0.568), 3, pielach(bl.B3A)),
        Headline("17", "Inn A B2a balanced accuracy, strict",
                 (0.942, 0.930, 0.953), 3, inn(bl.B2A, ts.STRATUM_ALL)),
        Headline("17", "Inn A B2b balanced accuracy, strict",
                 (0.939, 0.927, 0.950), 3, inn(bl.B2B, ts.STRATUM_ALL)),
        Headline("17", "Inn A B3a balanced accuracy, strict",
                 (0.450, 0.429, 0.474), 3, inn(bl.B3A, ts.STRATUM_ALL)),
        Headline("17", "Inn A B2a minus our pipeline",
                 (-0.043, -0.055, -0.032), 3,
                 inn(bl.B2A, ts.STRATUM_ALL, key="inn_paired")),
        Headline("17", "Inn C B2a land recall",
                 (0.976, 0.927, 0.997), 3, inn(bl.B2A, ts.STRATUM_BELOW)),
        Headline("17", "Inn C B2a minus our pipeline, land recall",
                 (0.056, 0.035, 0.072), 3,
                 inn(bl.B2A, ts.STRATUM_BELOW, key="inn_paired")),
        Headline("17", "Inn D B2a land recall", (1.0, 1.0, 1.0), 3,
                 inn(bl.B2A, ts.STRATUM_SPIT)),
        Headline("17", "Inn D B3b land recall", (0.037, 0.012, 0.068), 3,
                 inn(bl.B3B, ts.STRATUM_SPIT)),
        Headline("17", "Inn E B3b water, of 36", (30.0,), 0, inn_count(bl.B3B, ts.STRATUM_SHALLOW)),
        Headline("17", "Inn E B2a water, of 36", (1.0,), 0, inn_count(bl.B2A, ts.STRATUM_SHALLOW)),
        Headline("17", "Inn E B3a water, of 36", (26.0,), 0, inn_count(bl.B3A, ts.STRATUM_SHALLOW)),
        Headline("17", "Inn A B3b balanced accuracy, strict",
                 (0.451, 0.427, 0.475), 3, inn(bl.B3B, ts.STRATUM_ALL)),
        Headline("17", "Pielach B2a water reflectance p50, dB", (-15.0,), 1,
                 lambda r: r.gmm["water_reflectance_p50"]),
        Headline("17", "Pielach B2a land reflectance p50, dB", (-24.0,), 1,
                 lambda r: r.gmm["land_reflectance_p50"]),
        Headline("17", f"Pielach B2a water calls above {GMM_BANK_Z_M} m", (0.431,), 3,
                 lambda r: r.gmm["water_above_bank_share"]),
    ]


def transfer_headlines() -> list[Headline]:
    """Section 12: the supplementary cross-site transfer study, read from disk."""
    s12, waveform, grid = "12", "waveform11", "grid200"
    within, across = "q1_within_site", "q2_waveform_transfer"

    def row(where, **keys):
        return lambda r: mt.pick(r.transfer[where], labels=mt.HONEST, **keys)

    def auc(where, **keys):
        return lambda r: with_interval(row(where, **keys)(r), "auc")

    def values(where, specs, key="auc"):
        return lambda r: tuple(row(where, **keys)(r)[key] for keys in specs)

    def gap(contrast):
        return lambda r: with_interval(
            row("q2_gap_to_within_site_contrasts", contrast=contrast)(r), "delta_auc")

    def away(site, features, encoding):
        other = mt.INN if site == mt.PIELACH else mt.PIELACH
        return {"train": site, "test": other, "features": features, "encoding": encoding}

    from_pielach = (away(mt.PIELACH, waveform, "raw"), away(mt.PIELACH, waveform, "site-rank"),
                    away(mt.PIELACH, grid, "raw"))
    from_inn = (away(mt.INN, waveform, "raw"), away(mt.INN, waveform, "site-rank"),
                away(mt.INN, grid, "raw"))
    dropped = (away(mt.PIELACH, "waveform7", "raw"), away(mt.PIELACH, "waveform7", "site-rank"),
               away(mt.INN, "waveform7", "raw"), away(mt.INN, "waveform7", "site-rank"))
    return [
        Headline(s12, "within-site waveform AUC, Pielach", (0.890, 0.806, 0.946), 3,
                 auc(within, train=mt.PIELACH, test=mt.PIELACH, features=waveform,
                     encoding="raw")),
        Headline(s12, "within-site waveform AUC, Inn", (0.993, 0.990, 0.995), 3,
                 auc(within, train=mt.INN, test=mt.INN, features=waveform, encoding="raw")),
        Headline(s12, "Pielach->Inn AUC, raw / site-rank / grid", (0.567, 0.430, 0.647), 3,
                 values(across, from_pielach)),
        Headline(s12, "Inn->Pielach AUC, raw / site-rank / grid", (0.702, 0.725, 0.638), 3,
                 values(across, from_inn)),
        Headline(s12, "Inn->Pielach balanced accuracy, raw / site-rank / grid",
                 (0.52, 0.57, 0.56), 2, values(across, from_inn, "balanced_accuracy")),
        Headline(s12, "Pielach->Inn gap to within-site AUC", (0.426, 0.413, 0.443), 3,
                 gap("within-inn waveform11 minus pielach->inn waveform11 raw")),
        Headline(s12, "Inn->Pielach gap to within-site AUC", (0.188, 0.116, 0.266), 3,
                 gap("within-pielach waveform11 minus inn->pielach waveform11 raw")),
        Headline(s12, "Pielach->Inn reflectance rank AUC", (0.601, 0.486, 0.740), 3,
                 auc("q3_reflectance_transfer", train=mt.PIELACH, test=mt.INN,
                     features="reflectance", encoding="site-rank")),
        Headline(s12, "echo width at half maximum (samples), Inn / Pielach", (69, 3), 0,
                 lambda r: tuple(r.transfer["meta"]["harmonisation"]["echo_fwhm_samples"][site]
                                 for site in (mt.INN, mt.PIELACH))),
        Headline(s12, "Pielach->Inn AUC with interval, 11 scalars raw",
                 (0.567, 0.551, 0.580), 3, auc(across, **away(mt.PIELACH, waveform, "raw"))),
        Headline(s12, "Inn->Pielach AUC with interval, 11 scalars raw",
                 (0.702, 0.602, 0.773), 3, auc(across, **away(mt.INN, waveform, "raw"))),
        Headline(s12, "7-scalar AUC, P->I raw / rank, I->P raw / rank",
                 (0.454, 0.442, 0.711, 0.627), 3, values(across, dropped)),
    ]


def shift_headlines() -> list[Headline]:
    """Section 12 again: the per-feature shifts figures S2-S4 print."""
    s12, shifts = "12", "q5_feature_shifts"

    def shift(feature, key="shift_sd"):
        return lambda r: tuple(mt.pick(r.transfer[shifts], labels=mt.HONEST, site=site,
                                       feature=feature)[key] for site in figs.SITES)

    def both_classes(feature):
        return lambda r: tuple(mt.pick(r.transfer[shifts], labels=mt.HONEST, site=site,
                                       feature=feature)[key]
                               for site in figs.SITES for key in ("mean_water", "mean_land"))

    def agreement(key):
        return lambda r: mt.pick(r.transfer["q5_shift_agreement"], labels=mt.HONEST)[key]

    def reference(key):
        return lambda r: tuple(r.transfer["meta"]["label_sets"][site][mt.HONEST][key]
                               for site in figs.SITES)

    export = mt.EXPORT_FORMAT_FEATURES
    return [
        Headline(s12, "waveform shifts agreeing in sign", "5/11", 0,
                 agreement("features_same_sign")),
        Headline(s12, "Spearman correlation of the two shift columns", (0.16,), 2,
                 agreement("spearman_of_shifts")),
        Headline(s12, f"{export[0]} shift, Pielach / Inn", (-0.80, 0.05), 2, shift(export[0])),
        Headline(s12, f"{export[1]} shift, Pielach / Inn", (-0.60, 0.17), 2, shift(export[1])),
        Headline(s12, f"{export[2]} shift, Pielach / Inn", (-0.30, 0.07), 2, shift(export[2])),
        Headline(s12, f"{export[3]} shift, Pielach / Inn", (-0.30, 0.07), 2, shift(export[3])),
        Headline(s12, "reflectance AUC as a water score, Pielach / Inn", (0.149, 0.457), 3,
                 shift(figs.REFLECTANCE, "auc")),
        Headline(s12, "mean reflectance rank, Pielach water / land, Inn water / land",
                 (0.404, 0.806, 0.479, 0.532), 3, both_classes(figs.REFLECTANCE_RANK)),
        Headline(s12, "mean max_amp_norm_by_energy, Pielach water / land, Inn water / land",
                 (0.181, 0.230, 0.018, 0.017), 3, both_classes(figs.PEAKEDNESS)),
        Headline(s12, "honest reference points, Pielach / Inn", (26645, 180394), 0,
                 reference("n")),
        Headline(s12, "honest reference water points, Pielach / Inn", (17837, 136502), 0,
                 reference("n_water")),
    ]


def headlines() -> list[Headline]:
    return (test_headlines() + unified_headlines() + ablation_headlines()
            + profile_headlines() + baseline_headlines() + transfer_headlines()
            + shift_headlines())


def matches(recorded, regenerated, digits: int) -> bool:
    if isinstance(recorded, str):
        return recorded == regenerated
    tolerance = 0.5 * 10.0 ** -digits + 1e-9
    return (len(recorded) == len(regenerated)
            and bool(np.all(np.abs(np.subtract(recorded, regenerated)) <= tolerance)))


def check_headlines(results: Results) -> pd.DataFrame:
    """Every headline number, recorded against regenerated; raises on a mismatch."""
    rows = []
    for item in headlines():
        got = item.regenerated(results)
        shown = got if isinstance(got, str) else ", ".join(
            f"{float(v):.{item.digits}f}" for v in np.atleast_1d(got))
        recorded = item.recorded if isinstance(item.recorded, str) else ", ".join(
            f"{v:.{item.digits}f}" for v in item.recorded)
        rows.append({"source": item.source, "number": item.what, "recorded": recorded,
                     "regenerated": shown,
                     "match": matches(item.recorded, got if isinstance(got, str)
                                      else np.atleast_1d(got), item.digits)})
    table = pd.DataFrame(rows)
    failed = table[~table.match]
    if len(failed):
        raise SystemExit("HEADLINE NUMBERS DO NOT REGENERATE:\n" + failed.to_string(index=False))
    print(f"all {len(table)} headline checks match the recorded values")
    return table


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def interval_text(value: float, interval: list[float] | None, digits: int = TABLE_DIGITS) -> str:
    if interval is None:
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} [{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def markdown(frame: pd.DataFrame) -> str:
    cells = frame.astype(str)
    lines = ["| " + " | ".join(cells.columns) + " |", "|" + "---|" * len(cells.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.to_numpy()]
    return "\n".join(lines)


def write_table(name: str, title: str, frame: pd.DataFrame, notes: list[str]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    body = [f"# {title}", "", markdown(frame), ""] + [f"- {note}" for note in notes]
    (TABLE_DIR / f"{name}.md").write_text("\n".join(body) + "\n")
    print(f"wrote {(TABLE_DIR / name).relative_to(ROOT)}.md / .csv")


INN_METHOD_NAMES = {ts.PIPELINE_OFF: "pipeline, flags off", ts.PIPELINE_ON: "pipeline, flags on",
                    ts.BOOTSTRAP: "bootstrap alone", ts.ELEVATION: "elevation rule",
                    ts.REFLECTANCE: "reflectance threshold"}
PIELACH_METHOD_ARMS = {"pipeline, flags off": ab.ARM_FULL, "pipeline, flags on": None,
                       "bootstrap alone": ab.ARM_BOOT, "elevation rule": ELEVATION_ARM,
                       "reflectance threshold": ab.ARM_REFLECTANCE}
DIFFERENCE = "pipeline, flags off - elevation rule"


def inn_headline_rows(r: Results) -> list[dict]:
    rows = []
    for scoring, metric in ((ts.STRICT, "balanced accuracy, strict"),
                            (ts.WATER_VS_REST, "balanced accuracy, water-vs-rest")):
        for method, name in INN_METHOD_NAMES.items():
            first, second = (test_score(r, fit, ts.STRATUM_ALL, method, scoring)
                             for fit in ts.FIT_NAMES)
            rows.append({"site": "Inn", "method": name, "metric": metric,
                         "seed 42 [95%]": interval_text(first["value"], first["value_ci95"]),
                         "seed 43": interval_text(second["value"], None)})
        first, second = (test_contrast(r, fit, ts.STRATUM_ALL, scoring=scoring)
                         for fit in ts.FIT_NAMES)
        rows.append({"site": "Inn", "method": DIFFERENCE, "metric": metric + ", paired",
                     "seed 42 [95%]": interval_text(first["value"], first["value_ci95"]),
                     "seed 43": interval_text(second["value"], None)})
    return rows


def pielach_headline_rows(r: Results) -> list[dict]:
    rows = []
    for metric, label in ((F1, "F1, water-vs-rest"), (BALANCED, "balanced accuracy, water-vs-rest")):
        for name, arm_name in PIELACH_METHOD_ARMS.items():
            if arm_name is None:
                rows.append({"site": "Pielach", "method": name, "metric": label,
                             "seed 42 [95%]": NOT_RUN, "seed 43": NOT_RUN})
                continue
            first, second = (arm(r.unified, spec, arm_name) for spec in PIELACH_UNIFIED)
            rows.append({"site": "Pielach", "method": name, "metric": label,
                         "seed 42 [95%]": interval_text(first[metric], first[f"{metric}_ci95"]),
                         "seed 43": interval_text(second[metric], None)})
        first, second = (unified_contrast(r, spec, ELEVATION_ARM) for spec in PIELACH_UNIFIED)
        rows.append({"site": "Pielach", "method": DIFFERENCE, "metric": label + ", paired",
                     "seed 42 [95%]": interval_text(first[f"delta_{metric}"],
                                                    first[f"delta_{metric}_ci95"]),
                     "seed 43": interval_text(second[f"delta_{metric}"], None)})
    return rows


def table_headline(r: Results) -> None:
    a = test_score(r, SEED_42, ts.STRATUM_ALL, ts.PIPELINE_OFF)
    p = arm(r.unified, PIELACH_UNIFIED[0], ab.ARM_FULL)
    write_table("T1_headline", "T1. Headline results, both sites, one configuration",
                pd.DataFrame(inn_headline_rows(r) + pielach_headline_rows(r)), [
        f"Inn: no-look regions, n = {a['n']:,} ({a['n_water']:,} water, {a['n_land']:,} land), "
        f"{a['n_blocks']} ten-metre blocks; scored once (paper_context.md section 15).",
        f"Pielach: Mandlburger matches, n = {p['n']:,}, {p['n_blocks']} ten-metre blocks; "
        "scored once (section 14).",
        "Configuration on both sites: `derive_site_config`, sheet bootstrap, all three "
        "optional flags off, from-scratch fit.",
        "Strict scoring: an abstention (uncertain, or unlabelled by the bootstrap) is wrong "
        "whatever the truth. Water-vs-rest: abstention counts as not water. The two sites "
        "share only the water-vs-rest balanced accuracy; Pielach was never scored strictly.",
        "Intervals: 95% percentile, 2,000 resamples of 10 m blocks; differences paired.",
        "Elevation rule: water iff z < modal water level + 0.05 m.",
        "Reflectance threshold: Inn, fixed +0.25 dB; Pielach, Otsu over all points. "
        "Different rules, both untuned on the test labels.",
        f"Pielach with flags on: {NOT_RUN}; scoring it now would be a new evaluation on a "
        "used-up test set. The Inn flags-on row is development-era (flags tuned on the same area).",
    ])


def stratum_row(r: Results, stratum: str, method: str) -> dict:
    first, second = (test_score(r, fit, stratum, method) for fit in ts.FIT_NAMES)
    right = [s["water_correct"] + s["land_correct"] for s in (first, second)]
    counted = stratum in ts.COUNT_ONLY
    return {"stratum": stratum, "method": INN_METHOD_NAMES[method],
            "metric": "count" if counted else first["metric"].replace("_", " "),
            "n": first["n"], "blocks": first["n_blocks"],
            "seed 42 [95%]": (f"{right[0]} of {first['n']}" if counted
                              else interval_text(first["value"], first.get("value_ci95"))),
            "seed 43": (f"{right[1]} of {second['n']}" if counted
                        else interval_text(second["value"], None)),
            "right, seed 42": right[0], "abstained, seed 42": first["abstained"]}


def stratum_difference(r: Results, stratum: str) -> dict:
    first, second = (test_contrast(r, fit, stratum) for fit in ts.FIT_NAMES)
    return {"stratum": stratum, "method": DIFFERENCE, "metric": "paired difference",
            "n": first["n"], "blocks": first["n_blocks"],
            "seed 42 [95%]": interval_text(first["value"], first.get("value_ci95")),
            "seed 43": interval_text(second["value"], None),
            "right, seed 42": first["pipeline_correct"] - first["elevation_correct"],
            "abstained, seed 42": ""}


def table_strata(r: Results) -> None:
    rows = []
    for stratum in STRATA:
        rows += [stratum_row(r, stratum, method) for method in ts.SCORED_METHODS]
        if stratum not in ts.COUNT_ONLY:
            rows.append(stratum_difference(r, stratum))
    write_table("T2_inn_strata", "T2. Inn no-look test by stratum (strict scoring)",
                pd.DataFrame(rows), [
        "A all no-look points; B points outside every old development label; C land 1.6 m "
        "below the water level; D gravel spit at the level; E bright points under a few cm "
        "of water at the bank.",
        "C and D carry land only (land recall), E water only (counts, 3 blocks, no interval).",
        f"Pre-registered criterion (protocol section 6): {r.testset['verdict']['outcome']}.",
        "C lies wholly inside the old development regions; 94% of A does too.",
        "Flags-on rows are development-era and decide nothing.",
    ])


ABLATION_COLUMNS = (("Inn, unified", "unified", INN_UNIFIED[0]),
                    ("Pielach, unified", "unified", PIELACH_UNIFIED[0]),
                    ("Inn, surface bootstrap (s. 13)", "ablation", INN_SURFACE),
                    ("Pielach, z-bands (s. 13)", "ablation", PIELACH_ZBAND[0]),
                    ("Pielach, shipped weights (s. 13)", "ablation", PIELACH_PRETRAINED))
ABLATION_ARMS = (ab.ARM_FULL, ab.ARM_DEEP, ab.ARM_XGB, ab.ARM_LOGISTIC, ab.ARM_BOOT_GEOMETRY,
                 ab.ARM_BOOT, ELEVATION_ARM, ab.ARM_REFLECTANCE, ab.ARM_MODELS_RAW,
                 ab.ARM_DEEP_RAW, ab.ARM_XGB_RAW, ab.ARM_TEACHER)


def ablation_cell(report: dict, spec: ab.FitSpec, arm_name: str, metric: str) -> str:
    found = [row for row in report["arms"]
             if (row["fit"], row["labels"], row["arm"]) == (spec.name, mt.HONEST, arm_name)]
    if not found:
        return "-"
    return interval_text(found[0][metric], found[0][f"{metric}_ci95"])


def table_ablation(r: Results) -> None:
    for metric, short in ((F1, "F1"), (BALANCED, "balanced_accuracy")):
        rows = [{"arm": arm_name,
                 **{column: ablation_cell(getattr(r, source), spec, arm_name, metric)
                    for column, source, spec in ABLATION_COLUMNS}}
                for arm_name in ABLATION_ARMS]
        write_table(f"T3_ablation_{short}", f"T3. What each stage contributes ({short}, seed 42)",
                    pd.DataFrame(rows), [
            "Every arm of a column shares one fit and differs only in what reaches the "
            "geometry stage. Water-vs-rest scoring, abstention is a miss.",
            "Inn: hand-drawn development regions, n = 180,394, 199 blocks (agreement with a "
            "development set, not a test result). Pielach: Mandlburger matches, n = 26,645, "
            "28 blocks.",
            "Unified columns: `derive_site_config` with the sheet bootstrap (section 14). "
            "The other three are the section 13 fits and the shipped Pielach weights.",
            "'-': the shipped v6 checkpoint does not load in the library, so the two arms "
            "that need the WCN's training labels are absent.",
        ])
    contrasts = [{"site": site, "arm - arm 1": arm_name,
                  "delta balanced accuracy [95%]": interval_text(
                      row["delta_balanced_accuracy"], row["delta_balanced_accuracy_ci95"], 4),
                  "delta F1 [95%]": interval_text(row["delta_f1"], row["delta_f1_ci95"], 4)}
                 for site, spec in (("Inn, surface bootstrap", INN_SURFACE),
                                    ("Pielach, z-bands", PIELACH_ZBAND[0]))
                 for arm_name in ABLATION_ARMS[1:]
                 for row in [ablation_contrast(r, spec, arm_name)]]
    write_table("T3_ablation_paired", "T3 (paired). Each arm minus the full pipeline, section 13",
                pd.DataFrame(contrasts),
                ["Same fit, same labelled points, same block draws. Seed 42."])


PROFILE_ROWS = (
    ("points", "n_points", "{:,}"),
    ("water level, densest 0.1 m z-bin (m)", "water_level_z", "{:.2f}"),
    ("z shift against Pielach defaults (m)", "z_shift_m", "{:+.3f}"),
    ("reflectance p5 (dB)", "reflectance_p5_db", "{:.1f}"),
    ("reflectance p50 (dB)", "reflectance_p50_db", "{:.1f}"),
    ("reflectance p95 (dB)", "reflectance_p95_db", "{:.1f}"),
    ("reflectance shift against Pielach defaults (dB)", "reflectance_shift_db", "{:+.3f}"),
    ("energy in the first 200 samples of a record (median share)",
     "first_bin_energy_fraction", "{:.3f}"),
    ("waveform grid origin", "grid_origin", "{}"),
    ("full-record digitisation (noise gate on)", "full_record", "{}"),
    ("compact-waveform (energy) gate", "energy_concentration_gate", "{:.3f}"),
    ("points > 3 m above ground (share)", "canopy_fraction_above_probe", "{:.3f}"),
    ("bed reconstruction under canopy", "bed_reconstruction", "{}"),
    ("bootstrap selected", "bootstrap_method", "{}"),
    ("WCN scalar features", "n_scalar", "{}"),
)


def table_profiles(r: Results) -> None:
    rows = [{"measured": label,
             "Pielach": template.format(r.profiles[mt.PIELACH][key]),
             "Inn": template.format(r.profiles[mt.INN][key])}
            for label, key, template in PROFILE_ROWS]
    write_table("T4_site_profiles", "T4. Site profiles measured by derive_site_config",
                pd.DataFrame(rows), [
        "Measured on the raw clouds by `lidarwater.site.derive_site_config`; no labels, no fit.",
        "Shifts are relative to the constants the library defaults were tuned with "
        "(Pielach, 260.29 m and the -15 dB gate).",
    ])


BASELINE_ORDER = (bl.B1A, bl.B1B, bl.B2A, bl.B2B, bl.B3A, bl.B3B, bl.OURS)
BASELINE_STRATA = (ts.STRATUM_ALL, ts.STRATUM_NEW, ts.STRATUM_BELOW, ts.STRATUM_SPIT,
                   ts.STRATUM_SHALLOW)


def baseline_cell(rows: list[dict], method: str, **keys) -> str:
    found = [r for r in rows if r["method"] == method
             and all(r.get(k) == v for k, v in keys.items())]
    if not found:
        return NOT_RUN
    row = found[0]
    if row["stratum"] in ts.COUNT_ONLY:
        return f"{row['water_correct']} of {row['n']}"
    return interval_text(row["value"], row.get("value_ci95"))


def table_baselines(r: Results) -> None:
    rows = []
    for method in BASELINE_ORDER:
        row = {"method": method,
               "Pielach F1": baseline_cell(r.baselines["pielach"], method)}
        for stratum in BASELINE_STRATA:
            row[f"Inn {stratum.split()[0]}"] = baseline_cell(
                r.baselines["inn"], method, fit=SEED_42, stratum=stratum)
        rows.append(row)
    write_table("T5_baselines", "T5. External label-free baselines, scored once",
                pd.DataFrame(rows), [
        "Protocol: context/baseline_protocol.md, frozen before any score; results in "
        "paper_context.md section 17. Pielach: F1 on the Mandlburger matches. Inn: strict "
        "balanced accuracy (A, B) or recall (C, D, E), seed 42, no-look labels.",
        "B1 is the reference dataset's own published water surface model; it exists only "
        "on Pielach. B2 and B3 are label-free baselines in the spirit of C4 and C5, not "
        "reimplementations of them (related_work.md, Reimplementation fidelity): B2 is a "
        "joint GMM on elevation and reflectance, B3 clusters the max-normalised green "
        "waveform; C5 was published for an infrared channel.",
        "Inn E is 36 points in 3 blocks: a count, not a rate.",
    ])


def write_tables(r: Results, checks: pd.DataFrame) -> None:
    table_headline(r)
    table_strata(r)
    table_ablation(r)
    table_profiles(r)
    table_baselines(r)
    write_table("headline_checks", "Headline numbers: recorded against regenerated",
                checks.drop(columns="match"),
                ["`source` is the section of context/paper_context.md (or CLAUDE.md) holding "
                 "the recorded value. `python scripts/make_paper.py` fails if any row differs."])


# --------------------------------------------------------------------------
# Figure inputs
# --------------------------------------------------------------------------

def three_way(labels: np.ndarray) -> np.ndarray:
    """Pipeline classes folded to water / land / abstained."""
    return np.select([np.isin(labels, ts.WATER_LABELS), np.isin(labels, ts.LAND_LABELS)],
                     [figs.WATER, figs.LAND], figs.ABSTAINED).astype(np.int8)


def truth_array(n: int, idx: np.ndarray, is_water: np.ndarray) -> np.ndarray:
    truth = np.full(n, figs.UNLABELLED, dtype=np.int8)
    truth[idx] = np.where(is_water, figs.WATER, figs.LAND)
    return truth


def inn_view() -> tuple[figs.SiteView, dict[str, np.ndarray]]:
    methods = dict(np.load(ts.OUT_DIR / SEED_42 / ts.METHODS_FILE))
    xyz = methods["xyz"]
    strata = ts.build_strata(xyz)
    everything = strata[ts.STRATUM_ALL].labels
    view = figs.SiteView("Inn", xyz, float(methods["water_level_z"]),
                         truth_array(len(xyz), everything.idx, everything.is_water),
                         three_way(methods[ts.PIPELINE_OFF]), three_way(methods[ts.ELEVATION]))
    return view, {name: ref.labels.idx for name, ref in strata.items()}


def pielach_view() -> tuple[figs.SiteView, np.ndarray]:
    """The unified seed-42 fit against the Mandlburger matches, and the
    corners (local coordinates) of the 10 m blocks holding a match."""
    arms = dict(np.load(ABLATION_DIR / PIELACH_UNIFIED[0].name / "arms.npz"))
    xyz = arms["xyz"]
    reference = mt.pielach_reference(xyz)
    elevation = np.where(arms[ELEVATION_ARM] == 1, figs.WATER, figs.LAND).astype(np.int8)
    view = figs.SiteView("Pielach", xyz, estimate_water_level(xyz[:, 2]),
                         truth_array(len(xyz), reference.idx, reference.is_water),
                         three_way(arms[ab.ARM_FULL]), elevation)
    block = pv.BLOCK_SIZE_M
    corners = np.unique(np.floor(reference.xy / block), axis=0) * block
    return view, corners + (xyz[reference.idx[0], :2] - reference.xy[0])


def transfer_site(site: str, report: dict) -> figs.TransferSite:
    """Cached transfer features and honest labels for one survey.

    The join is checked against the label counts the saved report was scored
    on, so a figure cannot silently plot a different reference than §12 read.
    """
    table = pd.read_parquet(transfer_cache(site, ".parquet"))
    xyz = table[["x", "y", "z"]].to_numpy()
    reference = (mt.pielach_reference(xyz) if site == mt.PIELACH
                 else mt.inn_references(xyz)[mt.HONEST])
    recorded = report["meta"]["label_sets"][site][mt.HONEST]
    found = (len(reference.idx), int(reference.is_water.sum()))
    if found != (recorded["n"], recorded["n_water"]):
        raise SystemExit(f"{site} honest labels are {found}, the transfer report scored "
                         f"{(recorded['n'], recorded['n_water'])}")
    reflectance = table[mt.REFLECTANCE_FEATURE].to_numpy(dtype=float)
    grids = np.load(transfer_cache(site, "_grids.npy"), mmap_mode="r")
    return figs.TransferSite(site, reflectance, rankdata(reflectance) / len(reflectance),
                             reference.idx, reference.is_water,
                             np.asarray(grids[reference.idx]))


def write_figures(r: Results) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    inn, strata = inn_view()
    pielach, blocks = pielach_view()
    features = pielach_features()
    figs.study_sites(pielach, blocks, inn, strata, FIGURE_DIR)
    figs.bootstrap_diagnosis(features, r.diagnosis["layers"], FIGURE_DIR)
    figs.where_elevation_fails(inn, FIGURE_DIR)
    figs.the_limit(inn, strata, pielach, FIGURE_DIR)
    figs.pielach_result_map(pielach, FIGURE_DIR)
    figs.method_schematic(FIGURE_DIR)
    figs.baseline_comparison(r.baselines, FIGURE_DIR)
    write_transfer_figures(r.transfer)


def write_transfer_figures(report: dict) -> None:
    """Supplementary figures S1-S4, the section 12 transfer study."""
    figs.transfer_matrix(report, FIGURE_DIR)
    figs.feature_shift_slopes(report, FIGURE_DIR)
    sites = {site: transfer_site(site, report) for site in figs.SITES}
    figs.reflectance_transfer(report, sites, FIGURE_DIR)
    figs.waveform_archetypes(report, sites, FIGURE_DIR)


def pielach_features() -> pd.DataFrame:
    with fits_under(ABLATION_DIR):
        return db.load_features(mt.PIELACH)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figures", action="store_true",
                        help="regenerate scores, checks and tables only")
    args = parser.parse_args()
    require_inputs()
    results = regenerate()
    checks = check_headlines(results)
    write_tables(results, checks)
    if not args.no_figures:
        write_figures(results)
    print("paper artefacts regenerated; no number needed a fit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
