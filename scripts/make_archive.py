"""Assemble the reproducibility archive for the paper into ``dist/archive/``.

    python scripts/make_archive.py              # copy, hash, write manifest + README
    python scripts/make_archive.py --tar        # ... and pack dist/archive.tar.gz

The archive holds the minimum set of gitignored inputs that
``scripts/make_paper.py`` (all headline checks, tables and figures),
``src/diagnostics/verify_ledger.py``, ``src/diagnostics/diagnose_inn_margin.py``
and ``src/diagnostics/evaluate_baselines.py`` read. The set was established by
tracing every file those four commands open or check for (``context/archive_deposit.md``).

Each file's kind is recorded in ``MANIFEST.csv``: ``third_party`` (survey
data, and labels that store survey points), ``derived_survey`` (our outputs
that still embed per-point survey coordinates, reflectance or waveforms) and
``derived`` (our outputs with no survey content). The first two need the
survey owners' permission before publishing. The
Mandlburger reference water surface model is *not* copied: it is public under
its own DOI and fetched by ``scripts/download_pielach_data.sh``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
ARCHIVE_DIR = DIST_DIR / "archive"
TARBALL = DIST_DIR / "archive.tar.gz"
MANIFEST_NAME = "MANIFEST.csv"
README_NAME = "ARCHIVE_README.md"
COMMITTED_MANIFEST = ROOT / "context" / "archive_manifest.csv"
README_TEMPLATE = ROOT / "context" / "archive_readme.md"
COMMIT_PLACEHOLDER = "ARCHIVE_COMMIT"
HASH_CHUNK = 1 << 20
# third_party: survey data, or labels that store survey points.
# derived_survey: our outputs that still embed per-point survey coordinates,
#   reflectance or waveform grids — publishable only if the surveys are.
# derived: our outputs with no survey content (probabilities, model weights).
THIRD_PARTY, DERIVED_SURVEY, DERIVED = "third_party", "derived_survey", "derived"

PROFILES = "site profiles (make_paper T4, verify_ledger)"
LABELS = "Inn labels (sections 11-17, all four commands)"
TESTSET = "section 15 Inn no-look test (make_paper, diagnose_inn_margin, evaluate_baselines)"
MARGIN = "section 16 Inn E diagnosis (diagnose_inn_margin, verify_ledger)"
ABLATION = "sections 13-14 ablation and unified bootstrap (make_paper)"
BOOTSTRAP = "section 14 bootstrap diagnosis (make_paper fig 2)"
INN_CACHE = "Inn features and grids (sections 15-17, all four commands)"
PIELACH_17 = "section 17 Pielach baselines (make_paper, evaluate_baselines)"
AUDIT = "section 11 Pielach reference audit (make_paper)"
LEDGER = "ledger magnitudes (verify_ledger)"

ABLATION_FITS = ("inn_derived_seed42_rep0", "inn_derived_seed42_rep1", "inn_derived_seed43_rep0",
                 "inn_unified_seed42_rep0", "inn_unified_seed43_rep0",
                 "pielach_derived_seed42_rep0", "pielach_pretrained_seed42_rep0",
                 "pielach_shipped_seed42_rep0", "pielach_shipped_seed42_rep1",
                 "pielach_shipped_seed43_rep0", "pielach_unified_seed42_rep0",
                 "pielach_unified_seed43_rep0")
TESTSET_FITS = ("inn_unified_seed42_rep0", "inn_unified_seed43_rep0")

# (repo-relative path, kind, group of numbers that needs it). A directory
# entry means every file below it. Established by tracing every file the four
# commands open or stat (context/archive_deposit.md).
INPUTS: tuple[tuple[str, str, str], ...] = (
    ("data/Pielach/point_cloud_df.txt", THIRD_PARTY, PROFILES),
    ("data/Pielach/waveform_df.txt", THIRD_PARTY, PROFILES),
    ("data/Inn_DeepLearning", THIRD_PARTY, PROFILES),
    ("data/Inn_DeepLearning_labels", THIRD_PARTY, LABELS),
    ("data/Inn_DeepLearning_Labels_nolook", THIRD_PARTY, LABELS),
    *((f"runs/inn_testset/{fit}/methods.npz", DERIVED_SURVEY, TESTSET) for fit in TESTSET_FITS),
    *((f"runs/inn_testset/{fit}/fit.npz", DERIVED, MARGIN) for fit in TESTSET_FITS),
    *((f"runs/inn_testset/{fit}/fit_metrics.json", DERIVED, TESTSET) for fit in TESTSET_FITS),
    # Empty markers: evaluate_inn_testset refuses to score a fit without one.
    *((f"runs/inn_testset/{fit}/DONE", DERIVED, TESTSET) for fit in TESTSET_FITS),
    *((f"runs/ablation/{fit}/arms.npz", DERIVED_SURVEY, ABLATION) for fit in ABLATION_FITS),
    ("runs/ablation/cache/pielach_derived/features.parquet", DERIVED_SURVEY, BOOTSTRAP),
    ("runs/ablation/cache/inn_derived/features.parquet", DERIVED_SURVEY, BOOTSTRAP),
    ("runs/inn_testset/cache/inn_derived/features.parquet", DERIVED_SURVEY, INN_CACHE),
    ("runs/inn_testset/cache/inn_derived/waveform_grids_norm.npy", DERIVED_SURVEY, INN_CACHE),
    ("data_processed/features_v9.csv", DERIVED_SURVEY, PIELACH_17),
    ("data_processed/waveform_grids_norm.npy", DERIVED_SURVEY, PIELACH_17),
    ("pointclouds/labeled_pointcloud_final.csv", DERIVED_SURVEY, AUDIT),
    ("pointclouds/labeled_pointcloud_v10.csv", DERIVED_SURVEY, AUDIT),
    ("runs/ablation/cache/pielach_shipped/features.parquet", DERIVED_SURVEY, LEDGER),
    ("models/labeling/v6_deep.pt", DERIVED, LEDGER),
    ("models/labeling/v6_deep_stats.json", DERIVED, LEDGER),
    ("models/wcn_v9/wcn_refined.pt", DERIVED, LEDGER),
    ("models/wcn_v9/wcn_stats.json", DERIVED, LEDGER),
    ("models/wcn_v9/wcn_xgb.json", DERIVED, LEDGER),
    ("models/canopy_v1/metrics.json", DERIVED, LEDGER),
)

# Fetched from the public record instead of redistributed.
REFERENCED = ("data/Pielach/mandlburger_pielach_2024/Pielach_20241024_WSM.tif",)


def expand(rel: str) -> list[Path]:
    """Every file an INPUTS entry stands for, repo-relative."""
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"missing input: {rel}")
    if path.is_file():
        return [Path(rel)]
    return sorted(p.relative_to(ROOT) for p in path.rglob("*") if p.is_file())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def copy_inputs() -> list[dict]:
    """Copy every input into the archive tree; one manifest row per file."""
    rows = []
    for rel, kind, group in INPUTS:
        for file in expand(rel):
            target = ARCHIVE_DIR / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / file, target)
            rows.append({"path": file.as_posix(), "bytes": target.stat().st_size,
                         "sha256": sha256(target), "kind": kind, "needed_by": group})
    return rows


def write_manifest(rows: list[dict]) -> None:
    for destination in (ARCHIVE_DIR / MANIFEST_NAME, COMMITTED_MANIFEST):
        with destination.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def write_readme() -> None:
    """The README template with the commit the archive was built from."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    text = README_TEMPLATE.read_text().replace(COMMIT_PLACEHOLDER, commit)
    (ARCHIVE_DIR / README_NAME).write_text(text)


def total_bytes(rows: list[dict], kind: str | None = None) -> int:
    return sum(row["bytes"] for row in rows if kind is None or row["kind"] == kind)


def pack() -> int:
    """Gzip the archive tree; returns the compressed size in bytes."""
    with tarfile.open(TARBALL, "w:gz") as tar:
        tar.add(ARCHIVE_DIR, arcname=ARCHIVE_DIR.name)
    return TARBALL.stat().st_size


def mib(n: int) -> str:
    return f"{n / 2**20:,.1f} MiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tar", action="store_true", help="also write dist/archive.tar.gz")
    args = parser.parse_args()
    if ARCHIVE_DIR.exists():
        shutil.rmtree(ARCHIVE_DIR)
    ARCHIVE_DIR.mkdir(parents=True)
    rows = copy_inputs()
    write_manifest(rows)
    write_readme()
    kinds = ", ".join(f"{mib(total_bytes(rows, kind))} {kind}"
                      for kind in (THIRD_PARTY, DERIVED_SURVEY, DERIVED))
    print(f"{len(rows)} files, {mib(total_bytes(rows))} uncompressed ({kinds})")
    if args.tar:
        print(f"compressed: {mib(pack())} ({TARBALL.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
