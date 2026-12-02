# Reproducibility archive — label-free water/land classification of full-waveform topo-bathymetric LiDAR

This archive holds the inputs that the paper's numbers are regenerated
from. With it, one command re-scores every saved model output, asserts 88
headline numbers against the values recorded in the paper's working notes,
and rebuilds every table and figure. **No model is fitted**; nothing needs a
GPU.

Code lives in the Git repository, not here:
`https://github.com/Chrisvenator/LidarWaterDetection`, commit
`ARCHIVE_COMMIT` (the commit this archive was built from). Every path in this archive is relative to the root
of a clone of that repository.

## Contents

`MANIFEST.csv` lists every file with its size, SHA-256, its *kind*, and the
group of numbers that needs it.

- `kind = derived` — produced by this project: saved model outputs
  (`runs/ablation/*/arms.npz`, `runs/inn_testset/*/methods.npz`), feature
  caches, waveform grids, classified point clouds.
- `kind = third_party` — the two survey point clouds and their waveforms
  (`data/Pielach/`, `data/Inn_DeepLearning/`) and the Inn evaluation labels,
  which store coordinates and reflectance taken from the Inn survey.

Not included, because it is published elsewhere and must be fetched from
its own record: the reference water surface model
`Pielach_20241024_WSM.tif` from Mandlburger et al. (2025), TU Wien Research
Data, DOI 10.48436/taz19-r6618, CC BY 4.0. Step 3 below fetches it.

## Steps

```bash
# 1. Code, at the commit the archive was built from
git clone https://github.com/Chrisvenator/LidarWaterDetection.git
cd LidarWaterDetection
git checkout ARCHIVE_COMMIT

# 2. Inputs: unpack this archive and copy its trees into the clone
tar xzf /path/to/archive.tar.gz            # creates ./archive/
cp -r archive/data archive/runs archive/data_processed archive/pointclouds archive/models .
#   (or rsync -a archive/ ./ --exclude MANIFEST.csv --exclude ARCHIVE_README.md)

# 3. The reference water surface model, from its own record (55 KB)
mkdir -p data/Pielach/mandlburger_pielach_2024
curl -fL https://researchdata.tuwien.ac.at/api/records/taz19-r6618/files/05_water_surface_model.7z/content \
     -o data/Pielach/mandlburger_pielach_2024/05_water_surface_model.7z
7z x -y -odata/Pielach/mandlburger_pielach_2024 data/Pielach/mandlburger_pielach_2024/05_water_surface_model.7z
sha256sum data/Pielach/mandlburger_pielach_2024/Pielach_20241024_WSM.tif
#   expected: b2f93a659914ab1ce87e0bcc5b37b809d185639277aec3d8a8ed6f1973b9e094

# 4. Environment (Python 3.12)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[deep]" rasterio   # torch is imported by the scoring code (CPU build is enough);
                                    # rasterio reads the water surface model and is not in pyproject.toml
#   Versions the archive was verified with: Python 3.12.3, numpy 2.4.4, pandas 3.0.2,
#   scipy 1.17.1, scikit-learn 1.8.0, xgboost 3.2.0, torch 2.11.0, pyarrow 25.0.0,
#   matplotlib 3.10.8, rasterio 1.5.0, shapely 2.1.2, laspy 2.7.0, pyproj 3.7.2.
#   Other versions may change last digits of a few numbers and fail a check.

# 5. Regenerate
python scripts/make_paper.py
python src/diagnostics/verify_ledger.py
python src/diagnostics/diagnose_inn_margin.py
python src/diagnostics/evaluate_baselines.py
```

## Expected output and runtime

Measured on the author's machine (CPU only, many cores; budget 2–4× on a
laptop):

| Command | Runtime | Writes | Last lines printed |
|---|---|---|---|
| `scripts/make_paper.py` | ~1 min | `paper/tables/`, `paper/figures/` | `all 88 headline checks match the recorded values` … `paper artefacts regenerated; no number needed a fit` |
| `src/diagnostics/verify_ledger.py` | ~7 min | `paper/tables/ledger_checks.json` | the JSON report, then `wrote .../paper/tables/ledger_checks.json` |
| `src/diagnostics/diagnose_inn_margin.py` | ~35 s | `paper/tables/inn_stratum_E_diagnosis.{csv,json}` | the JSON report |
| `src/diagnostics/evaluate_baselines.py` | ~1.5 min | `runs/baselines/baseline_results.json`, `baseline_tables.txt` | — |

The three diagnostic scripts do not assert; their outputs should be
byte-identical to the committed `paper/tables/ledger_checks.json`,
`paper/tables/inn_stratum_E_diagnosis.*` and to the baseline tables
recorded in the repository's notes.

`scripts/make_paper.py` must end with

```
all 88 headline checks match the recorded values
...
paper artefacts regenerated; no number needed a fit
```

and rewrites `paper/tables/` and `paper/figures/`. The tables come out
byte-identical to the committed ones; figure files differ only in embedded
timestamps and clip-path ids. If a saved input is missing, the script stops
before writing anything and names it, prefixed `[NOT REPRODUCIBLE WITHOUT
FIT]`; if any regenerated number differs from the recorded value, it stops
and lists the mismatch.

## Verify the files

```bash
python - <<'EOF'
import csv, hashlib, pathlib
bad = [r["path"] for r in csv.DictReader(open("archive/MANIFEST.csv"))
       if hashlib.sha256(pathlib.Path(r["path"]).read_bytes()).hexdigest() != r["sha256"]]
print("all files match" if not bad else bad)
EOF
```
