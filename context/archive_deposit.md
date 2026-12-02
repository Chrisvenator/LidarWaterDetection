# Reproducibility archive — what it holds and how to deposit it

Written 2026-12-02 (branch `archive`). Build: `python scripts/make_archive.py
--tar` → `dist/archive/` and `dist/archive.tar.gz` (gitignored). The file
list with sizes and SHA-256 is committed as `context/archive_manifest.csv`;
the README that goes into the archive is `context/archive_readme.md` (the
script stamps the commit id into it).

**Nothing has been uploaded.** Uploading is the author's step, and section
3 has to be settled first.

---

## 1. The minimum input set

### How it was established

Not read from the code: each of the four commands was run under
`strace -f` in a scratch clone whose gitignored trees were symlinks to the
real ones, and every file it opened **or stat-ed** under `data/`, `runs/`,
`data_processed/`, `pointclouds/`, `models/` was collected.
`validation_results/` is tracked in Git and needs no archiving. All four
commands reproduced the committed outputs byte for byte in that run (tables,
`ledger_checks.json`, `inn_stratum_E_diagnosis.*`, `baseline_results.json`,
`baseline_tables.txt`; figure files differ only in embedded timestamps and
clip-path ids).

The first fresh-clone run then failed: `evaluate_inn_testset` refuses to
score a fit without an empty `DONE` marker, which is stat-ed but never
opened, and the first pass of the trace parser counted opens only. The
parser was extended to stat calls, which also found `models/wcn_v9/wcn_xgb.json`
(existence-checked by `verify_ledger.py`). Both are in the archive now.

### What the four commands need

60 files, **1,529.5 MiB uncompressed, 422.0 MiB as `archive.tar.gz`**
(gzip; the waveform text files dominate and compress well, the `.npy`
grids poorly).

| Needed by | Files | MiB | Kind |
|---|---|---|---|
| Site profiles (T4, `verify_ledger`): `data/Pielach/{point_cloud,waveform}_df.txt`, `data/Inn_DeepLearning/*` | 4 | 881.5 | third_party |
| Inn labels (§11–17, all four): `data/Inn_DeepLearning_labels/`, `data/Inn_DeepLearning_Labels_nolook/` | 21 | 35.9 | third_party |
| §15 Inn test set: `runs/inn_testset/inn_unified_seed4{2,3}_rep0/{methods.npz, fit_metrics.json, DONE}` | 6 | 4.2 | derived_survey / derived |
| §16 Inn E diagnosis: `runs/inn_testset/*/fit.npz` | 2 | 5.8 | derived |
| §13–14 ablation and unified bootstrap: 12 × `runs/ablation/<fit>/arms.npz` | 12 | 26.5 | derived_survey |
| §14 bootstrap diagnosis (fig 2): `runs/ablation/cache/{pielach,inn}_derived/features.parquet` | 2 | 57.3 | derived_survey |
| Inn features and grids (§15–17): `runs/inn_testset/cache/inn_derived/{features.parquet, waveform_grids_norm.npy}` | 2 | 203.4 | derived_survey |
| §17 Pielach baselines: `data_processed/{features_v9.csv, waveform_grids_norm.npy}` | 2 | 211.3 | derived_survey |
| §11 Pielach audit: `pointclouds/labeled_pointcloud_{final,v10}.csv` | 2 | 65.9 | derived_survey |
| Ledger (`verify_ledger`): `runs/ablation/cache/pielach_shipped/features.parquet`, `models/labeling/v6_deep.{pt,_stats.json}`, `models/wcn_v9/wcn_{refined.pt,stats.json,xgb.json}`, `models/canopy_v1/metrics.json` | 7 | 35.6 | derived_survey / derived |

Referenced, not copied: `data/Pielach/mandlburger_pielach_2024/Pielach_20241024_WSM.tif`
(55 KB inside `05_water_surface_model.7z`, TU Wien Research Data, DOI
10.48436/taz19-r6618, CC BY 4.0), SHA-256
`b2f93a659914ab1ce87e0bcc5b37b809d185639277aec3d8a8ed6f1973b9e094`; the
copy fetched from the public record during verification matched it.

Out of 5.2 GB of gitignored inputs, 1.5 GB is needed. Not needed by any of
the four commands: the raw `waveform_grids.npy` caches, all of
`runs/transfer/` (1.1 GB, only `measure_transfer.py`, i.e. the
supplementary transfer study), `runs/Inn_DeepLearning/`, `runs/Inn_audit_*`,
`runs/unified_bootstrap/`, `runs/Pielach/`, most of `models/`,
`data_processed/` except two files, and the 3 GB of LAZ, image and raw
archives of the reference dataset.

**Not covered by the archive:** the supplementary transfer study (§12,
`measure_transfer.py`) and the `[NOT REPRODUCIBLE WITHOUT FIT]` items of
§9. If the transfer study stays in the paper, its inputs need a second
trace and probably 1 GB more.

---

## 2. End-to-end verification from a fresh clone

Run 2026-12-02, after the `DONE` fix, exactly as `ARCHIVE_README.md`
says, in a temporary directory:

```bash
git clone <this repository> LidarWaterDetection && cd LidarWaterDetection
git checkout 3c9ef1f1713ee23f1af4d89ce9cf0fcfb7f3e958   # the commit stamped in the README
tar xzf dist/archive.tar.gz                              # 422.0 MiB
cp -r archive/data archive/runs archive/data_processed archive/pointclouds archive/models .
# water surface model from the public record, not from the archive:
curl -sfL https://researchdata.tuwien.ac.at/api/records/taz19-r6618/files/05_water_surface_model.7z/content -o .../05_water_surface_model.7z
7z x ...                       # SHA-256 b2f93a65...b9e094, matches the author's copy
python scripts/make_paper.py
python src/diagnostics/verify_ledger.py
python src/diagnostics/diagnose_inn_margin.py
python src/diagnostics/evaluate_baselines.py
```

Printed:

```
make_paper exit 0 60 s
verify_ledger exit 0 419 s
diagnose_inn_margin exit 0 35 s
evaluate_baselines exit 0 27 s
all 88 headline checks match the recorded values
paper artefacts regenerated; no number needed a fit
```

Afterwards `git status` in the clone showed only the eight figure files
modified (PDF/SVG metadata: timestamps and clip-path ids). Every file in
`paper/tables/` — including `ledger_checks.json` and
`inn_stratum_E_diagnosis.{csv,json}` — was byte-identical to the
committed version, and `runs/baselines/baseline_results.json` and
`baseline_tables.txt` were byte-identical to the author's. The manifest's
SHA-256 sums all matched after unpacking.

**What this does not cover.** The run reused the author's Python
environment (Python 3.12.3, package versions listed in the README); the
clone's own `src/` was imported, as `strace` confirmed, but a fresh
`pip install` was not tested. Two environment facts found on the way and
written into the README: `torch` is imported by the scoring code (install
the `deep` extra), and `evaluate_baselines.py` imports `rasterio`, which
`pyproject.toml` does not declare. The clone came from the local
repository, not from GitHub; the branch is not pushed.

---

## 3. Licensing — must be settled before upload

Three kinds, recorded per file in `MANIFEST.csv`:

| Kind | MiB | What | Status |
|---|---|---|---|
| `third_party` | 917.3 | The two survey clouds and waveforms; the Inn label files | **Author must clear** |
| `derived_survey` | 598.3 | Our outputs that still contain the survey: per-point `x, y, z` in every `arms.npz`, `methods.npz`, feature cache and classified cloud; `reflectance_dB` in the feature caches and clouds; waveform grids that are a resampling of the recorded waveforms | **Same clearance as the surveys** |
| `derived` | 13.8 | Per-point probabilities (`fit.npz`), model weights, metrics, `DONE` markers | Ours; no survey content |
| referenced | — | `Pielach_20241024_WSM.tif` | Public, CC BY 4.0; **do not redistribute**, link the DOI |

**The questions only the author can answer:**

1. **Pielach clouds** (`data/Pielach/point_cloud_df.txt`, `waveform_df.txt`).
   `data/ReadMe.txt` describes them as a section of the Pielach survey of
   October 2024, downsampled to 15 cm (1.6 million to 250k points), and
   links the Mandlburger et al. (2025) paper — the same campaign as the
   CC BY 4.0 record 10.48436/taz19-r6618. It states no licence. **Were they produced from the public record, or
   handed over separately (e.g. in a course, with the waveform export)?**
   The record publishes classified point clouds and raw `.7z` LiDAR
   archives; whether it publishes per-point waveforms in this form was not
   checked. If the file derives from CC BY 4.0 data, redistribution is
   allowed with attribution; if it was given to you under other terms, ask
   the provider (TU Wien, Department of Geodesy and Geoinformation).
2. **Inn clouds** (`data/Inn_DeepLearning/`). No readme or licence is on
   disk. Who surveyed it, and may it be published? Until answered, treat it
   as **not publishable**.
3. **Inn labels.** You drew them, but each `.asc`/`.txt` row stores
   coordinates and reflectance copied from the Inn cloud, so they inherit
   the Inn question. If Inn cannot be published, the labels can be
   re-exported as point indices only (row numbers into the cloud) — that
   is a code change to the loader and is not done.

**Consequences:**

- *Both surveys cleared:* publish the whole archive.
- *Pielach cleared, Inn not:* the Inn numbers (§13–17, T1–T3, T5 Inn
  columns) cannot be reproduced by a third party. Publish the Pielach part
  and the `derived` files, and state that the Inn data is available from
  its owner on request. `make_paper.py` will then stop at its input check;
  it has no Pielach-only mode.
- *Neither cleared:* only 13.8 MiB of `derived` files can be published,
  which reproduces nothing on its own. A restricted-access deposit (below)
  is then the realistic option.

---

## 4. Where to deposit

| | Zenodo | TU Wien Research Data |
|---|---|---|
| Who may deposit | Anyone | Active TU Wien members (staff and students), after the repository team grants upload rights |
| Size | 50 GB and 100 files per record | 75 GiB per record |
| DOI | Yes; a version DOI and a concept DOI covering all versions | Yes (DataCite, same as the reference record) |
| Restricted access | Yes: open, embargoed, restricted (on request with justification) or closed | Check with the repository team |
| Cost | Free | Free for members; large projects may incur costs |
| Fit | Default for paper archives; links to GitHub releases | Next to the reference dataset (`taz19-r6618`), same institution and community |

**Recommendation.** If you are a TU Wien member and the Pielach data
came from TU Wien, deposit at **TU Wien Research Data**: it sits beside the
reference record, the provider can check the licence question in-house,
and restricted access can be arranged with them. Otherwise **Zenodo**.
Either way upload **three files**, not the tree: `archive.tar.gz`,
`MANIFEST.csv` and `ARCHIVE_README.md` (Zenodo's 100-file limit would
otherwise be close at 60 files plus any additions).

Sources (2026-12-02): Zenodo general policies
https://about.zenodo.org/policies and size FAQ
https://support.zenodo.org/help/en-gb/1-upload-deposit/80-what-are-the-size-limitations-of-zenodo;
TU Wien Research Data FAQ
https://www.tuwien.at/en/research/rti-support/research-data/info-and-guidelines/preserving-and-publishing/tuw-data-repository-faq
and about page https://researchdata.tuwien.ac.at/tuw/about. The quota
figures were read from search-result summaries of those pages, not from
the pages themselves; check them in the upload form.

### Metadata

- **Resource type:** Dataset.
- **Title:** "Reproducibility archive for: label-free water and land
  classification of full-waveform topo-bathymetric LiDAR" (match the final
  paper title).
- **Creators:** the paper's authors, with ORCID iDs and affiliations.
- **Description:** paste the first two paragraphs of `ARCHIVE_README.md`,
  the kind table from section 3, and "Regenerates and checks 88 headline
  numbers, all tables and figures; no model fit required."
- **Version:** the Git commit id stamped in `ARCHIVE_README.md`.
- **Licence:** for the `derived` files, **CC BY 4.0** — the same as the
  reference dataset, and what reviewers expect for data. Code stays under
  the repository's MIT licence and is not part of the deposit. For
  `third_party` and `derived_survey` files the licence is whatever the
  survey owners allow; if Pielach is CC BY 4.0-derived, keep CC BY 4.0 and
  credit Mandlburger et al. (2025) in the description.
- **Keywords:** topo-bathymetric LiDAR; full-waveform; green laser;
  water–land classification; weak supervision; RIEGL VQ-840-GL; Pielach;
  Inn; reproducibility.
- **Related identifiers:**
  - `10.48436/taz19-r6618` — *References* (or *Is derived from*, if the
    Pielach cloud is confirmed to come from it). Resource type: Dataset.
  - `https://github.com/Chrisvenator/LidarWaterDetection` — *Is
    supplement to* / *Is compiled by*. Resource type: Software.
  - The paper's DOI, once it exists — *Is supplement to*.

### Upload steps

1. Settle section 3. Record the answers in this file.
2. If a part cannot be published, remove its rows from `INPUTS` in
   `scripts/make_archive.py` (or add a flag for it), rebuild, and say in
   `context/archive_readme.md` what is missing and whom to ask.
3. Push the branch, tag the commit the archive names
   (`git tag archive-v1 <commit>`; push the tag), so the README's
   `git checkout` works for anyone.
4. `python scripts/make_archive.py --tar` on that commit.
5. Verify once more as in section 2, ideally on a second machine.
6. Create the record (Zenodo: *New upload*; TU Wien: *New upload* after
   rights are granted). Reserve the DOI first, so it can go into the
   README and the paper before publishing.
7. Upload `dist/archive.tar.gz`, `dist/archive/MANIFEST.csv`,
   `dist/archive/ARCHIVE_README.md`. Fill in the metadata above. Set
   access (open, or restricted if section 3 requires it).
8. Publish. Put the DOI into `context/archive_readme.md`, the paper's
   data-availability section, and the repository README.

### Data-availability sentence for the paper

> The code, including the one-command regeneration of every number, table
> and figure in this paper (`python scripts/make_paper.py`), is available at
> https://github.com/Chrisvenator/LidarWaterDetection (commit `<COMMIT>`).
> The saved model outputs, feature caches and evaluation labels needed to
> run it without fitting any model are archived at `<ARCHIVE DOI>`
> [`<licence and access conditions>`]. The Pielach reference classification
> and water surface model are published by Mandlburger et al. (2025),
> https://doi.org/10.48436/taz19-r6618 (CC BY 4.0). `<Inn survey: source and
> access conditions, once known.>`

---

## 5. Candidates for deletion (the author's decision; nothing was deleted)

None of these is read by the four paper commands. Some are read by other
scripts, noted.

| Path | Size | Why it looks superseded | Still read by |
|---|---|---|---|
| `runs/Inn_audit_all`, `_base`, `_refit`, `_refit2`, `_refit_all`, `_ru`, `_ru_mf` | 202 MB total | 2026-11-11 audit runs; their numbers were withdrawn or superseded by `runs/ablation` and `runs/inn_testset` (§11) | `src/diagnostics/audit_inn_labels.py` (to re-run the §11 audit) |
| `runs/ablation/cache/inn_derived/` | 380 MB | Byte-identical copy of `runs/inn_testset/cache/inn_derived/` (all three files) | `make_paper.py` reads its `features.parquet` (28 MB); the two grids (352 MB) only matter for re-fits |
| `runs/ablation/cache/*/waveform_grids.npy`, `runs/inn_testset/cache/inn_derived/waveform_grids.npy` | 710 MB | Un-normalised grids; no paper command reads them | Re-fits regenerate or read them |
| `runs/Inn_DeepLearning/` | 415 MB | `run_dataset.py --fit` output from before the unified configuration | Docs refer to it as an example output |
| `runs/unified_bootstrap/` | 0.6 MB | §14 development diagnosis; final numbers come from `runs/ablation` | `diagnose_bootstrap.py` writes it |
| `runs/transfer/` | 1.1 GB | Not superseded — the §12 supplementary study — but not needed if §12 is dropped from the paper | `measure_transfer.py` |
| `data/REORG_UNDO.sh` | small | Leftover of a folder reorganisation | — |

If you delete any of these, re-run `python scripts/make_paper.py` and the
three diagnostics afterwards; they do not depend on them, but check.
