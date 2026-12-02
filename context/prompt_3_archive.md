# Task 3 — build the reproducibility archive

Repository: `/home/chrisvenator/PycharmProjects/LidarWaterDetection`
(`source .venv/bin/activate`). Read `CLAUDE.md` first.

## Why

`python scripts/make_paper.py` regenerates every table, figure and headline
number of the paper and asserts 88 of them against
`context/paper_context.md`. It needs no model fit — but it does need inputs
that are all gitignored. Today the claim "one command reproduces the paper"
holds only on the author's machine. For submission it has to hold for a
reviewer, which means an archive with a DOI.

Your job is to make that archive and verify that it is sufficient — not to
upload it. Uploading is the author's step, and you should finish by telling
them exactly what to do.

## What is on disk

| Tree | Size | In git? | Needed by |
|---|---|---|---|
| `data/` | 918 MB | no | everything |
| `runs/` | 3.4 GB | no | §13–17 scores |
| `data_processed/` | 637 MB | no | Pielach waveform grids and features |
| `pointclouds/` | 204 MB | no | §11 Pielach audit |
| `models/` | 51 MB | no | `verify_ledger.py` only |
| `validation_results/` | 2.9 MB | **yes** | §11 reference matches |

Not all of this is needed. `runs/` in particular holds many superseded
audit directories (`runs/Inn_audit_*`, several of which are dead ends).

## The work

### 1. Find the true minimum

`scripts/make_paper.py` has a `required_inputs()` function listing exactly
what each group of numbers is regenerated from. Start there, not from the
directory listing. Determine the minimum set of files for:

- `python scripts/make_paper.py` (all 88 checks, 5 tables, 7 figures);
- `python src/diagnostics/verify_ledger.py`;
- `python src/diagnostics/diagnose_inn_margin.py`;
- `python src/diagnostics/evaluate_baselines.py`.

Verify the minimum empirically: copy the candidate set into a scratch tree
outside the repository, point the scripts at it (a symlinked tree or a
temporary clone is fine), and run them. Do not guess from the code alone,
and do not delete anything from the working repository to test this.

### 2. Decide what is raw data and what is derived

Two kinds of input need different treatment:

- **Third-party raw data.** `data/Pielach/` and
  `data/Inn_DeepLearning/` are survey data the author did not create. The
  Mandlburger reference subset is already public under CC-BY 4.0 (record
  `taz19-r6618`, DOI `10.48436/taz19-r6618`) and must be *referenced*, not
  redistributed — including `Pielach_20241024_WSM.tif`, which
  `scripts/download_pielach_data.sh` already fetches. For the two survey
  clouds, flag the licensing question to the author rather than deciding
  it: the archive may only contain what they have the right to publish.
- **Derived artefacts** — feature caches, waveform grids, saved run
  outputs, model checkpoints. These are ours to publish, and they are what
  makes the one-command claim work without a 2-hour fit.

Report the split clearly, with sizes, and mark anything the author must
clear before publishing.

### 3. Build it

Write `scripts/make_archive.py`:

- assembles the minimum set into `dist/archive/` (gitignore that path);
- writes `MANIFEST.csv`: relative path, size, SHA-256, and which group of
  numbers needs it;
- writes `ARCHIVE_README.md` saying what the archive is, how to place it
  next to a clone of the repository, the exact commands to run, their
  expected runtime, and the expected output ("all 88 headline checks match");
- prints the total size, compressed and uncompressed.

Keep the script under the repository's style rules: functions under ~30
lines, `pathlib` only, constants at the top, no bare `except`.

### 4. Verify it end to end

From a *fresh clone* of the repository in a temporary directory, plus the
archive unpacked beside it, run the four commands and confirm the checks
pass. Record what you ran and what it printed. If a path in any script
assumes something outside the archive, fix the archive, not the science
code — and if a script genuinely needs a code change to be portable, make
the smallest possible one and say so.

### 5. Prepare the deposit

Write `context/archive_deposit.md` for the author:

- recommended host (Zenodo is the default for a DOI; TU Wien Research Data
  is where the reference dataset lives and may be preferable — give both,
  with the trade-off);
- the metadata to enter: title, authors, licence recommendation for the
  derived artefacts, keywords, and the related-identifier link to
  `10.48436/taz19-r6618`;
- the exact upload steps, including what to do about files the author must
  clear first;
- the sentence to paste into the paper's data-availability section, with a
  placeholder for the DOI.

## Rules

- Don't change pipeline code, configs or any recorded number.
  `python scripts/make_paper.py` must still pass all 88 checks and
  `pytest -m golden` must stay green (6 tests, ~4 min).
- **Don't delete anything** from `runs/`, `data/`, `models/`,
  `data_processed/` or `pointclouds/`. If something looks superseded, list
  it as a candidate for the author to delete; do not act.
- The archive is built under `dist/`, which must be gitignored. Commit the
  script, the deposit instructions and the manifest — not the archive.
- New branch `archive` off `master`. Commit; **don't push**.

## Report back

- The minimum input set and its size, compressed and uncompressed.
- What you verified from a fresh clone, and the exact output.
- The licensing question: what is safe to publish, what the author must
  clear, and what must only be referenced.
- Anything in `runs/` that looks superseded, as a list for the author.
