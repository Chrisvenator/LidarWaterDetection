# Task: freeze the evidence and build the paper's figures and tables

## Why

The evidence for a methods paper is complete (`context/paper_context.md`
§11–15). The paper's claim: one label-free configuration classifies water
and land on two very different surveys; it matches an elevation rule where
elevation is right and beats it where elevation is wrong (Inn strata C, D),
with a known limit on bright shallow water at the bank (Inn E, Pielach
margin under-call).

After today no long autonomous session will be available. So this session
leaves the repo in a state where anyone can regenerate every number and
figure in the paper with one command, and where every number in
`paper_context.md` has been checked. **No new evaluations, no tuning, no
re-scoring against test labels.** Both test sets (Mandlburger matches, Inn
no-look regions) are used up. Figures only re-plot results that already
exist.

## Read first

- `CLAUDE.md`.
- `context/paper_context.md` in full, especially §3, §4, §9, §13–15.
- `context/inn_testset_protocol.md`.
- The `dataviz` skill, before writing any plotting code.

## Part 1 — one-command reproduction

Write `scripts/make_paper.py`. It must:

- regenerate every table and figure below from data on disk and existing
  run outputs under `runs/`. It may re-run the existing diagnostic scripts'
  scoring functions (`evaluate_inn_testset.py`, `ablate_models.py`,
  `diagnose_bootstrap.py`, `audit_pielach_validation.py`) on saved model
  outputs, but must **not** fit anything;
- write to `paper/figures/` and `paper/tables/` (create the folder; commit
  the generated PNG/PDF and the table files, they are small);
- assert that each regenerated headline number matches the value recorded
  in §13–15 to the reported precision, and fail loudly if not.

If a number cannot be regenerated without a fit (the run output is
missing), say which, mark it **[NOT REPRODUCIBLE WITHOUT FIT]** in
`paper_context.md`, and move on. Don't launch fits.

## Part 2 — figures (publication grade, vector PDF + PNG)

1. **Study sites and label sets.** Pielach with the 28 reference blocks; Inn
   with the no-look regions coloured by stratum (A/B/C/D/E).
2. **Bootstrap diagnosis.** Per-cell top surface vs dense sheet on Pielach
   (canopy crowns vs water); reuse the §14 cell-map logic.
3. **Where elevation fails.** Inn cross-section(s) through
   Land_below_waterline and Landzunge: points coloured by truth, with the
   water-level plane and the pipeline's labels vs the elevation rule's.
   This is the paper's key figure.
4. **The limit.** Same treatment for geometry-water (Inn E) and a Pielach
   margin section from `validation_results/tables/per_point_matches.csv`.
5. **Pielach result map.** Pipeline vs Mandlburger reference: agreement,
   false negatives, false positives.
6. **Method schematic.** Bootstrap → model → geometry → (canopy), as a clean
   SVG/PDF diagram.

## Part 3 — tables

- T1: headline results, both sites, all methods (pipeline flags off/on,
  bootstrap alone, elevation rule, reflectance threshold), with intervals.
- T2: Inn strata A–E.
- T3: ablation (§13): what each stage contributes.
- T4: site profiles (measured values, CLAUDE.md "Measured site profiles";
  re-measure them with `derive_site_config`, no fit needed).

## Part 4 — check everything else

- Every **[VERIFY]** or unverified number in `paper_context.md` §3 that can
  be measured without a fit or the Mandlburger raw data: measure it and
  update the entry with its source. Includes the five failure-mode
  magnitudes in CLAUDE.md "Running on a Different Survey" (7.8% → 87%
  energy capture, 48.6% / 0.78% gate pass, 79 → 13,481 candidates, noise
  shifts, 17.9% invented bed), canopy metrics, and the site-profile
  paragraph. Wrong numbers: correct them in CLAUDE.md and
  `paper_context.md` and list them in your report.
- Inn E diagnosis, **diagnose only**: why are the 36 bright shallow points
  called land? Read the saved run outputs (`deep_proba`, bootstrap label,
  geometry decision, `z_above_surface`). Say whether it is the same 0.5
  `deep_proba` guard as Pielach. Do not change anything.
- Rewrite `paper_context.md` §4 (figures) and §9 (checklist) for the
  methods paper; mark the transfer figures as supplementary.
- If the shipped Pielach `v6_deep.pt` still fails to load in the library
  because of old layer names, note it in §9 as a known issue; don't fix it.

## Rules

- No fits, no pipeline or config changes, `pytest -m golden` stays green.
- Don't touch or re-download the Mandlburger data.
- Measure, don't recall: every number needs a command or file and line.
- New branch `paper-freeze` off `master`. Commit in logical steps. Don't push.

## When you're done

Report to me, briefly:
- does `python scripts/make_paper.py` regenerate everything, and which
  numbers it could not;
- numbers you corrected;
- the Inn E diagnosis;
- anything that weakens the claim above.
