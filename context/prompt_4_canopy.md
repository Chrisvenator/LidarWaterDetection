# Task 4 — an elevation-free canopy bootstrap, or a measured decision not to

Repository: `/home/chrisvenator/PycharmProjects/LidarWaterDetection`
(`source .venv/bin/activate`). Read `CLAUDE.md` first, especially
"Running on a Different Survey" and the five failure modes.

**Optional work.** The paper is submittable without it, with the dependency
stated as a limitation. Do it only if the author has said to.

## Why

The paper's claim is that no elevation threshold enters the training labels.
That is now true of the water/land bootstrap — `BootstrapConfig(method="sheet")`
labels from a per-cell dense surface layer and the reflectance of that layer
(`context/paper_context.md` §14). It is **not** true of the canopy stage,
which still bootstraps from two absolute elevations measured on the Pielach
valley:

```python
# src/lidarwater/config.py, CanopyConfig
z_canopy_min: float = 263.283   # above this = 100% canopy (training label)
z_clear_max: float  = 260.1     # below this = 0% canopy (training label)
```

Those numbers are Pielach's. `derive_site_config` rebases them like every
other absolute z, so other sites are not broken, but the *design* still says
"canopy is what is high up", which is the same reasoning the sheet bootstrap
replaced for water.

Note what the stage already does right: it never uses `z` as a model
*feature*, it uses a water-aware ground reference (otherwise water depth
masquerades as vegetation height), and it refuses to run at all on a site
with no vegetation (`CanopyConfig.min_canopy_frac`).

## The hard constraint — read this before planning anything

**Both test sets are used up.** The Mandlburger matches (Pielach) and the
no-look regions (Inn) have each been scored once under a protocol frozen
beforehand. The canopy stage feeds `pointclouds/labeled_pointcloud_final.csv`,
which is what §11's F1 0.911 is measured on. So:

- You may **not** score a new canopy variant against either test set and
  report the better one. That is tuning on the test set, and it would
  invalidate the paper's central methodological claim.
- You may measure **agreement with the current canopy output**, class
  balances, held-out cross-validation within the bootstrap labels, and
  behaviour on Inn (which has almost no canopy: 1.3% of points stand >3 m
  above ground, so the stage should stay switched off there).
- If the new bootstrap looks good and the author wants it in the paper's
  headline numbers, that needs a **new protocol file, committed before the
  run**, in the style of `context/inn_testset_protocol.md` and
  `context/baseline_protocol.md`, with a criterion stated in advance.
  Propose it; do not execute it unilaterally.

Deliver the method and the evidence that does not touch the test sets. Say
clearly at the end whether a protocol-governed re-score is worth asking for.

## Read first

- `context/canopy_plan.md` — full design and iteration log of the current stage.
- `src/lidarwater/_stages/canopy.py` and `CanopyConfig` in
  `src/lidarwater/config.py`.
- `context/paper_context.md` §14 (how the sheet bootstrap replaced z-bands
  for water — the pattern to follow) and §16.
- `src/diagnostics/diagnose_bootstrap.py` — the diagnostic style to reuse.

## The work

### 1. Diagnose, before designing

Measure on Pielach what the z-bands actually buy: how many points each band
labels, how pure those labels are against the current model's output, and
what the stage would lose if the bands were simply removed. Write the
numbers down. The water case taught that the obvious replacement can be
much worse (`method="surface"` scored F1 0.290 against the z-bands' 0.634),
so the diagnosis decides the design, not the other way round.

### 2. Design an elevation-free bootstrap

The signals available without absolute elevation, all already computed or
cheap: echo rank within the pulse (waveform-row hashing recovers shared
pulses), height above the **water-aware ground reference** (which is
relative, not absolute, and therefore allowed), the count of neighbours
overhead, echo ratio, and waveform shape. The existing "open-sky-low" rule
is already elevation-free and is a good model for the style.

A promising direction, by analogy with the sheet bootstrap: a cell is
canopy where returns are spread over metres with multiple echoes per pulse
and something stands above the ground reference, and clear where the column
is a single dense layer. Test that against the diagnosis rather than
assuming it.

Add it as a new option (for example `CanopyConfig.bootstrap="structure"`)
with the **current z-band behaviour as the unchanged default**, exactly as
`BootstrapConfig.method` did. `pytest -m golden` must stay green because it
runs the defaults.

### 3. Evaluate without touching the test sets

- Agreement with the current canopy labels on Pielach, per class, with the
  disagreements characterised (where are they, what do they look like).
- Cross-validated metrics within the new bootstrap labels, as
  `train_canopy.py` already reports for the current ones.
- Inn: confirm the stage still declines to run (1.3% above-ground fraction,
  below `min_canopy_frac`), and that nothing in the change can switch it on.
- A figure in the style of `scripts/paper_figures.py`: a Pielach
  cross-section with both bootstraps' labels side by side.

## Practical notes

- Fits take about **2 hours**. Launch them detached:
  `setsid nohup python ... > log 2>&1 & disown`. At most two in parallel —
  seven at once caused `torch.OutOfMemoryError`.
- **Never** wait with `while pgrep -f "script.py"`: that pattern matches its
  own bash command line and loops forever. Wait on a PID with `kill -0`, or
  on a done-marker file.
- Outputs to `runs/canopy_elevation_free/`. Never write into the repo-level
  `models/`, `pointclouds/` or `data_processed/` trees.

## Rules

- The default configuration must not change. `pytest -m golden` green (6
  tests, ~4 min); `python scripts/make_paper.py` still passes all 88 checks.
- Measure, don't recall: every number needs a command or a file and line.
- New branch `canopy-elevation-free` off `master`. Commit; **don't push**.

## Deliverables

1. The new bootstrap option, defaulted off, with tests if the repository's
   test style covers that area.
2. `src/diagnostics/diagnose_canopy_bootstrap.py` regenerating every number.
3. A new section in `context/paper_context.md`, §18, with the diagnosis, the
   design, the agreement numbers and an honest verdict.
4. Updated `context/canopy_plan.md` and the `CLAUDE.md` canopy paragraph.

## Report back

- What the z-bands were actually buying.
- Whether the elevation-free bootstrap matches them, and on what evidence.
- Whether you recommend asking the author for a protocol-governed re-score,
  and what the criterion should be. If the honest answer is "not worth it,
  state the dependency as a limitation", say that.
