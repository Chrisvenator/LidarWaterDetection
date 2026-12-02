# Task 5 — the supplementary transfer figures

Repository: `/home/chrisvenator/PycharmProjects/LidarWaterDetection`
(`source .venv/bin/activate`). Read `CLAUDE.md` first.

**Optional work**, and small. The paper's main claim does not need it; the
supplementary transfer study is more convincing with pictures than with the
current markdown tables.

## Why

`context/paper_context.md` §12 and `context/cross_site_transfer.md` record a
re-measured result: waveform features do not transfer between the two
surveys. Within a site, AUC is 0.890 (Pielach, against the Mandlburger
matches) and 0.993 (Inn, against the regions). Across sites, Pielach→Inn is
0.43–0.65, which is chance, and Inn→Pielach is 0.63–0.73, which is weak.
Reflectance rank does not transfer either (0.601).

Everything needed is already computed in
`runs/transfer/transfer_results.json`. No fit, no new measurement.

## The four figures

Listed in `context/paper_context.md` §4 under "Supplementary (transfer
study, §12) — not built":

1. **Transfer matrix** — 2×2 trained × tested AUC with the within-site
   diagonal. This *is* the finding; today it is only a table.
2. **Per-feature water−land shift, both sites side by side** — a dumbbell or
   slope plot. Shows at a glance which features die or reverse on the other
   site (`gap_ratio`, `n_gaps`, `n_clusters`, `max_amp_norm_by_energy`).
3. **Reflectance in absolute dB against percentile rank**, the two sites
   overlaid. Shows why neither the absolute scale nor the rank transfers;
   note that §12 withdrew the old claim that rank does transfer.
4. **Waveform archetypes** — mean normalised waveform for water and land,
   Pielach and Inn, as a 2×2 panel. Makes the recording difference physical
   rather than statistical: Inn's echo is 69 samples wide at half maximum,
   Pielach's is 3.

## How

- Extend `scripts/paper_figures.py` in its existing style: `use_style()`,
  the module's colour constants, `save()`, `PAGE_WIDTH_IN`, vector PDF plus
  300 dpi PNG. Do not invent a second style system, and do not restyle the
  existing figures.
- Wire them into `scripts/make_paper.py` alongside figures 1–7, named
  `figS1_transfer_matrix` … `figS4_waveform_archetypes`.
- Read the numbers from the saved report, not from a fresh computation,
  wherever the report already holds them. If a figure needs something the
  report lacks, take it from the cached features
  (`runs/ablation/cache/*/features.parquet`, and the waveform grids listed
  in `required_inputs()` in `make_paper.py`) — **never from a fit**.
- Add assertions to `make_paper.py` for any number a figure prints as text,
  the same way the existing headline checks work.
- Update `context/paper_context.md` §4: move these from "not built" into a
  supplementary table, and update the figure count in `paper/README.md`.

## A caution about the one withdrawn number

§12 withdrew an earlier reflectance-transfer figure of 0.958, which was an
artefact of the 65 picked points' unusually bright land sample. Figure 3
must not reintroduce it. If you plot anything on the 65 points, label them
as what they are and keep them out of any headline.

## Rules

- No fits, no pipeline or config changes, no re-scoring of either test set.
- `python scripts/make_paper.py` must still pass all its checks (88 before
  you add any), and `pytest -m golden` must stay green.
- Outputs to `paper/figures/`. Commit the generated PDF and PNG, as the
  existing figures are committed.
- New branch `transfer-figures` off `master`. Commit; **don't push**.

## Report back

- The four figures, and anything in the transfer story that looks different
  once plotted than it does in the table. A plot that contradicts the text
  is the most valuable thing this task can produce — say so plainly rather
  than adjusting the figure.
