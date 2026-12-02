# Task 1 — read the sources the paper leans on, and fix what they change

Repository: `/home/chrisvenator/PycharmProjects/LidarWaterDetection`
(`source .venv/bin/activate`). Read `CLAUDE.md` first.

## Why

The paper is a methods paper: one label-free configuration classifies water
and land on two topo-bathymetric LiDAR surveys, derived per survey from four
measurements of the cloud. Evidence is complete and frozen
(`context/paper_context.md` §11–17). What is not done is the reading.

`context/related_work.md` (2026-11-16) has 77 entries, but only **7 were read
in full**, 36 at abstract level, and **20 are bibliographic records only**.
The paper cannot cite at a level the file does not support, and two entries
decide how §17 is allowed to be worded.

Every citation in the paper will come from your output. A fabricated or
misattributed reference is the worst possible failure here. If you cannot
open something, say so and leave the status mark as it is. Never fill a gap
from memory.

## Read first

- `context/related_work.md` in full, especially "How to read the status
  marks", the gaps table near the end, "Positioning", and "Baseline
  candidates".
- `context/paper_context.md` §6 (anchors with per-anchor status), §17
  (the baseline results), §9 (checklist).
- `context/baseline_protocol.md` §3, which states exactly what our B2 and B3
  implement.

## The work, in priority order

### 1. C4 — Shaker, Yan and LaRocque (2019), *ISPRS J.* 152, 94–108, DOI `10.1016/j.isprsjprs.2019.04.005`

**This is the paper most likely to be held against the novelty claim**, and
it was read only as a truncated abstract. It proposes automatic training-data
selection (a GMM on the elevation/intensity histogram) followed by a
supervised classifier — the closest published analogue to our
bootstrap-then-train design, and the design our baseline B2 reimplements.

Establish, quoting the text:

- the exact feature set the GMM runs on, and how the water component is
  identified;
- how the selected samples train the classifier, and which classifier;
- the reported accuracy, and on what data (Optech Titan, three-wavelength
  topographic LiDAR — not green waveforms);
- **whether it addresses land lying below the water level at all**;
- whether it claims the label-free property we claim.

Then answer the question that matters for us: **is our B2 a fair
reimplementation of its design?** `context/baseline_protocol.md` §3 fixes B2
as a two-component `GaussianMixture` on standardised `z` and
`reflectance_dB`, water being the component with the lower mean standardised
z, optionally followed by our own XGBoost head. If the published method
differs in a way that would change its performance, **do not re-run or
re-score anything** — the protocol is frozen and both test sets are used.
Instead, write down precisely how it differs, and rewrite the wording in
§17 and in `related_work.md` so the paper describes B2 as "a GMM on
elevation and reflectance, in the spirit of C4" rather than as C4 itself,
if that is what the text supports.

### 2. C5 — Liang, Zhao, Zhao and Zhou (2021), *Remote Sensing* 13(18), 3628, DOI `10.3390/rs13183628`

Open access at mdpi.com; it was not machine-readable on the last attempt, so
try again (try the PDF link directly). Our B3 reimplements it: k-means on the
normalised waveform grid, then DBSCAN on positions, with points DBSCAN calls
noise flipped to the other class.

Establish: the feature set it clusters (the abstract says waveform amplitude
is the best single feature — which features exactly?), how k-means is
initialised and how clusters are assigned to water and land, and exactly what
the DBSCAN step does with mislabelled waveforms. Then make the same
fair-reimplementation judgement as for C4, with the same rule: **describe,
do not re-run**.

Note for both: B3 was published for an infrared channel and we run it on
green waveforms. Check whether the paper's method depends on infrared-specific
behaviour (water absorbs infrared almost completely; green penetrates), and
say how that should be worded.

### 3. The anchors the paper actually leans on

From the gaps table in `related_work.md`, read and upgrade the status of:

- **M3**, the 2020 VQ-840-GL sensor paper — record only, and the paper
  describes the sensor.
- **W2, W2b, W2c, W2d, W8** (Wagner 2006, Mallet & Bretar 2009, Jutzi &
  Stilla 2006, Roncat 2011, Wang 2015) — record only; these back the
  full-waveform decomposition background. Elsevier pages returned 403 last
  time; try author copies, institutional repositories, ResearchGate only to
  locate a legitimate copy, or Semantic Scholar abstracts. Abstract level is
  enough for background citations — mark honestly which is which.
- **R3** (Guenther 2000, Philpot 2019) — unverified; these back the physics
  of green-wavelength bathymetry, including the shallow-water limit where
  surface and bottom echoes merge. **§6.4 and §7 of `paper/draft.md` claim
  that limit is physical**, so at least one real citation is needed for it.
- **L4** — check the author list and proceedings pages; the paper cites it as
  the existing masked autoencoder on full-waveform LiDAR, which bears on our
  novelty claim.
- **Lee 2013** (pseudo-labelling) — unverified.

Leave C2, C14, C15, Point-BERT, Audio-MAE, Höfle & Pfeifer 2007 and Wagner
2010 as records if that is all you can confirm; they are background.

### 4. Two wording fixes already identified

- `related_work.md` S3: **no public source documents an "SVB export
  format"**. What is documented is the instrument's two waveform recording
  modes. Make sure `CLAUDE.md`, `paper_context.md` §12 and `paper/draft.md`
  §3 do not claim more than that. Report any place that still does.
- The reference dataset uses ASPRS class 43 for "water column (outlier)",
  not the Topo-Bathy profile's "submerged object". Correct that wording
  wherever it appears.

## Tools

`WebSearch` and `WebFetch` are available. The Exa MCP server needs
authorisation (`/mcp` in an interactive session) and may be unavailable —
work without it rather than asking for credentials. Prefer publisher pages,
DOIs, arXiv, institutional repositories and official specifications. Record
the access date and the exact URL you opened for every upgraded entry.

## Rules

- Don't change pipeline code, configs or any recorded number.
  `python scripts/make_paper.py` must still pass all 88 checks and
  `pytest -m golden` must stay green.
- Don't re-run or re-score the baselines. Both test sets are used up.
- New branch `citations` off `master`. Commit; **don't push**.

## Deliverables

1. `context/related_work.md` updated: each entry you opened gets its real
   status mark, the URL you read and what it actually claims. Update the gaps
   table and the closing paragraph about the §9 checkbox.
2. A new section at the end, "Reimplementation fidelity (date)": for B2 and
   B3, what the published method does, what ours does, and whether the paper
   may call ours a reimplementation. State the wording the paper should use.
3. `context/paper_context.md`: update §6 per-anchor status; if C4 or C5
   change how §17 may be worded, edit §17's "Limits of this comparison" and
   add a line to §16-style record of what changed and why. Tick the §9
   citation checkbox only if every anchor the paper leans on is verified.
4. If the "Positioning" section's novelty claim no longer holds as written
   after reading C4, rewrite it. That is a real possible outcome; report it
   plainly rather than softening it.

## Report back

- What C4 and C5 actually do, and whether our B2 and B3 are fair.
- Whether the novelty claim survives C4 in full.
- Which anchors are still unread, and whether any of them blocks submission.
