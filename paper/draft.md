# Draft — label-free water/land classification of full-waveform topo-bathymetric LiDAR

Working draft. Numbers come from `context/paper_context.md` §11–17 and are
regenerated and asserted by `python scripts/make_paper.py`. **Do not write a
number here that the script does not check.** Venue not yet chosen
(`related_work.md` recommends MDPI *Remote Sensing*); format decisions are
deferred.

Status per section: `[outline]` not written, `[draft]` prose exists,
`[frozen]` built from checked numbers only.

---

## Title and abstract `[outline]`

Working title: *Per-survey, label-free water and land classification of
full-waveform topo-bathymetric LiDAR, and what it does not buy you.*

The abstract's headline numbers, once prose exists: Pielach F1 0.911
[0.84, 0.95] against an independent reference; Inn 98.6% [98.2, 98.9]
balanced accuracy against blind labels; the same configuration on both
sites, derived from four measurements of the cloud itself.

## 1. Introduction `[outline]`

- Green-wavelength topo-bathymetric LiDAR gives water surface, water column
  and bed returns from one pulse; the water/land decision is the first step
  of every downstream product (boundary, bathymetry, change detection).
- The usual solutions need something a new survey does not have: an
  operator-drawn water surface, an infrared channel, or annotated training
  data (`related_work.md` M5, C1/C3/C5, C6/C7/C8). The exception is
  automatic training-data selection from an elevation or intensity
  histogram (C4, C4a), which works without labels — including on a single
  532 nm channel — but whose labels pass through a site-wide elevation
  threshold, and whose settings are chosen per dataset.
- An elevation rule is the obvious label-free fallback and is often enough —
  until a bank lies below the water level, which is where it is wrong by
  construction, not by tuning.
- Contribution, stated honestly: one configuration, derived per survey from
  four measurements of the cloud, that needs no labels and works on two very
  different surveys; the only method tried here that does. Plus a full
  account of where it loses.

## 2. Related work `[outline]`

From `context/related_work.md` only, at the level each entry's status mark
allows. Four groups: the reference group's own Pielach work; rule-based
water-surface detection; supervised waveform classification; label-free and
self-supervised point-cloud work. Say plainly that every ingredient exists
separately (C4, C11, C6, L4, L8) and that the combination plus the per-survey
derivation is what is new. Follow `related_work.md` "Positioning"
(rewritten 2026-12-02): label-free land/water classification from a green
channel is *not* new (C4a); green full waveforms, labels without a
site-wide elevation threshold, and one derived configuration that works on
both surveys are what is left.

## 3. Data `[outline]`

Pielach and Inn, both RIEGL VQ-840-GL. Table from T4. State up front that
the two surveys' waveform records differ in form: Inn's rows hold a
contiguous ~700-sample section of the range gate, Pielach's only short
blocks around each echo. The instrument documents both recording modes —
unconditional range-gate recording and detection-triggered sample blocks
(`related_work.md` M3, M6, S3) — but which mode each survey used is our
inference from the records, not a documented fact; say so. Do not write
"SVB export". The points of both clouds come from RIEGL's OWP and SVB
processing (M1, W4).

## 4. Method `[draft]`

Four stages, figure 6:

1. **Site derivation.** `derive_site_config` measures four things from the
   cloud: the water level (densest 0.1 m z-bin), a reflectance percentile,
   the waveform energy distribution (which sets the grid origin), and the
   fraction of points standing >3 m above a per-cell ground surface (which
   decides whether the canopy stage runs at all). Architecture,
   hyperparameters and every dimensionless ratio are untouched.
2. **Sheet bootstrap.** Rasterise; in each cell take the top of the highest
   *dense* 0.1 m z-bin — one holding at least half of the cell's fullest bin
   — rather than the top return, because crowns spread over metres while
   water and ground stack. Split those sheets by the median reflectance of
   the surface layer only. At or below a dark coherent sheet is water, above
   it land; elsewhere the sheet and what stands on it are land, and returns
   beneath it stay unlabelled. **No elevation threshold enters the labels.**
3. **Waveform model.** Masked autoencoder pretraining, then a confidence-
   weighted supervised head on the bootstrap labels, then pseudo-label
   refinement; an XGBoost head on the same scalar features.
4. **Geometry.** Concave-hull footprint from high-confidence water anchors,
   a local water surface grid, and a water/land decision against that
   surface; optional waterbed reconstruction and a canopy stage where the
   site has canopy.

Why isolating the surface layer matters (figure 2): over all Pielach points
the reflectance histogram is unimodal and the deepest Otsu valley falls
inside the water mode; over surface layers it is bimodal. On Pielach 49.5%
of cell tops are 3 m or more above the water level and canopy is as dark as
water, so a top-surface split marks crowns as water (F1 0.290 on its own
against 0.755 for the sheet).

## 5. Evaluation design `[frozen]`

Three principles, stated because they decide how the numbers may be read.

- **Scoring.** Strict: a point is correct only if given its true class, so
  an abstention is a miss. 95% intervals from 2,000 resamples of 10 m
  blocks, each point counted once; differences paired on the same draws.
- **One shot.** Each test set is scored once, under a protocol committed
  before the fit: `context/inn_testset_protocol.md` (commit `fe03abc`) and
  `context/baseline_protocol.md` (commit `83a2b2f`). Each protocol states in
  advance what result would refute the claim it tests.
- **What each label set is.** Pielach: 26,645 points matched to an
  independent reference survey — the dataset's shipped classes, made by a
  labelling step the dataset does not document (`related_work.md` M2), over
  only 28 ten-metre blocks. Inn: 175,650 points inside regions the
  author drew in CloudCompare without looking at any pipeline output.

## 6. Results `[frozen]`

### 6.1 Both sites, one configuration

The same derived configuration reaches **F1 0.911 [0.842, 0.953]** on the
Pielach reference matches and **98.6% [98.2, 98.9]** balanced accuracy on
the Inn blind labels (seed 43: 98.5%). Abstentions count as misses
throughout; under the looser convention that counts an abstention on a land
point as correct, the same Inn output scores 99.5%. Tables T1, T2.

### 6.2 Against an elevation rule

On Inn the rule `z < level + 0.05 m` scores 95.2% [91.4, 97.9]; the paired
difference is **+0.034 [0.007, 0.070]** in our favour. The difference comes
entirely from the two strata where elevation is wrong by construction
(figure 3): on 2,249 land points lying a median 1.6 m *below* the water
level, recall is **0.920 against 0.000**; on a gravel spit sitting at the
level, **1.000 against 0.040**. On the 10,826 points outside every earlier
label the two are not separable (+0.024 [−0.032, 0.102]).

On Pielach the elevation rule is not beaten: it scores F1 0.928 against our
0.911, and the paired difference over the unified fits is −0.025
[−0.074, 0.008]. Where elevation separates the classes, it is sufficient,
and the paper should say so.

### 6.3 Against label-free baselines

Three external baselines, scored once (§17, figure 7, table T5). The
first is a published product. The other two are our own baselines *in the
spirit of* published designs, not reimplementations of them
(`related_work.md`, "Reimplementation fidelity"); name them as below and
never as "Shaker et al." or "Liang et al.".

- **The reference dataset's own published water surface model**, given the
  same 0.30 m headroom our geometry stage has, scores **F1 0.909
  [0.854, 0.947]** on Pielach against our 0.911; paired −0.002
  [−0.023, 0.031]. The pipeline matches the data provider's own surface
  without being given it. With no headroom the same raster scores 0.667.
  Inn has no published surface, so this baseline does not exist there.
- **A two-component GMM on elevation and reflectance**, in the spirit of
  the automatic training-data selection of Shaker et al. (C4) — which
  instead splits a single elevation or intensity histogram, re-thresholds
  on elevation and trains a maximum-likelihood classifier — reaches 0.942
  [0.930, 0.953] on Inn and **collapses to F1 0.454 on Pielach**. Its
  components separate bright from dark rather than water from land, and the
  sign of that contrast differs between the sites: on Pielach the component
  it calls water has median reflectance −15.0 dB against −24.0 dB for the
  other, and 43.1% of its water calls stand above 260.75 m, on the banks and
  in the canopy. That collapse belongs to this GMM, not to C4's design,
  which leans on elevation and was not run.
- **k-means on the max-normalised green waveform**, followed by the DBSCAN
  correction of Liang et al. (C5), fails on both sites (0.484 and 0.451).
  C5 itself clusters raw infrared amplitude — which max-normalisation
  removes — and its authors state it does not apply to green-only systems,
  so this says nothing about C5.

Feeding the GMM's labels to our own model changes little (0.443 on Pielach,
0.939 on Inn): the head reproduces the labels it is given rather than
repairing them, which is the same conclusion the ablation reaches (§13).

**No baseline works on both sites, and that is the result.** On any single
site, however, a simpler label-free method either matches us (the
provider's published water surface model on Pielach) or beats us on a
specific stratum (our GMM and k-means baselines; next section).

### 6.4 Where the method loses

- **Land below the water level is not evidence for the bootstrap.** The GMM
  baseline reaches 0.976 land recall there against our 0.920 (paired +0.056
  [0.035, 0.072]) and ties us on the gravel spit. Those two strata show that
  *elevation alone* fails, not that our labelling is what fixes it.
- **Bright shallow water at the bank.** Of 36 points under a few centimetres
  of water, the pipeline calls 3 water; the elevation rule gets all 36, and
  our k-means baseline (B3b) gets 30. The returns are bright and many-peaked,
  the land signature. Diagnosed (§16): 27 of the 32 land calls lie outside
  the water footprint, where geometry is never consulted and both heads say
  land with high confidence; the probability guard inside the footprint
  accounts for only 5 or 6. Three blocks, 36 points: a direction, not a
  rate.
- **The Pielach channel margin** under-calls in the same way (§11).

### 6.5 What each stage contributes `[outline]`

From T3: the deep model is not necessary; on Pielach the XGBoost head alone
matches or beats the full pipeline, and on Inn bootstrap plus geometry with
no model equals it. Write this plainly — it is the most useful thing in the
paper for a practitioner.

## 7. Discussion `[outline]`

- A per-survey, label-free fit is a reasonable default when no labels exist;
  it is not shown to beat a water-level rule where one applies.
- Cross-site transfer of waveform features does not work (§12, supplementary):
  Pielach→Inn AUC 0.43–0.65, Inn→Pielach 0.63–0.73. Reflectance rank does not
  transfer either (0.601). A model fitted for one site should be used only
  there.
- The shallow-margin failure has a physical cause, not a tuning error: in
  very shallow water the surface and bottom echoes merge (`related_work.md`
  M6: no SVB surface echo below about 25 cm, the pulse length; C5: "the
  merge effect in very shallow waters"; W4; pulse about 1.5 ns, M3). That
  this is why our heads call these points land is our diagnosis (§16), not
  a cited fact — word it so. A waveform
  clustering sees that case; our learned heads do not. Obvious future work,
  deliberately left untuned because both test sets are now used.

## 8. Limitations `[frozen]`

To be written into the body, not a footnote.

- Two surveys, one sensor, one season.
- Pielach's reference is the dataset's shipped classification, over 28
  ten-metre blocks; how it was made is not documented beyond a labelling
  tool's name (M2), so the comparison is to a processed product, not to
  ground truth, and the interval is wide.
- 94% of the Inn test points lie inside the area of the earlier development
  regions. The labels are independent; the ground is not.
- The ~39,000 Inn points nobody could label confidently — mostly the
  shoreline strip, 62% within 0.5 m of the water level — are excluded, so
  the hardest margin is missing from every Inn number.
- The GMM and k-means baselines are in the spirit of C4 and C5, not their
  methods: the protocol froze them from abstracts, and the full texts,
  read afterwards, differ in ways that matter. C4's own design, including
  its land-depression modification, was not run, and C4's journal text is
  unread. C5 was published for an infrared channel and excludes green-only
  systems.
- The canopy stage still bootstraps from elevation bands.
- A derivation defect: the Inn energy gate is derived on un-gated grids and
  applied to the noise-gated feature, so it passes 57.0% rather than the
  intended 48.6%.

## 9. Data and code availability `[outline]`

Code and the one-command regeneration are in the repository. The inputs
(2.8 GB) must be archived with a DOI, otherwise the claim holds only on one
machine. The Pielach reference and its water surface model are already
public (record `taz19-r6618`, CC-BY 4.0).

---

## Open decisions

1. Venue, which fixes length and template.
2. Whether the transfer study (§12) stays in as supplementary or is dropped.
3. Whether to implement an elevation-free canopy stage before submission, or
   to state the dependency as a limitation.
