# Draft — label-free water/land classification of full-waveform topo-bathymetric LiDAR

Working draft. Numbers come from `context/paper_context.md` §11–17 and are
regenerated and asserted by `python scripts/make_paper.py`. **Do not write a
number here that the script does not check.** Venue not yet chosen
(`related_work.md` recommends MDPI *Remote Sensing*); format decisions are
deferred, and this draft is written at full length with no page limit in
mind.

Status per section: `[outline]` not written, `[draft]` prose exists,
`[frozen]` built from checked numbers only.

Citations are given as author and year with the `context/related_work.md`
entry key in brackets (`M1`, `C4a`, …), so that every one can be traced to
the status mark that licenses it. Nothing is cited beyond what its mark
allows.

---

## Title and abstract `[draft]`

Working title: *Per-survey, label-free water and land classification of
full-waveform topo-bathymetric LiDAR, and what it does not buy you.*

### Abstract

A green laser pulse returns the water surface, the column and the bed, and
every product of a topo-bathymetric survey starts by deciding which returns
are water. Published solutions need something a new survey does not have: an
operator-drawn water surface, an infrared channel, or annotated training data.
An elevation rule needs none of these and is often sufficient, until a bank
lies below the water level. We classify water and land from the sampled green
waveform with no labels, deriving every per-survey constant from four
measurements of the cloud and keeping any site-wide elevation threshold out of
the training labels. On the Pielach, Austria, it reaches F1 0.911 [0.842,
0.953] on 26,645 points matched to an independent reference, matching that
dataset's own published water surface model given the same 0.30 m headroom
(0.909, paired −0.002 [−0.023, 0.031]). On the Inn, a dissimilar survey, same
scanner, it reaches 98.6% balanced accuracy [98.2, 98.9] on 175,650 points
labelled without sight of any output, scored once under a pre-registered
protocol, and beats the best of three external label-free baselines (0.942,
paired −0.043 [−0.055, −0.032]). It is the only method we ran that works on
both. Where elevation is wrong by construction it is right — land 1.6 m below
the level, land recall 0.920 against 0.000 — but a Gaussian mixture on
elevation and reflectance handles that case too, and we lose on very shallow
bright water at the bank, calling 3 of 36 points water where a waveform
clustering recovers 30.

*(250 words. The last sentence carries two of the paper's stated limits; it
should be the last thing cut.)*
intervals, never the sentences.)*

## 1. Introduction `[draft]`

A green laser pulse entering water yields returns from the surface, from
volume backscatter in the column, and from the bed, which is what makes
532 nm topo-bathymetric LiDAR a bathymetry instrument rather than a terrain
one (Mandlburger et al. 2020, M3; Schwarz et al. 2019, W4). Everything a
survey is flown for — the water boundary, the depth model, change between
epochs, instream habitat mapping — begins with the same decision: for each
return, water or land. That decision is normally made once, early, and
everything downstream inherits it.

The published ways of making it all require an input a newly flown survey
does not have. Rule-based water-surface detection classifies points at or
below a water-surface model as water, but that model is drawn by an operator
in cross-sections (Mandlburger et al. 2015, M5) or derived from a second,
near-infrared scanner (Höfle et al. 2009, C1; Zhao et al. 2019, C3;
Mandlburger et al. 2025, M1). Supervised classifiers reach very high accuracy
on green waveforms, both as 1-D convolutional networks (Liang et al. 2023,
C6) and as tree ensembles on decomposition features (Kim and Lee 2026, C7),
but they need annotated points. The exception is automatic training-data
selection: Shaker et al. (2019, C4) and its open precursor (Yan et al. 2018,
C4a) split an elevation or intensity histogram with a Gaussian mixture, apply
an elevation threshold to the result, and train a maximum-likelihood
classifier on it, with no hand labels at all — including, at one river site,
from a single 532 nm channel's intensity. So label-free land/water
classification is published, and we do not claim it. What its labels pass
through is a site-wide elevation threshold, and which histogram, return set
and post-processing steps are used is chosen per dataset by the operator.

The obvious label-free fallback is a bare elevation rule: water is whatever
lies at or below the modal water level. It is a strong baseline and should be
reported as one. On our Pielach reference it scores F1 0.928 [0.868, 0.968],
which this paper's method does not beat; on the Inn test set it scores 95.2%
balanced accuracy [91.4, 97.9]. It fails only where its premise fails — where
land lies at or below the water level. That happens in the Inn survey twice:
a bank that rises and then falls to a median 1.6 m below the level, where the
rule gets 0 of 2,249 land points, and a gravel spit sitting at the level,
where it gets 84 of 2,121. No amount of tuning the margin repairs this; the
rule is wrong by construction there.

**Contribution.** We report one label-free configuration whose per-survey
constants come from four measurements of the point cloud, and which
classifies water and land on two very different surveys of the same scanner.
Stated honestly, and matching §6 one for one:

1. **One configuration, two surveys, no labels.** F1 0.911 [0.842, 0.953] on
   the Pielach reference matches (n = 26,645, 28 ten-metre blocks) and 98.6%
   balanced accuracy [98.2, 98.9] on the Inn no-look labels (n = 175,650, 191
   blocks), with every absolute threshold rebased by `derive_site_config`
   and nothing else changed between the sites (§6.1, T1, T4).
2. **External comparison.** On Pielach the method matches the reference
   dataset's own published water surface model given the same headroom; on
   Inn it beats the best of three external label-free baselines. None of the
   baselines works on both sites, and that absence is the main result
   (§6.3, T5, figure 7).
3. **Where an elevation rule is wrong by construction, this is not.** Land
   1.6 m below the water level: land recall 0.920 [0.879, 0.946] against
   0.000. Gravel spit at the level: 1.000 against 0.040 [0.000, 0.092]
   (§6.2, figure 3). This was pre-registered and scored once.
4. **…but those strata are not evidence for our labelling.** A
   two-component Gaussian mixture on elevation and reflectance also handles
   both, and beats us on the first (0.976 [0.927, 0.997], paired +0.056
   [0.035, 0.072]) (§6.4).
5. **An ablation of every stage**, whose most useful finding for a
   practitioner is that the deep waveform model is not necessary on either
   survey (§6.5, T3).
6. **A full account of where the method loses**: bright water a few
   centimetres deep at the bank (3 of 36 points, where a label-free
   waveform clustering gets 30), and the same under-call at the Pielach
   channel margin (§6.4, figure 4).

What this does not buy: it is not shown to beat an elevation rule where
elevation separates the classes, it is two surveys of one sensor, and its
canopy stage still bootstraps from elevation bands. Those limits are stated
where each claim is made and collected in §8.

## 2. Related work `[draft]`

Four groups of work bear on this paper. The first supplies the data and the
reference this paper is measured against; in the other three, every
ingredient of our method already exists separately.

**The reference group's own work on this river and this sensor.** The Pielach
has been surveyed repeatedly by Mandlburger and co-workers since 2013
(Mandlburger et al. 2013, M4; 2023, M6), and the October 2024 campaign we use
as a reference is their RIEGL VQ-840-GL and miniVUX-3UAV survey after the
September 2024 flood (Mandlburger et al. 2025, M1), published with a
classified point cloud and a 0.5 m water surface model (M2). The closest
prior art for the decision this paper makes is their 2015 Pielach paper
(M5): a water-surface model is built semi-automatically from
cross-sections in which an operator defines the water level and lateral
extent, and then "all points on or below this surface are classified as
water", with wet points split further by reflectance, depth below the
surface and neighbourhood density. That is an elevation rule against a local
surface plus a reflectance cue — the same two signals our bootstrap uses —
with the surface supplied by a human and the thresholds set per mission. The
sensor itself documents about 1.5 ns pulses at 532 nm and two waveform
recording modes (M3, S1, M6; see §3), and the Surface-Volume-Bottom algorithm
that extracts the reference cloud's points assumes water and does not decide
whether a pulse hit water or land (Schwarz et al. 2019, W4; M1 treats its
points on land as outliers). The same group has also published an
unsupervised classifier for a bathymetric-LiDAR class (macrophytes,
Rhomberg-Kauert et al. 2024, M9), so "no labels" by itself is not new in this
literature, and its most recent supervised work loses accuracy between two
ponds of a single survey (Pournodrati et al. 2026, M11).

**Rule-based water-surface and water/land detection.** The classical
automatic method uses near-infrared intensity and laser-shot dropouts with
region growing, demonstrated among others on the Inn (Höfle et al. 2009, C1).
Zhao et al. (2019, C3) fit a RANSAC plane to an infrared channel's points and
derive elevation threshold intervals from the water-surface points' mean and
standard deviation, reporting 98.26% on Optech CZMIL data. Both need a
wavelength at which water is nearly opaque, which a green-only survey does
not have, and both decide on elevation once the surface is known.

**Automatic training labels followed by a supervised classifier.** This is
the design closest to ours. Shaker et al. (2019, C4) propose two automatic
training-data selection methods, one of them a Gaussian mixture on an
elevation or intensity histogram, feed the selected points to a
log-likelihood classifier on multispectral LiDAR features, and add two
optional post-classification steps; the open precursor (C4a) gives the method
in full and reports over 96% overall accuracy at a shore site and 96.5% at a
river site, the latter using only the 532 nm channel's intensity and
elevation because the infrared channels had too few returns over water. Its
labels pass through `z < mean_w + 2 sd_w` and a post-classification elevation
step, and the choice of histogram variable, return set, component count and
post-steps is made per dataset. Lowell and Calder (2021, C11) run the same
two-step idea in bathymetry — unsupervised k-means for preliminary labels,
then XGBoost on pulse attributes. Liang et al. (2021, C5) cluster infrared
waveform features with k-means and correct mislabelled clusters with DBSCAN
on the laser-spot positions, label-free throughout; their reference is itself
derived from an elevation method (C3), and the authors state the approach
"is not applicable to green-only ALB systems" because it rests on water
absorbing 1064 nm at the surface.

**Supervised waveform classification and label-free representation
learning.** 1-D convolutional networks on raw green waveforms already
classify ocean against land (Liang et al. 2023, C6), and tree ensembles on
Gaussian-decomposition features already discriminate land and water from a
single green wavelength (Kim and Lee 2026, C7) — the nearest supervised
counterpart to our XGBoost head, and supervised with ground-truth labels. On
the self-supervised side, masked autoencoders come from images (He et al.
2022, L1), were carried to point clouds (Pang et al. 2022, L2) and to 1-D
time series (Zerveas et al. 2021, L3), and a masked autoencoder for
full-waveform LiDAR exists: FWL-MAE masks whole spatial patches of a
histogram volume from an automotive-type full-waveform sensor and is
fine-tuned on dense peak annotations (Ikeda et al. 2026, L4). Our pseudo-label
refinement is Lee's (2013, L8) mechanism, and the regime as a whole is
"inaccurate supervision" in the sense of the weak-supervision review of Gao
et al. (2026, L5), with Snorkel (Ratner et al. 2017, L6) the general-ML name
for writing labelling rules instead of labels.

**Positioning.** Every ingredient exists separately: automatic labels then a
classifier (C4, C4a), unsupervised labels then gradient boosting (C11),
unsupervised waveform clustering with a spatial correction (C5), 1-D CNNs on
green waveforms (C6), masked pretraining on full-waveform LiDAR (L4), and
pseudo-labelling (L8). What we claim is narrower than "label-free water
classification", which C4a already did on a 532 nm channel. Three things are
left. First, the input is the *sampled green waveform* of a topo-bathymetric
scanner, not discrete-return attributes (C4) and not infrared waveforms (C5);
we found no label-free water/land classifier on green full waveforms (§5c of
`related_work.md`, with the limits of that search stated there). Second, the
bootstrap labels contain no site-wide elevation threshold: a point is called
water or land relative to its own 3 m cell's dense surface sheet. That is a
difference of design, and we are explicit in §6.4 that it is **not** a
demonstrated advantage on land below the water level, because a Gaussian
mixture baseline beat us there and C4's own land-depression modification was
not run. Third, one configuration derived from four measurements of each
cloud works on two very different surveys, and none of the label-free
baselines we ran does (§6.3); C4a chooses its method, histogram variable,
return set and post-steps per dataset.

One objection deserves a direct answer rather than silence: you compare only
against your own elevation rule; Shaker et al. already select land and water
training data automatically, from a green channel too; Kim and Lee and Liang
et al. already classify green waveforms; and Paul et al. (2025, C12) transfer
a PointCNN river model to an unseen third river across two sensor types — so
what does the deep waveform model add, and is your transfer failure a property
of the data or of your features? The answers, in order: (i) three external
label-free baselines were run under a protocol frozen beforehand, two of them
on both sites and the third, the reference dataset's own published water
surface model, wherever such a product exists (§6.3); (ii) the bootstrap-only
row is in the main results table, so the contribution of the waveform model is
visible rather than implied, and §6.5 says plainly that the deep model is not
necessary; (iii) our transfer claim is restricted to *waveform* features
between *these two* differently recorded surveys, with C12 cited as the
contrasting geometric result, and the cause is explicitly not identified (§7).
On C4 specifically we are candid: our Gaussian-mixture baseline is a baseline
*in the spirit of* C4, not C4's method, the journal text's land-depression
modification is unread, and the objection "you did not run C4" stands (§8).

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
