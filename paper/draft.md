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

## 3. Data `[draft]`

Two UAV surveys with the same scanner, a RIEGL VQ-840-GL: 532 nm, about
1.5 ns pulse duration, elliptical Palmer scan, online waveform processing
with concurrent full-waveform storage (S1; M3 for the VQ-840-G of the same
family). Both clouds carry `x, y, z` and calibrated reflectance in dB
(Pfennigbauer and Ullrich 2010, S2b), with one sampled waveform record per
extracted echo, as `Time [SI]` sample indices (about 0.5 ns each) and
`Amplitude [ADC]` digitiser counts.

*Pielach* (Austria, October 2024) is the reference group's published campaign
(M1, M2): a narrow, tree-lined valley, 234,024 points at 15 cm spacing in the
subset used here, water surface at 260.29 m, banks under closed canopy. Its
points come from RIEGL's online waveform processing and the
Surface-Volume-Bottom algorithm (M1, W4). *Inn* is a second survey of a wide,
braided, essentially treeless reach, 230,559 points, water surface at
380.76 m. Table T4 gives both site profiles exactly as `derive_site_config`
measures them, including the 120.5 m elevation offset and the 14.1 dB
reflectance offset between the two surveys — Inn's reflectance p95 is
positive (+5.6 dB) where Pielach's is −12.3 dB — and the canopy share, 0.461
against 0.013.

**The two surveys' waveform records differ in form, and this matters later.**
A Pielach record holds short, non-contiguous blocks of samples around each
detected echo, so its first stored sample is the first return. An Inn record
holds a contiguous section of the range gate, most of it pre-trigger noise
above a non-zero digitiser floor: the median share of an Inn record's
waveform energy that falls inside the first 200 samples is 0.080, against
1.000 on Pielach (T4). The instrument documents both behaviours as *recording
modes*: waveform storage can be triggered by in-instrument signal detection,
recording only sample blocks around potentially interesting returns, and from
the VQ-840-G on it can also be unconditional, storing a predefined section of
the range gate for every laser shot (M6 §2.2, quoted in `related_work.md` S3;
M3 states the same of the sensor it introduces). **Which mode produced each
of our two surveys is our inference from the records, not a documented
fact**, and no public source describes an "SVB export format" — the storage
behaviour is a property of the instrument's recording mode, not of the SVB
algorithm. The consequence is that one difference between our two surveys is
a survey setting rather than a site property, which §6.3 and the
supplementary transfer study (§7) both have to carry.

Evaluation labels for both sites, and what they are and are not, are
described in §5.

## 4. Method `[draft]`

Four stages, in figure 6: measure the site, label it from the geometry of its
own surface, learn the waveform signature of those labels, then resolve the
result against a local water surface. A fifth, conditional stage handles
canopy. Stage names match the code (`src/lidarwater/`) so that the paper and
the implementation stay reconcilable; the one-command regeneration of every
number is named in the data and code availability statement.

Two properties hold throughout and are worth stating before the detail.
**No elevation threshold enters the labels that train the models**: the
bootstrap decides relative to each cell's own surface, never against a
site-wide height. And **elevation is never a model feature**: neither the
waveform network nor the XGBoost head sees `z`. The geometry stage does
compare a point's height with a *locally estimated water surface*, which is
an elevation comparison, but it is made against a surface the pipeline
estimated rather than against a constant. The exception, stated here and
repeated in §8, is the canopy stage, which still bootstraps from elevation
bands.

### 4.1 Waveform representation

Each echo's record is resampled onto a dense grid of 200 time bins and
normalised by its own maximum, so the network sees pulse shape and not
amplitude. The grid has two channels: the normalised amplitude and a binary
occupancy mask marking bins that hold a sample at all. Occupancy is
informative only if the record is sparse: in a full-range-gate recording
most samples are above-zero digitiser noise, the mask goes all-ones, and the
gap and cluster features below measure the recording format instead of the
target. Where the site profile finds that form of record, a
noise gate is applied first — the floor is the 10th amplitude percentile and
samples are kept only above floor + 3 × (median − floor) — which restores
the sparse, echo-only record the features assume.

Where bin 0 sits is also site-dependent. Anchoring the grid at the record's
first stored sample is right for detection-triggered blocks, whose first
sample is the first return, and wrong for a range-gate section, where it
fills the grid with pre-trigger noise: the median share of Inn's waveform
energy falling inside the first 200 samples is 0.080, against 1.000 on
Pielach (T4). The profile therefore selects the anchor (`grid_origin`), the
first *detected* return being the alternative.

Eleven dimensionless scalars are computed per echo: `energy_concentration`,
`max_amp_norm_by_energy`, `energy_ratio_late`, `active_bins_ratio`,
`peak_amp_ratio`, `gap_ratio`, `energy_center_norm`, `n_peaks`, `n_gaps`,
`n_clusters` and `depth_proxy_m`. All are ratios or counts by design, so that
no scanner- or survey-specific unit enters. Reflectance in dB is deliberately
*not* among them, for the same reason — its scale is a property of the
scanner and the survey. Since a model fitted for one site is only ever used
there, the site derivation adds it back as a twelfth scalar (T4), which is a
decision about per-site fitting and not about transfer; §7 returns to it.

### 4.2 Site derivation

`derive_site_config` measures four things from the raw cloud, with no labels
and no fit, and rebases every absolute constant onto them. Architecture,
hyperparameters and every dimensionless ratio are untouched.

1. **The water level**, taken as the densest 0.1 m elevation bin — a flat
   water surface is the single most over-represented height in a river
   cloud. Every absolute elevation threshold in the configuration is stored
   as an offset from Pielach's 260.29 m and re-applied at the new level.
   Measured: Pielach 260.29 m, Inn 380.76 m, an offset of +120.473 m (T4).
2. **The reflectance scale.** The Pielach water gate of −15 dB admits the
   lowest 86.4% of that cloud's reflectances; the same *percentile* on a new
   cloud gives the offset by which the whole dB scale has moved, because
   scanner gain and range normalisation shift it bodily (Kashani et al.
   2015, D8, on why a dB scale is survey-specific unless rigorously
   calibrated; M5 says the same of its own reflectance threshold). Measured
   offset on Inn: +14.070 dB (T4). The compact-waveform gate of the geometry
   stage is rebased the same way, by percentile: 0.845 on Pielach, 0.294 on
   Inn. That gate counts energy in a fixed 30-bin window sized to Pielach's
   pulse, so on a site whose returns span more bins no point can reach the
   Pielach value; rebasing the threshold does not rebase the window, and
   §8 records a defect in how the rebased value is applied.
3. **The waveform energy distribution**, which selects the grid anchor of
   §4.1 (below a 0.50 share of energy inside the first 200 samples the
   record is treated as a full digitisation) and switches the noise gate on.
4. **The canopy share**: the fraction of points standing more than 3 m above
   a per-cell ground surface (5th-percentile elevation in 1 m cells, holes
   filled; deliberately cruder than the canopy stage's own terrain model,
   because its only job is to decide whether that stage is worth running).
   Measured: 0.461 on Pielach, 0.013 on Inn (T4). Two stages are switched by
   it. Below a share of 0.002 the canopy stage returns all-zero
   probabilities without loading or training a model. Below 0.05 the
   waterbed reconstruction of §4.5 switches off, because with no crowns
   there is no water hidden under them to recover — on Inn (0.013) it is
   off, and left on there it had been inventing a class the site does not
   contain for a substantial share of the cloud.

The derivation also selects the bootstrap method (§4.3), appends reflectance
to the WCN scalars, recomputes the network's input standardisation from the
cloud under test rather than from a checkpoint's training statistics, and
widens the geometry stage's tolerance where the water surface had to be
interpolated. On Pielach the derivation is not a no-op but is close to one in
its thresholds: the water level moves by 2 mm and the reflectance gate by
0.001 dB, and what changes materially is the bootstrap choice and the two
configuration switches just listed.

### 4.3 The sheet bootstrap: labels without an elevation band

This stage makes the only labels in the pipeline, and it is the stage the
rest of the method is sensitive to (§6.5).

Rasterise the cloud into 3 m cells and keep cells with at least 5 points. In
each cell, histogram elevation in 0.10 m bins — the same bin the site profile
uses for the water level — and take the **ceiling** to be the top edge of the
highest bin holding at least half of the cell's fullest bin. The cell's
**sheet** is the 97th percentile of the points at or below that ceiling, and
its **surface layer** is the points within 0.15 m below the sheet, summarised
by their median reflectance. A cell is **coherent** when its sheet lies
within 0.15 m of a 7-cell median-filtered neighbourhood sheet, and the
coherent cells are split in two by an Otsu threshold on their surface-layer
reflectances; the dark side is water.

Labels are then given relative to the sheet, never per column. In a dark
coherent cell, points at or below sheet + 0.15 m are water and points above
it are land, which is how a crown over the river is labelled correctly. In
any other populated cell, the surface layer and everything above it is land,
and returns more than 0.15 m beneath the sheet stay **unlabelled**: under a
bright or broken surface they may be bed, or water under trees, and a return
from beneath a surface cannot be dry ground. On the Pielach reference matches
the labels this produces reach F1 0.755 [0.604, 0.846] on their own, against
0.634 [0.564, 0.676] for the elevation-band labels the pipeline was
originally built with; on the Inn hand-drawn development regions they reach
0.9755 balanced accuracy / 0.9912 F1.

Three choices in the rule above are forced by measurement rather than
chosen, and figure 2 is the evidence for the first two.

- **The highest dense layer, not the top of the cell.** On Pielach 49.5% of
  populated 3 m cells have their top surface 3 m or more above the water
  level and only 26.6% have it at the level, because the banks are under
  closed canopy. Crowns spread their returns over metres while water and
  ground stack theirs into one 0.1 m bin, which is exactly what the density
  criterion selects for. Taking the cell top instead labels crowns as water:
  as a development signal on Pielach's eye-checked bands it marks 15.2% of
  the water band as water against 59.8% for the sheet, and on the reference
  matches it reaches F1 0.290 against 0.755.
- **The reflectance split must be made inside the surface layer.** Canopy is
  as dark as water (point reflectance median −23.1 dB in the canopy band
  against −24.6 dB in the water band), so reflectance cannot tell a crown
  from the river; only vertical structure can. Over all points the
  reflectance histogram has no useful valley, and over isolated surface
  layers it is bimodal. On the Inn test set, counting what the bootstrap
  leaves unlabelled as not-water so that the two rules are compared on the
  same question, the sheet labels reach 97.6% balanced accuracy [95.9, 99.1]
  where a bare reflectance threshold reaches 69.3% [63.7, 77.4]. Isolating
  the layer is doing the work, not the reflectance; the same contrast on the
  Inn development regions is in `paper_context.md` §11 Q2.
- **Flatness alone is not enough.** A gravel bar is a flat coherent sheet
  too: taken alone, cell-wise flatness recovers all the water at the cost of
  most of the land, and per-point planarity is actively misleading here,
  since a neighbourhood ball around a water point catches bed returns
  beneath it (both measured by `verify_ledger.py`).

The one fragile parameter is the density ratio of 0.5. Below about 0.4 canopy
enters Pielach's water labels; at 0.7 and above Inn degrades. The window in
which it sits was established on two sites only (§8).

### 4.4 Waveform models

Two heads are trained on the bootstrap labels, both on the 200-bin grid or
its scalars and neither on elevation.

The **waveform classification network** is a transformer over waveform
patches. The two-channel grid is embedded in 50 patches of 4 bins with a
prepended CLS token, d_model 128, 8 heads, 6 layers, fused with a small MLP
over the scalars of §4.1. Training has three phases. (i) A **masked
autoencoder** reconstructs 40% of the temporal patches of each record, with
no labels at all, for 50 epochs; this is the scheme of He et al. (2022, L1)
and Zerveas et al. (2021, L3) applied to one pulse record rather than to an
image or a multivariate series, and it is not the first masked autoencoder on
full-waveform data (L4). (ii) **Supervised fine-tuning** on the bootstrap
labels with a confidence-weighted focal loss (Lin et al. 2017; γ = 2.0,
α = 0.65, label smoothing 0.05), 30 epochs with the encoder frozen then 120
with it free, early stopping on a 20% validation split. (iii) Two rounds of
**pseudo-label refinement** of 30 epochs each, promoting points above 0.92
and below 0.08 to labels (Lee 2013, L8).

The second head is **XGBoost** (Chen and Guestrin 2016) on the same scalars.
Both heads are cross-validated with 5 folds split on y-coordinate
percentiles, never at random, because random folds on a contiguous river
cloud leak across the decision boundary and inflate the estimate (Roberts et
al. 2017, D5); on these data, random folds measurably inflate the Pielach
waveform-only estimate (`paper_context.md` §12 Q1).

### 4.5 Geometry

The last stage introduces the only spatial reasoning in the method, and
resolves it against the two heads' votes.

A **footprint** is the concave hull (tightness 0.2) of high-confidence water
anchors, eroded 1 m inward. Anchors come in two tiers, both expressed as
offsets from the derived water level: tier 1 is mean head probability ≥ 0.8
at least 0.69 m below the level, i.e. certain bed returns; tier 2 is ≥ 0.85
up to 1.21 m above it, for shallow and bend sections the laser does not
penetrate to the bed, restricted to within 10 m of a tier-1 anchor so that
isolated wet meadows cannot spike the hull.

A **local water surface** is then estimated on a 2 m grid from surface
candidates — at most two peaks, energy concentration above the site gate,
reflectance below the site gate, elevation inside a band around the level, at
least 5 points per cell — and Gaussian-smoothed over one cell. Cells more
than 12 m from any tier-1 anchor fall back to a RANSAC plane (residual
0.20 m). Taking a high percentile of the candidate returns rather than their
mean follows M4's finding that green first returns penetrate 10–25 cm into
the column on average while their upper hull agrees with an infrared
reference to centimetres; M7 quantifies how the bias grows as the cell
shrinks, which is why the grid is 2 m and not 0.5 m.

The **decision** merges geometry with the heads. Inside the footprint: a
point below the local surface is water unless both heads call it land; a
point within 0.30 m above the surface is decided by the heads, since a
flowing surface estimate can be off by 0.1–0.2 m; a point higher than that is
land. Outside the footprint the heads decide alone, and "water" is weakened
to **uncertain**, because the margin may be water that the footprint does not
reach. The two heads disagreeing at their 0.5 thresholds also yields
uncertain. The tolerance above the surface is widened to 1.0 m wherever the
surface was interpolated from the fallback plane rather than measured,
because there the error belongs to the surface and not to the point. Three
consequences are measured rather than assumed: uncertain is emitted as a
class and counted as an error in every number in this paper (§5); the
residual error on Inn is mostly abstention rather than misclassification; and
letting the heads veto geometry at 0.5 is what produces the channel-margin
under-call of §6.4.

Where the site has enough canopy (share ≥ 0.05, so Pielach and not Inn), a
**waterbed reconstruction** pass recovers water under crowns that the
footprint and surface miss, as a separate class. Where the site has canopy at
all (share ≥ 0.002, which both of ours have), a **canopy stage** runs last:
an XGBoost classifier on echo rank within the pulse (shared pulses recovered
by hashing waveform rows), height above a
*water-aware* ground reference, the ratio of returns, counts of points
overhead and waveform shape. It runs after the water model because the ground
reference must be the greater of the terrain model and the water surface:
with the bed as reference, water depth masquerades as vegetation height. Its
own labels come from elevation bands — above the derived canopy band is
canopy, below the derived water band is not — plus two pseudo-negative rules
(points at the water surface; points with at most one neighbour 2 m or more
overhead and less than 1.2 m above the reference, which is ground cover
rather than canopy). Elevation is not a feature of that model either, but it
*is* its teaching signal, so the claim "no elevation threshold enters the
labels" holds for water and land and not for canopy. The stage only ever
relabels points the water model called land or uncertain, and water wins
every conflict, so it can never create water. It is not inert for the
numbers in §6, though: a canopy call counts as land in our scoring, so on a
wooded site it can turn an abstention into a correct land call. On Pielach,
therefore, part of the land side of the reported score passes through an
elevation-bootstrapped stage, which is the sharpest form of the limitation
in §8.

Three optional cleanup steps exist — resolving the uncertain class by the
model's own probability, a spatial majority filter, and a surface prior that
restores water the per-point model rejects over reaches too deep for a bed
echo. **All three are off in every primary number in this paper.** They were
tuned on Inn development data, so §6 reports them only as a labelled
development-era ablation.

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
Pielach reference matches and **98.6% [98.2, 98.9]** balanced accuracy on the
Inn blind labels (seed 43: 98.5%). Abstentions count as misses throughout;
under the looser convention that counts an abstention on a land point as
correct, the same Inn output scores 99.5%. Tables T1, T2.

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

### 6.5 What each stage contributes `[draft]`

Table T3 reports every stage of the method as an arm of the same fits: each
arm shares its bootstrap labels and trained models with the others and
differs only in what reaches the geometry stage, so the comparisons are
paired and within one fit. Two findings matter more than the rest, and
neither flatters the learned part of the pipeline.

**The deep model is not necessary on either survey.** On Inn, the arm with
**no learned model at all** — the bootstrap labels handed straight to
geometry — reaches 0.9932 balanced accuracy [0.9900, 0.9962] against 0.9938
[0.9907, 0.9964] for the full pipeline, a paired difference of −0.0005
[−0.0025, 0.0017], indistinguishable from zero and of the same order as the
variation between two seeds of one fit. On Pielach, fitted from scratch with
the original elevation-band labels, the XGBoost head alone is at or above the full
pipeline (paired +0.026 F1 [0.009, 0.048]), and logistic regression on the
same scalars is level with it (−0.008 F1 [−0.061, 0.048]). The network earns
its place on Inn
only against XGBoost, not against the absence of a model, and on no Pielach
fit does it beat XGBoost. A practitioner reproducing this work should start
with gradient boosting on the eleven scalars and add the network only if a
measurement on their own site justifies it. The one caveat: logistic
regression does fail on Inn (T3), so a *linear* model is not a general
substitute — XGBoost is.

**Which stage does the work depends on the site.** On Inn the bootstrap
already reaches 0.9755 balanced accuracy / 0.9912 F1 on the development
regions by itself, and either geometry on top of it or a model without
geometry gets to the full pipeline's score; stacking both adds nothing
measurable. On Pielach the bootstrap labels are much weaker (F1 0.755
[0.604, 0.846] for the sheet labels; 0.808 after geometry), and the learned
head is what takes the result to F1 0.903 [0.821, 0.946]. So the method is
not one mechanism
with a fixed division of labour: it is a bootstrap whose output a model or a
geometric prior can repair, and which of the two is load-bearing is a
property of the site.

Two further rows of T3 are worth stating because a reviewer will find them.
First, on Pielach the plain elevation rule matches or beats the full
pipeline, as §6.2 already says. Second, the *elevation-free* configuration
with the earlier top-surface bootstrap fails on Pielach outright (F1 0.415
[0.278, 0.586], the bootstrap alone 0.290): under closed canopy the top of a
cell is a crown, which is what the sheet bootstrap of §4.3 was designed for.
The sheet labels are therefore not a refinement of the surface labels but the
difference between working and not working on a wooded site.

## 7. Discussion `[draft]`

**When a per-survey, label-free fit is the right default.** The result worth
acting on is not a score but a division of labour: everything that is a
property of the *instrument and survey* — the elevation of the water, the dB
scale, the form of the waveform record, whether there are trees — is measured
from the cloud, and everything that is a property of *water* — the
architecture, the dimensionless features, every ratio — is fixed. On these
two surveys that split suffices to carry one configuration across a 120.5 m
elevation offset, a 14.1 dB reflectance offset, two waveform recording modes
and a 35-fold difference in canopy share (T4). The honest claim is a
practical one: where no labels exist, a per-survey fit of this kind is a
reasonable default, it needs no operator-drawn surface and no second
wavelength, and on Pielach it is **not** shown to beat a bare water-level
rule (paired −0.025 F1 [−0.074, 0.008]). Where a water level separates the
classes, use the water level. The case for the method is the site where that
premise breaks, plus the fact that nothing has to be re-tuned to find out
which site one is on.

**Why we do not offer a cross-site model.** We measured transfer between the
two surveys directly, and it fails. Within a site, waveform-only
classification works: AUC 0.993 [0.990, 0.995] on Inn and 0.890
[0.806, 0.946] on the Pielach reference matches. Across sites it does not:
Pielach → Inn is at chance (AUC 0.567 raw, 0.430 with site-rank encoding,
0.647 on the raw grid), and Inn → Pielach keeps a weak ranking signal
(0.702, 0.725, 0.638) with no usable decision threshold — balanced accuracy
0.52 to 0.57. The paired gap to the within-site ceiling is 0.426
[0.413, 0.443] in the first direction and 0.188 [0.116, 0.266] in the second.
Site-rank normalisation does not rescue it; dropping the four features that
differ most between the surveys does not; and reflectance rank does not
transfer either (Pielach → Inn AUC 0.601 [0.486, 0.740], an interval that
includes 0.5). Following the definitions of Wang et al. (2019, D3) and Zhang
et al. (2023, D4), this is negative transfer and not merely failed transfer,
because the comparison is to a target-only fit that works.

**What we cannot say is why.** We re-exported both surveys through one common
echo-window function and then matched the time axis and the range gate. The
gap and cluster features' between-site differences *vanish* rather than
realign, and scalar transfer never recovers; the raw grid recovers partly,
and only once the time axis is matched, which is a pulse and sampling
difference rather than an export one. So the tempting explanation — that the
features encode the vendor's export format — is **not supported** by our own
control. Recording mode, instrument settings (the Inn echo is 69 samples wide
at half maximum against 3 on Pielach) and the two rivers themselves are
confounded, and two surveys cannot separate three causes. The claim is
therefore deliberately narrow: between these two differently recorded
surveys, a waveform-only classifier fitted on one does not work on the other,
so fit per site. It is not a claim about rivers in general, and the
counter-example is published: Paul et al. (2025, C12) transferred a
geometry-based point-cloud network to an unseen third river across two sensor
types. Geometry travels better than waveform shape, at the price of needing
manual labels. The transfer study is supplementary material, not a result of
this paper.

**The shallow-margin failure is physical, and we left it alone on purpose.**
Both sites show the same under-call: bright returns from water a few
centimetres deep at the channel margin are called land (§6.4, figure 4). The
physics is documented. Below a depth of about the pulse length — roughly 25 cm
— no distinct surface echo is resolvable and the surface and bottom returns
merge (M6; W4 was designed for exactly this regime; the pulse is about 1.5 ns,
M3), and C5 names "the merge effect in very shallow waters" as the reason
green waveforms discriminate water and land poorly. What such a return looks
like to our features is bright, many-peaked and long — the land signature.
**That this merging is *why our heads* call these points land is our
diagnosis, not a cited result**. §6.4 locates it: most of the land calls on
the Inn stratum lie outside the water footprint, where geometry is never
consulted and both heads are confidently wrong, and only a handful are the
probability guard vetoing geometry inside it. One threshold therefore does not
fix it. The label-free k-means baseline recovers 30 of these 36 points where
we recover 3, so the information is in the waveform and our learned heads are
not using it; that is the most concrete direction for future work in this
paper. We did not pursue it, and the reason is methodological rather than
technical: both test sets have now been scored, so any change motivated by
these 36 points would be tuning on a used-up test set. The fix belongs to a
new survey with its own held-out labels.

**What the ablation means in practice.** §6.5 is the most useful section for a
reader who wants to apply this, and its message is unflattering to the deep
model: on Inn a configuration with no learned model at all is
indistinguishable from the full pipeline, and on Pielach gradient boosting on
eleven scalars is at or above it. Three practical consequences follow. First,
the contribution of this paper that survives the ablation is the *bootstrap* —
the sheet labels — and not the network; the sheet labels are what lift Pielach
from F1 0.634 to 0.755 before any model sees them, and what fail (0.290) if
the cell's top is used instead. Second, the right engineering order is
bootstrap, then geometry, then a model, measuring after each step; on a site
like Inn the first two were enough, with no learned model at all. Third, the
masked autoencoder, which is the most fashionable component here, is the one
with the least evidence behind it in these results, and we say so rather than
leaving it implied. Reporting a pipeline without the bootstrap-only and
no-model rows is what makes a method look stronger than its evidence.

**On abstention.** Our scoring counts the uncertain class as an error for
both classes, which costs about 0.9 points of balanced accuracy on Inn
relative to the convention that an abstention on a land point is correct
(99.5% against 98.6%). We report the strict figure because an abstention is a
real cost to a downstream product, but the distinction matters for anyone
comparing with the literature, where it is rarely stated. A pipeline that
abstains on 1% of points and is right on the rest is a different object from
one that decides everything and is wrong on 1%, and the residual error here
is mostly of the first kind.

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

## 9. Conclusion `[draft]`

The water/land decision on a green topo-bathymetric survey can be made
without labels, without an operator-drawn water surface and without a second
wavelength, by measuring four properties of the cloud, labelling each 3 m
cell relative to its own dense surface sheet, and resolving those labels
against a locally estimated water surface. One such configuration reached
F1 0.911 [0.842, 0.953] against an independent classified reference on the
Pielach and 98.6% balanced accuracy [98.2, 98.9] against blind labels on the
Inn, and it was the only method we ran that worked on both. It matches, and
is not shown to beat, both a bare water-level rule and the reference
dataset's own published water surface model on the site where elevation
separates the classes; it is right where that premise fails, though a simpler
Gaussian-mixture baseline is right there too; and it loses to both on bright
water a few centimetres deep at the bank, where a label-free waveform
clustering does better than either. An ablation of every stage shows the deep
waveform model is not necessary on either survey. What the two surveys
support is therefore a way of *deriving* a label-free configuration per
survey, evaluated once against labels drawn without sight of its output —
not a model that transfers.

## Data and code availability `[draft]`

**`[PENDING: data licence]`** — whether the two surveys may be published is
unresolved (`context/archive_deposit.md` §3). Exactly one of the following
two sentences is to be used, and no owner or licence is to be named until the
question is settled.

> *If deposit is permitted:* The point clouds, waveform records and
> evaluation labels of both surveys are archived at `[REPOSITORY]` under
> `[DOI]`, together with the saved model outputs the paper's numbers are
> scored from.

> *If deposit is not permitted:* The Pielach survey is publicly available
> from its own published record (Mandlburger et al. 2025, DOI
> 10.48436/taz19-r6618, CC BY 4.0), including the classified point cloud used
> here as a reference and the water surface model used as baseline B1. The
> Inn survey and its evaluation labels are available from the data owner on
> reasonable request.

The analysis code, the two pre-registered protocols and the one-command
regeneration of every table, figure and headline number in this paper are in
the repository at `[CODE DOI]`. `python scripts/make_paper.py` re-scores the
saved model outputs, re-measures both site profiles, checks 97 reported
numbers against their recorded values and fails before writing anything if
one differs; it fits nothing. Reproducing the numbers end to end, rather than
re-scoring them, additionally requires the archived inputs above (about 3 GB),
without which the one-command claim holds only on the authors' machine.

---

## Open decisions

1. Venue, which fixes length and template. Nothing in this draft depends on
   it; trimming is a separate step and no LaTeX conversion has been started.
2. The data licence, which fixes the availability statement above.
3. Whether the transfer study (§7, supplementary) stays in or is dropped.
4. Whether to implement an elevation-free canopy stage before submission, or
   to state the dependency as a limitation (currently the latter, §8).
5. Whether the abstract's final two sentences survive the word limit; they
   carry two of the paper's three stated limits.
