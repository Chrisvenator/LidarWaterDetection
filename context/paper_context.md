# Paper context — water/land classification from full-waveform bathymetric LiDAR without labels

Working document for drafting a publication from this repository.
Written 2026-10-10. Every number below has a named source in-repo; nothing here
is from memory. Items marked **[VERIFY]** are not yet established and must be
checked before they enter a draft.

---

## 1. What the repository actually did

A water-vs-land point classifier for 532 nm topo-bathymetric UAV LiDAR, built
with **no human labels at training time**. Labels are bootstrapped by a
rule-based auto-labeler from waveform physics, then used to train a deep
waveform model, then refined by a geometric water-surface model. The pipeline
was built on one survey (Pielach, Austria) and then forced to generalise to a
second, deliberately dissimilar one (Inn), which is where most of the
scientific content came from.

Two artefacts exist:
- `src/labeling/`, `src/features/`, `src/training/` — the Pielach-specific
  research pipeline (hardcoded paths, absolute z constants).
- `src/lidarwater/` — the generalised library: `derive_site_config(cloud)`
  measures four site properties and rebases the Pielach constants, so the same
  code runs on an arbitrary survey. Golden tests assert the derivation is an
  exact no-op on Pielach (`tests/test_golden_parity.py`, `pytest -m golden`).

---

## 2. Candidate theses — pick one before writing a word

**A. The negative-transfer result (recommended).**
*Waveform-shape features for water detection do not transfer between surveys,
because the strongest ones encode the vendor's waveform export format rather
than the physics. Per-site fitting with an elevation-free bootstrap is the
correct architecture.*
**Re-measured 2026-11-11 (§12): holds only in a weaker form. Transfer fails,
but the "because export format" clause is not supported and "reflectance rank
transfers" is withdrawn. Use the §12 wording.**
Strongest evidence, most surprising, hardest to get from a single dataset, and
it is a result other groups can act on. Risk: a negative result needs airtight
measurement, and n=2 surveys limits the claim (see §8).

**B. The label-free pipeline.**
*A rule-based waveform bootstrap plus geometric refinement reaches F1 0.911
(abstentions counted; 0.931 on decided points only) against an independent classified reference, with zero training labels.*
Cleanest story, easiest to write, but weakest novelty — label-free bootstrapping
is not new, and the validation is one site.

**C. The elevation-leakage result.**
*Elevation-band bootstrapping silently teaches the model an elevation rule.
97.68% of the Inn output is reproduced by the single rule `z < 380.44 m`,
despite z never being a model feature. An elevation-free surface bootstrap
fixes it: 61.0% -> 97.2% balanced accuracy.*
**Audit 2026-11-11: both figures in C are weaker than stated — see §3 and §11 Q2.
The 97.68% run is not on disk, and on the region labels a single z rule is
statistically indistinguishable from the pipeline.**
This is the sharpest single finding in the repo and the most reusable warning.
Works well as the core of A, or as a standalone short paper.

**Recommendation: A as the frame, C as the mechanism, B as the method section.**
C explains *why* the naive cross-site attempt fails before the feature analysis
even gets a say, and A is what the reader should do about it.

---

## 3. Evidence ledger

Strength column: **hard** = measured against human/independent labels,
**soft** = measured against pipeline-derived labels (partly circular),
**[VERIFY]** = not yet measured.

| Claim | Number | Source | Strength |
|---|---|---|---|
| Waveform-only classification works within a site | 11 scalars: AUC **0.890 [0.806, 0.946]** Pielach (n = 26,645, 28 blocks), **0.993 [0.990, 0.995]** Inn (n = 180,394, 199 blocks). Raw grid: 0.888 [0.800, 0.949] / 0.999 [0.999, 1.000]. 10 m block CV | `src/diagnostics/measure_transfer.py` → `runs/transfer/transfer_results.json`; `context/cross_site_transfer.md` §1 | **hard on Pielach** (independent reference, wide interval); **agreement with hand-drawn regions on Inn** (easy interiors, dev-era). Old 0.989 / 0.972 were pipeline-label scores (reproduced as 0.980 / 0.988) — superseded (§12) |
| …same, on the 65 picked points | AUC 1.000, balanced 0.972 [0.929, 1.0] | ibid. §1 | **uninformative**: saturated on a small set with an unusually bright land sample. Old 0.902 withdrawn |
| Waveform-only transfer fails | Pielach→Inn: 0.567 [0.551, 0.580] raw, 0.430 [0.413, 0.448] site-rank, grid 0.647 [0.593, 0.690]. Inn→Pielach: 0.702 [0.602, 0.773] raw, 0.725 [0.623, 0.805] site-rank, grid 0.638 [0.590, 0.670]. Gap to within-site (paired): 0.426 [0.413, 0.443] and 0.188 [0.116, 0.266] | ibid. §2 | **hard, re-measured.** Pielach→Inn is chance; Inn→Pielach is weak but above chance, balanced accuracy 0.52–0.57. "Chance in both directions" is too strong |
| Dropping the four non-transferring features does not rescue transfer | 7 features: 0.454 / 0.442 (Pielach→Inn), 0.711 / 0.627 (Inn→Pielach) | ibid. §2 | **hard, confirmed** |
| Only reflectance *rank* transfers | Pielach→Inn reflectance rank: **0.601 [0.486, 0.740]** on regions (0.970 on the 65). Inn→Pielach: 0.766 [0.633, 0.860] | ibid. §3 | **WITHDRAWN.** Interval includes 0.5 on the regions; reflectance does not order the classes on Inn's regions at all (own AUC 0.457 [0.303, 0.577]) |
| Adding waveform features *degrades* that | regions: +7 features −0.032 [−0.131, 0.084] (no change); +11 features costs 0.107 [0.042, 0.187]. On the 65: costs 0.134 / 0.151. Inn→Pielach: +11 *helps* 0.044 [0.009, 0.080] | ibid. §3 | **WITHDRAWN as stated**; an artefact of the 65 except for the 11-feature case in one direction |
| Absolute dB is irreconcilable, rank nearly coincides | honest labels: Pielach water/land −23.18/−15.35 dB, Inn −6.75/−4.69 dB; ranks 0.404/0.806 vs 0.479/0.532 | ibid. §3 | **first half holds** (raw-dB transfer 0.460 / 0.588); **"rank nearly coincides" WITHDRAWN** — Inn land rank is 0.53, not 0.88 |
| The four features die or reverse across the two surveys | water−land shift, cloud sd: `max_amp_norm_by_energy` −0.80 [−1.21, −0.33] → +0.05; `gap_ratio` −0.60 [−0.78, −0.43] → +0.17 [0.10, 0.23]; `n_gaps`/`n_clusters` −0.30 [−0.60, −0.11] → +0.07 [0.03, 0.11] | ibid. §4 | **hard, confirmed qualitatively.** Sign depends on class definition: vs pipeline labels Pielach `max_amp_norm_by_energy` is +0.58 |
| …because they describe the export format, and that is why transfer fails | common echo-window re-export of both surveys: gap/cluster shifts vanish (Inn `n_gaps` mean 0.001; Pielach `gap_ratio` −0.60 → −0.13 [−0.42, 0.13]); scalar transfer unchanged (Pielach→Inn −0.033 [−0.057, −0.004]); raw grid recovers partly only after matching the time axis (+0.080 / +0.159, to 0.727 / 0.797) | ibid. §5 | **NOT SUPPORTED.** The features do reflect what the export keeps, but harmonising the export does not restore transfer. Larger measured difference: echo width 69 vs 3 samples, record ends 7 Pielach-equivalent samples after first return |
| What survives is consistent but weak | `peak_amp_ratio` −0.32 [−0.42, −0.20] / −0.22 [−0.31, −0.14]; `energy_ratio_late` +0.99 / +0.20 (same sign). `energy_concentration` +0.09 [−0.17, 0.41] / +0.48 and `depth_proxy_m` −0.12 [−0.33, 0.06] / −0.20 are not significant on Pielach | ibid. §4 | **hard, weakened**: one feature agrees cleanly, not three |
| Elevation leakage | 97.68% of Inn final output reproduced by `z < 380.44 m` | `CLAUDE.md`, failure mode 5 | **downgraded, [NOT REPRODUCIBLE WITHOUT FIT]**: the z-band run is not on disk, so 97.68% is unverifiable. Context it needs: the *corrected* output is itself 89.0% (base) / 94.7% (all flags) reproduced by `z < 380.77`, and against the region labels that one rule scores 96.0% [92.6, 98.3] vs the pipeline's 97.1% [96.2, 97.9] — indistinguishable. Only the 65 separate them (77.8% [68.8, 87.1] vs 93.1% [86.0, 98.6]), and that gap is the 15 "probably-land" points on one gravel bar. **Update 2026-11-16 (§15):** on the no-look labels the z rule scores 95.2% [91.4, 97.9] against the pipeline's 98.6% (paired +0.034 [0.007, 0.070]), and 0% / 4% land recall on the two strata where land lies at or below the level, so the pipeline does not merely reproduce elevation there |
| Elevation-free surface bootstrap fixes it | Otsu over all points −7.10 dB / 61.0% balanced; over surface layers −0.46 dB / 97.2% (100% water, 94.4% land); stable across 2–4 m cells | `src/diagnostics/verify_ledger.py` → `paper/tables/ledger_checks.json` | **re-measured 2026-11-16: thresholds are −7.05 dB and −0.22 dB with current code (not −7.10 / −0.46); 61.0% and 97.2% (100% / 94.4%) reproduce exactly.** **Confirmed on the 65** (97.2%, block CI [93.0, 100], identical at 2/3/4 m). On the regions: 96.2% [94.8, 97.6] at 3 m, and *not* cell-stable (94.2% / 96.2% / 97.4% at 2/3/4 m). All-points Otsu figure not re-measured. Sheet bootstrap on the no-look labels (§15): 97.6% [95.9, 99.1] with unlabelled counted as not-water, 69.5% when unlabelled counts as wrong (25,695 of 175,650 unlabelled; land below the level is 63% unlabelled, never called water) |
| Flatness alone is insufficient | cell flatness: 100% water recall, ~40% land; per-point planarity reverses (water 0.61, land 0.73) | `src/diagnostics/verify_ledger.py` → `paper/tables/ledger_checks.json` | **confirmed 2026-11-16** on the 65: a coherent sheet alone gives water recall 1.00, land 0.39; mean planarity 0.612 / 0.729 |
| Pulse-length dependence of a fixed-window feature | `energy_concentration > 0.85` gate passes 48.6% of Pielach, 0.78% of Inn (153-bin vs 60-bin pulses); percentile rebase 0.294 → 13,481 candidates | `src/diagnostics/verify_ledger.py` → `paper/tables/ledger_checks.json` | **re-measured 2026-11-16.** 48.6% confirmed. 0.78% holds for un-gated probe records (0.8%); the noise-gated feature column passes 3.6%. Occupied grid bins, median: Inn 150, Pielach 41 (the "153 vs 60" definition is not recorded). 79 / 13,481 were taken with the shipped Pielach model on Inn under site standardisation: 62 / 13,819 today; with the per-site fit 2,174 / 19,253. **New:** the gate is derived on un-gated grids and applied to the gated feature, so 0.294 passes 57.0% of Inn, not 48.6% |
| Grid anchoring matters for full-record exports | energy captured **8.0%** → 87% with `grid_origin="first_return"` | `src/diagnostics/verify_ledger.py` → `paper/tables/ledger_checks.json` | **re-measured 2026-11-16**: 7.95% → 87.1% (median over 2,000 probe records, amplitudes as recorded; 1.6% → 97.5% with the noise floor removed). "7.8%" corrected |
| Noise pedestal corrupts gap/cluster features | `n_gaps` +4.86σ → −0.81σ, `energy_ratio_late` +3.02 → +0.66 with `noise_gate` | `src/diagnostics/verify_ledger.py` → `paper/tables/ledger_checks.json` | **confirmed 2026-11-16** on 20,000 evenly spaced records: `n_gaps` +4.84σ → −0.81σ, `energy_ratio_late` +3.03 → +0.66. Shipped model on Inn: 97.6% water with shipped statistics, 68.3% with site statistics; head agreement 39.8% / 42.5% |
| Final Inn accuracy, per-site fit | **Base config (all three flags off), fresh fit with current code: 99.4% balanced [99.1, 99.7] vs 180,394 region-labelled points; 96.6% [91.4, 100] vs the 65 picked points.** Same config with the stale 2026-09-06 models every earlier figure used: 97.1% [96.2, 97.9] / 93.1% [86.0, 98.6]. Flags on those stale models (dev-set numbers only): +`resolve_uncertain` 98.5% / 96.6%; +`majority_filter` 99.2% / 98.3%; +`surface_prior` 99.9% / 100% | `src/diagnostics/audit_inn_labels.py` → `runs/Inn_audit_{base,ru,ru_mf,all,refit,refit_all}/audit_labels.json` | **"99.9% vs 208k hand labels" WITHDRAWN.** 208,960 is a row sum over overlapping files; 180,394 unique points. Region labels, not point labels; dev set for all three flags. Base numbers are reportable as "agreement with hand-drawn regions"; intervals are 10 m block bootstrap. See §11 Q1–Q3. **Superseded as the Inn headline by the no-look row below (§15)** |
| External label-free baselines, both sites | **Pielach: the reference dataset's own published water surface model + 0.30 m scores F1 0.909 [0.854, 0.947] against our 0.911; paired -0.002 [-0.023, 0.031].** Inn A: GMM on elevation + reflectance 0.942 [0.930, 0.953] against our 0.986, paired -0.043 [-0.055, -0.032]; the same GMM beats us on land below the waterline (0.976 against 0.920, paired +0.056 [0.035, 0.072]) and k-means on the waveform gets 30 of 36 bright shallow-margin points where we get 3. B2 on Pielach collapses to 0.454 | `src/diagnostics/evaluate_baselines.py` → `runs/baselines/baseline_results.json`; protocol `context/baseline_protocol.md` (commit 83a2b2f) | **one-shot, protocol frozen first.** The generality claim is externally supported: no baseline works on both sites. But Inn strata C and D are **not** evidence for the sheet bootstrap — a GMM on elevation and reflectance handles them too. B2 and B3 are baselines in the spirit of C4 and C5, not reimplementations of them (related_work "Reimplementation fidelity", 2026-12-02). See §17 |
| Inn no-look test, per-site fit, base config | **98.6% balanced [98.2, 98.9]** strict scoring (abstention wrong for both classes), n = 175,650, 191 blocks, seed 42; seed 43 98.5%. Old scoring (abstention on land = right): 99.5% [99.2, 99.7]. Flags on: 99.7% (dev-era). New-only points (n = 10,826, 59 blocks): 97.1% [95.3, 98.6] | `src/diagnostics/evaluate_inn_testset.py` → `runs/inn_testset/testset_results.json`; protocol `context/inn_testset_protocol.md` (commit fe03abc) | **hard, one-shot, blind labels — but 94% of the points lie in the area of the old development regions, and the unlabelled shoreline strip (39k points) is excluded.** See §15 |
| Pipeline beats elevation where elevation is wrong | Land 1.6 m below the level (C, n = 2,249, 10 blocks): pipeline land recall 0.920 [0.879, 0.946] / 0.922, elevation 0. Gravel spit at the level (D, n = 2,121, 8 blocks): 1.000 vs 0.040. All points (A): +0.034 [0.007, 0.070]. New-only (B): +0.024 [−0.032, 0.102] | ibid. | **pre-registered criterion met, both seeds (§15).** Limits: C lies wholly inside the old development regions; D is also solved by a bare reflectance cut (0.9995); not separable from elevation on the untouched points (B) |
| Pipeline misses bright shallow water at the bank | `geometry-water`: 3 of 36 (seed 42), 2 of 36 (seed 43) called water; elevation 36 of 36, bootstrap 21, flags on 5–6 | ibid. | **hard but tiny** (36 points, 3 blocks; a direction, not a rate). **Diagnosed 2026-11-16 (§16):** 27 of 32 land calls are outside the footprint with both heads saying land; only 5–6 are the 0.5 guard of §11 Q5 |
| Residual error is abstention, not error | de-duplicated: of 7,743 missed water points (of 136,502), 5,518 labelled uncertain, 2,225 land/canopy | `runs/Inn_audit_base/audit_labels.json` | **confirmed** (region labels; original 7,502 / 5,395 / 2,107 double-counted overlaps) |
| Pielach vs independent reference | point F1 0.931 (IoU 0.872, P 0.923 / R 0.940) on 25.4k coincident hard returns; 2D footprint IoU 0.597 (F1 0.748); water surface +0.32 m vs WSM, RMSE 0.35 m | `validation_results/validation_report.json` | **downgraded, still the best number.** F1 0.931 silently drops our 1,203 uncertain points (778 of them reference water). Counting abstention as a miss: **F1 0.911, P 0.923 / R 0.899, n = 26,645**. All matches fall in 28 ten-metre blocks; block-bootstrap F1 interval [0.842, 0.953] (0.931 version: [0.871, 0.969]). Only 11.4% of our points have a coincident reference return. Reference is the dataset's shipped classes: points from the OWP + SVB chain, labelled by a method the dataset does not document beyond "Pix4Dsurvey (point cloud labelling)" (related_work M2) — not field truth (§11 Q4–Q5) |
| Independent survey points | land control 4/4; water transects 35/42; overall 84.8% (39/46) | `validation_results/`, `survey_validation_report.json` | **confirmed it ran; too small to carry a claim.** Water 35/42, Wilson 95% [0.69, 0.92], but the 42 are 5 transects in a 39 × 22 m patch and all 7 misses are the shallow ends of 3 of them. Land 4/4, Wilson [0.51, 1.00]. 0 of 8 underwater targets fall in the cloud. Use as qualitative support for the margin bias only |
| Systematic bias | under-call water at shallow/gravel channel margins, consistent across all three validation angles | ibid. | **confirmed and diagnosed** (§11 Q5): it is the 0.5 probability guard, not the z margin or the footprint |
| Canopy stage | CV macro-F1 0.998, AUC 0.99996; mid-band canopy fraction 0.472; water sanity 0.17% false canopy | `models/canopy_v1/metrics.json` | soft (bootstrap labels). Values match the file (0.9984, 0.99996, 0.4718, 0.0017); re-measuring them needs a fit, so **[NOT REPRODUCIBLE WITHOUT FIT]** beyond the file |
| Multi-echo intuition is backwards | dry gravel/meadow produce more peaks/gaps/clusters than water; water is compact and early | `context/knowledge_base.md`, diagnostics | soft (classes defined by pipeline labels); not re-checked |

**Inn label provenance (re-measured 2026-11-11, supersedes the 2026-10-27 note).**
- *Regions ("192k" / "208k")*: seven CloudCompare cuts,
  `data/Inn_DeepLearning_labels/*.asc`. Category: **points inside regions a
  human drew** — not point-by-point labels, not propagated, not pipeline-derived.
  Evidence: every file's header line 1 is
  `//X Y Z reflectance_dB wcn_proba wcn_xgb_proba canopy_proba reconstructed_label final_label`,
  i.e. they were cut from `runs/Inn_DeepLearning/pointclouds/labeled_pointcloud_final.csv`;
  the embedded `final_label` disagrees with the region's class in thousands of
  rows (water2: 1,849 rows carry 0 and 3,356 carry 2), so membership was not
  produced by filtering on the pipeline label.
  **The counts were wrong.** 208,960 and 192,301 are sums of file lengths
  (`scripts/validate_labels.py:56-59` stacks the files; nothing de-duplicates).
  The files overlap: water1∩water2 10,849, water1∩water3 2,390,
  deep_water∩water2 15,077, deep_water∩water1 1,952. Unique points: water
  136,502 + land 43,892 = **180,394 (78.2% of the cloud, not 83%)**. deep_water
  adds only 1,332 points not already in water1/2. No point is in both a water
  and a land region.
  Dev-set status: file times are 16:59–17:01 on 2026-09-21 and the three flag
  commits follow at 17:13, 17:48, 18:10; `deep_water.asc` is stamped 17:55,
  fifteen minutes before the `surface_prior` commit whose message scores it.
  Author, 2026-11-11: the regions were drawn "looking at the reflectance and
  the geometry". So they are independent of the model's output, but **not of
  the method's cues** — the surface bootstrap splits flat sheets by
  reflectance, which is the same judgement the author made by eye. Agreement
  with them partly measures "the pipeline sees what a human sees in
  reflectance + geometry", which is weaker than agreement with ground truth.
- *The 65 picked points* (`water.txt` 29, `land.txt` 21, `proabably-land.txt`
  15; file times 2026-09-06 17:43, before the Inn site models existed at 21:07
  and before `scripts/sample_for_labeling.py` wrote its strata at 22:31 — none
  of the 65 is in any stratum file, so they did not come from that script. Author, 2026-11-12: they were picked at random — the earlier "clicked by eye" note here was wrong. Their plan-view extent, 171 × 98 m, covers the cloud's 172 × 101 m, and 46 of 65 inside regions holding 78.2% of the cloud is what a random draw gives (binomial p = 0.10)).
  **46 of 65 lie inside the regions** (25 water, 13 land, 8 probably-land), so
  the two label sets are not independent. The 19 outside are correct in every
  configuration including base, so they discriminate nothing.
  Composition, measured — not a statement about how they were picked: all 36 land points have `wcn_proba` < 0.004 — no land point near the
  decision boundary was picked. 34 of 36 are brighter than 0 dB; of the
  regions' land points only 41% are. All 15 probably-land points sit in one
  31 × 16 m patch (9 ten-metre blocks). 65 points occupy 54 ten-metre blocks.
  "Blind" holds only in time, and only for the base configuration:
  `resolve_uncertain` and `majority_filter` were scored on this set.

**The reference validation is still the most valuable number in the repo** —
the only one measured against a third-party classified point cloud (Mandlburger
et al., Pielach, TU Wien, 24–25 Oct 2024, DOI 10.48436/taz19-r6618, CC-BY 4.0).
Quote it as **F1 0.911 [0.84, 0.95] with abstentions counted**, not 0.931, and
say that it covers 28 ten-metre blocks of one reach.

---

## 4. Figures and tables (rewritten 2026-11-16 for the methods paper)

Everything below is regenerated by `python scripts/make_paper.py` (no fit)
into `paper/figures/` (vector PDF + 300 dpi PNG) and `paper/tables/`
(`.md` + `.csv`). Plot code: `scripts/paper_figures.py`.

**Main figures**

| # | File | Shows | Source data |
|---|---|---|---|
| 1 | `fig1_study_sites` | Pielach with the 28 reference blocks; Inn no-look regions with strata C, D, E marked; stratum B on its own panel | Mandlburger matches; `data/Inn_DeepLearning_Labels_nolook/` |
| 2 | `fig2_bootstrap_diagnosis` | Pielach, per 3 m cell: top surface against highest dense layer, and what each bootstrap makes of it | `diagnose_bootstrap.cell_classes` (§14) |
| 3 | `fig3_where_elevation_fails` | **Key figure.** Inn sections through C and D: reference labels, pipeline, elevation rule, water level drawn | `runs/inn_testset/inn_unified_seed42_rep0/methods.npz` |
| 4 | `fig4_the_limit` | Inn stratum E and a Pielach margin section, same three rows | same, and `runs/ablation/pielach_unified_seed42_rep0/arms.npz` |
| 5 | `fig5_pielach_result_map` | Unified pipeline against the reference per matched point: agreement, false negatives, false positives | same Pielach fit |
| 6 | `fig6_method_schematic` | Site profile → sheet bootstrap → models → geometry → (canopy); also `.svg` | drawn |
| 7 | `fig7_baseline_comparison` | **Key figure.** Every label-free method on both sites with intervals: only our row is high in both panels | `runs/baselines/baseline_results.json` (§17) |

Figures 4 and 5 show the *unified* seed-42 Pielach fit (F1 0.903), not the
shipped point cloud behind the 0.911 of §11.

**Tables**

| # | File | Content |
|---|---|---|
| T1 | `T1_headline` | both sites, pipeline flags off / on, bootstrap alone, elevation rule, reflectance threshold, with block intervals and both seeds |
| T2 | `T2_inn_strata` | Inn strata A–E, every method |
| T3 | `T3_ablation_{F1,balanced_accuracy,paired}` | arms of the unified fits (§14) next to the §13 fits |
| T4 | `T4_site_profiles` | `derive_site_config` measurements, both sites |
| T5 | `T5_baselines` | external label-free baselines on both sites, Inn strata A–E (§17) |
| – | `headline_checks` | 111 recorded-against-regenerated checks |
| – | `ledger_checks.json`, `inn_stratum_E_diagnosis.{json,csv}` | §16 |

Gaps to state in the paper: Pielach was never run with flags on (T1 cell
"not run"); Pielach has no strict score, so the two sites share only the
water-vs-rest balanced accuracy.

**Supplementary figures (transfer study, §12)** — built 2026-12-03, branch
`transfer-figures`. Read from `runs/transfer/transfer_results.json` and from
the feature cache that run scored (`runs/transfer/cache/<site>_native.parquet`
and `<site>_native_grids.npy`, both gitignored). Nothing is re-fitted and
none of the four is needed for the methods claim.

| # | File | Shows | Source data |
|---|---|---|---|
| S1 | `figS1_transfer_matrix` | trained × tested AUC with the within-site diagonal, then every feature set and encoding against chance | `q1_within_site`, `q2_waveform_transfer` |
| S2 | `figS2_feature_shifts` | per-feature water−land shift, both surveys on one axis; the four export-format features marked † | `q5_feature_shifts`, `q5_shift_agreement` |
| S3 | `figS3_reflectance_transfer` | reflectance in dB against its within-site rank, both surveys overlaid; then where each class sits in rank space | `q3_reflectance_transfer`, `q5_feature_shifts`, cached reflectance |
| S4 | `figS4_waveform_archetypes` | mean normalised waveform per class and survey with the interquartile band | cached waveform grids, honest labels |

The honest-label join behind S3 and S4 is checked against the label counts
`measure_transfer` recorded, so a figure cannot plot a different reference
than §12 read.

Three things read differently in the plots than in the §12 tables, all
stated rather than smoothed over:

1. **Inn's reflectance ROC is not monotone** (S3, panel B: the two class
   curves cross near rank 0.42). As a water score its AUC is 0.457 — below
   chance, i.e. water is nominally the darker class — yet a single
   dark-is-water threshold scores 0.705 balanced accuracy on the same
   regions, which is the 70.5% CLAUDE.md records. AUC assumes a monotone
   score and understates reflectance here; the two numbers are consistent
   only because the empirical ROC is non-concave. Do not quote the AUC as
   "reflectance is useless on Inn".
2. **Pielach's land records are the more sharply peaked of its two classes**
   (S4: `max_amp_norm_by_energy` 0.230 against 0.181, feature AUC 0.277) —
   the opposite of the "water waveforms are compact and early" heuristic the
   first labeller was built on. The mean grids show the same thing: water's
   mean curve is wider (half-maximum 10 bins) than land's (3 bins), because
   water's surface and bed echoes sit at different delays per point.
3. **The export four are not the only features that flip** (S2):
   `energy_center_norm` and `n_peaks` reverse sign between the surveys too,
   so six of eleven flip, not four. That is why dropping the four leaves
   transfer where it was (figure S1, panel B) — §12's Q4 reached the same
   place by re-exporting instead. Of the five that keep their sign, only
   `peak_amp_ratio` keeps a comparable size with both intervals clear of
   zero; `energy_ratio_late` keeps its sign but is five times larger on
   Pielach (+0.99) than on Inn (+0.20).

**Older diagnostic plots** (`validation_results/water_extent_overlay.png`,
`models/v10/*.png`, `models/final/*.png`, `models/canopy_v1/*.png`,
`runs/Inn_DeepLearning/plots/*.png`) are diagnostic-grade and show the
shipped Pielach pipeline or the stale September Inn models; do not reuse.

---

## 5. Method, as it would appear in a paper

Stage names below match the code so the paper and repo stay reconcilable.

1. **Waveform parsing** — `lidarwater.io`: per-echo records, 200-bin dense amplitude grid, per-sample max normalisation. Grid anchoring is site-dependent (`grid_origin`).
2. **Site derivation** (`site.py`) — measure water level (densest 0.1 m z-bin), a reflectance percentile, waveform energy distribution, and fraction of cloud above a per-cell ground surface. These rebase every absolute constant. Architecture and dimensionless ratios untouched.
3. **Bootstrap** — either elevation bands (Pielach) or the elevation-free surface method (`BootstrapConfig(method="surface")`): rasterise, take each cell's top surface, keep cells whose top agrees with neighbours, split by median reflectance *of the surface layer only*.
4. **Waveform classification network** (WCN) — three-phase: masked waveform autoencoder (self-supervised), supervised fine-tuning with confidence-weighted focal loss, two rounds of pseudo-label refinement. 11 dimensionless scalars + the raw grid. `reflectance_dB` appended per-site only.
5. **Geometric refinement** — two-tier concave-hull footprint from high-confidence anchors, 2 m local water-surface grid with Gaussian smoothing and RANSAC fallback, inside-footprint + z ≤ surface + 0.3 m → water. Optional waterbed reconstruction under canopy.
6. **Canopy stage** — XGBoost on echo rank within pulse, height above a *water-aware* ground reference, points-overhead counts. Runs after the water model because water depth otherwise masquerades as vegetation height.
7. **Optional cleanup** — `resolve_uncertain`, `majority_filter`, `surface_prior`. Each is off by default and each is a measured accuracy step (§3).
8. **Vector product** — probability-field contour extraction at three thresholds (0.35 / 0.50 / 0.65), canopy excluded as evidence, gaps bridged by nearest-neighbour fill.

Spatial cross-validation throughout: 5 folds split on y-coordinate percentiles, never random, to prevent spatial leakage.

---

## 6. Related work — anchors to establish, NOT to cite from memory

Do not write a single citation without checking it. Run the `research` skill
against primary sources for each of these:

**Checked 2026-11-16 — full source list, status marks, venue comparison,
positioning and baseline candidates are in `context/related_work.md`.** Cite
from that file only, and only at the level its status mark allows. Per-anchor
status is appended to each bullet below.

- **Mandlburger and co-workers**, topo-bathymetric UAV LiDAR, RIEGL VQ-840-GL, Pielach. The reference dataset's own authors. Non-negotiable citation, and the closest prior art. **[VERIFY]** exact publications, years, and what they claim about water-surface detection. → *Verified (related_work §1). The 2025 paper and the dataset record do not describe how the reference classes were made; the 2015 paper's rule is "at or below an operator-drawn water-surface model = water". The 2020 sensor paper is confirmed as a record only.* → *2026-12-02: the 2020 sensor paper (M3) read in full; it documents ~1.5 ns pulses and unconditional range-gate waveform recording on the VQ-840-G.*
- **RIEGL VQ-840-GL** sensor specification, and the **OWP/SVB** (Online Waveform Processing / Surface-Volume-Bottom) processing chain. **[VERIFY]** whether SVB's export behaviour is documented publicly — the paper's central mechanism (the gap/cluster features encode the export format) depends on being able to describe it precisely and fairly. → *Sensor and SVB verified (related_work §2, §3). **No public source documents an "SVB export format".** What is public is the instrument's two waveform recording modes (detection-triggered sample blocks vs. unconditional range-gate section); the claim must be reworded on that basis (related_work S3).* → *2026-12-02: reworded in CLAUDE.md, §5's failure table, §8, §12 and `paper/draft.md` §3. The paper may say the two surveys' records have the form of the two modes; which mode each survey used is an inference.*
- **Full-waveform LiDAR decomposition** — Gaussian decomposition and deconvolution literature. **[VERIFY]** → *Partly verified (related_work §3): bathymetric decomposition papers read; five Elsevier entries (Wagner 2006, Mallet & Bretar 2009, Jutzi & Stilla 2006, Roncat 2011, Wang 2015) confirmed as records only.* → *2026-12-02: second attempt (indexes, repositories, author copies) found no legitimate readable copy; still records only. Background, not blocking.*
- **Water-surface and bathymetric-bottom detection** from green-wavelength LiDAR; refraction correction. **[VERIFY]** → *Core verified (related_work §4, §5); Westfeld 2017 record only, Guenther 2000 and Philpot 2019 unverified.* → *2026-12-02: Philpot 2019 record verified (content not read); Guenther 2000 located at DTIC but unreadable (403). The shallow-water merge limit that `paper/draft.md` §6.4 and §7 call physical is cited to M6, C5, W4 and M3, all read in full (related_work R3 note).*
- **Label-free / self-supervised point-cloud classification**, masked autoencoders for 1-D signals. **[VERIFY]** → *Core verified at abstract level (related_work §6). A masked autoencoder on full-waveform LiDAR already exists (Ghost-FWL / FWL-MAE, 2026).* → *2026-12-02: Ghost-FWL read in full in the CVPR 2026 proceedings (pp. 17164–17173, ten authors confirmed); Lee 2013 (pseudo-labelling) read in full.*
- **Domain shift and negative transfer** in remote sensing; site-relative normalisation. **[VERIFY]** → *Verified at abstract level (related_work §7); nothing found on site-relative normalisation of waveform features. A river point-cloud model that does transfer to an unseen river exists (Paul et al. 2025).*
- **ASPRS LAS classification** classes used by the reference (40 bathymetric point / river bottom, 41 water surface, 43 water column (outlier) as the dataset uses it, 9 water). **[VERIFY]** against the LAS spec version in use. → *Verified (related_work §8): 9 = LAS 1.4 R16; 40/41/43 = Topo-Bathy Lidar Domain Profile, 17 July 2013. The dataset uses 43 for "water colum (outlier)", not the profile's "submerged object".* → *2026-12-02: wording corrected here, in `validation_results/` and in the two evaluation scripts' labels.*
- **Closest prior art: C4 and C5** (added 2026-12-02; related_work C4, C4a, C4b, C5, "Reimplementation fidelity"). → *C5 read in full. C4's journal text is closed; its complete abstract, its open conference precursor (C4a) and its companion paper (C4b) were read in full. Both papers' methods differ from our B2 and B3 in ways that matter (§17). C4a already classifies land/water without hand labels from a single 532 nm channel, so the Positioning claim was rewritten. **C4's body remains unread and holds a land-depression modification**: the one open item that bears on the paper's claims.*

---

## 7. Honest framing of the Inn site

The Inn survey was not a planned second study area; it was a stress test that
broke the pipeline in five distinct ways, each of which was then diagnosed and
fixed. That history is the paper's value — but write it as a systematic
generalisation study, not as a repair log. Each failure mode maps to a
mechanism:

| Failure | Mechanism | Generalisable lesson |
|---|---|---|
| Grid anchored at `times[0]` captured 8.0% of energy | Pielach's records hold short sample blocks around echoes, Inn's a contiguous range-gate section — the instrument's two recording modes (related_work S3, M3, M6); which mode each survey used is inferred from the data, not documented | Waveform features must be anchored to a *detected* return, not a record start |
| Energy gate passed 0.78% of points | Fixed 30-bin window sized to a 60-bin pulse; Inn's pulses span 153 bins | Window-based features need pulse-length normalisation, not threshold rebasing |
| Gap/cluster features went flat | 80% of a full record is above-zero digitiser noise | Noise gating is a precondition, not a refinement |
| Reflectance excluded by design | dB scale is a scanner/survey property | Dimensionless-by-design can discard the dominant signal; per-site inclusion is the fix |
| 97.68% of output = an elevation rule | Bootstrap took elevation and nothing else | The teaching signal leaks even when the feature is withheld |

The fifth is the root cause of the other four mattering: a confidently wrong
model is worse than a noisy one.

---

## 8. What reviewer 2 will attack — status after the 2026-11-11 audit

1. **n = 2 surveys. — OPEN, and now fixed as a constraint.** Only Pielach and
   Inn exist; the course datasets A1–A6 have been deleted and are not
   candidates. This is a **two-survey study**. Every transfer claim must read
   "between these two surveys" (whose waveform records differ in form — related_work S3); `context/cross_site_transfer.md` §7 already
   concedes this. The 2026-11-11 re-measurement (§12) sharpens it: waveform
   recording mode, instrument settings (echo width 69 vs 3 samples, truncated range
   gate) and site are confounded, and harmonising the record format alone did not
   restore transfer, so with two surveys the cause of the failure cannot be
   named. A third site remains the highest-value missing asset, and it
   would have to be newly acquired.
2. **Circular labels. — RESOLVED for the transfer experiments (§12).**
   `src/diagnostics/measure_transfer.py` regenerates every number in
   `context/cross_site_transfer.md` with one command, on the Mandlburger
   matches (Pielach) and the hand-drawn regions (Inn), with 10 m block
   intervals; pipeline labels appear only as a marked secondary column.
   Within-site AUC on Pielach falls from 0.989 to 0.890 [0.806, 0.946].
   Still open: Pielach's reference is 28 blocks of processed, undocumented
   classification (related_work M2), and
   Inn's regions are easy interiors drawn from reflectance and geometry, so
   neither is a blind test set.
3. **Inn label sets. — RESOLVED as a question, and the answer is bad.** The
   "208k hand labels" are 180,394 unique points inside seven hand-drawn
   regions, cut from the pipeline's own output cloud, with heavy overlap
   between files. The 65 points were picked at random (author, 2026-11-12), 46 of them inside those same
   regions, and their land sample is unrepresentatively bright. Neither set
   supports the AUC 0.958 vs 0.745 comparison. Author confirms the regions were drawn from
   reflectance and geometry.
4. **Optional flags tuned on the test site. — RESOLVED by reporting base
   configuration.** Base, current code: 99.4% [99.1, 99.7] on regions, 96.6% [91.4, 100] on
   the 65 (stale models: 97.1% / 93.1%; see §11 Q3). No reach of Inn exists that the flags were not tuned on: the regions
   cover 78.2% of the cloud and were the development set, and the 19 picked
   points outside them are all correct in base already. Flag-on numbers may
   appear only as a labelled development-set ablation.
5. **"Unused" independent truth. — RESOLVED; this document was wrong.** The
   three survey CSVs were used: `src/evaluation/validate_survey_points.py`
   (commit e7c2da2, 2026-06-15) wrote
   `validation_results/reports/survey_validation_report.json` and
   `tables/survey_matches.csv` — 39/46, land 4/4, water transects 35/42, and
   0 of 8 underwater targets inside the cloud. It does not hold up as a
   headline: 5 transects in one 39 × 22 m patch, Wilson interval [0.69, 0.92]
   on water and [0.51, 1.00] on land. (Side note: the report's `by_file` block
   keys on the last word of the filename, so "control_points" is overwritten
   by "transect_points" — the 4/4 only survives in the overall totals and the
   CSV.)
6. **The margin under-call. — DIAGNOSED, not fixed.** See §11 Q5. One
   threshold explains it (the 0.5 probability guard); one threshold does not
   cleanly fix it.
7. **Reproducibility. — OPEN, and worse than listed.** Besides the data/DOI
   points: the cross-site experiments have no code (item 2); the z-band Inn run
   behind "97.68%" is not on disk; the reference set is not on disk either
   (re-download needed before the Pielach validation can be regenerated).
8. **New: the reference validation drops abstentions.** `point_level()` in
   `src/evaluation/validate_against_reference.py:179-204` scores only points we
   labelled 0/1/3/4, so the 1,203 uncertain points vanish from F1 0.931. A
   reviewer who reads the code will find it. Report 0.911.
9. **New: spatial autocorrelation.** Every accuracy in the repo was quoted
   without an interval. Point-bootstrap intervals on 180k contiguous points
   are meaninglessly narrow (±0.07 points); block-bootstrap ones are ten times
   wider. Report block intervals throughout.

---

## 9. Pre-draft checklist (rewritten 2026-11-16 for the methods paper)

**Claim** (restated 2026-12-02 after the baselines, §17). One label-free
configuration classifies water and land on two very different surveys, and
it is the only method tried that works on both: it matches the reference
group's own published water surface model on Pielach (F1 0.909 against
0.911) and beats the best label-free baseline on Inn (0.942, paired -0.043).
Elevation alone fails on Inn strata C and D and our pipeline does not, but
so does a GMM on elevation and reflectance, which beats us on C — so those
strata are not evidence for the bootstrap specifically. Known limits: bright
shallow water at the bank (Inn E, where a waveform clustering gets 30 of 36
and we get 3) and the Pielach channel margin.

Done:
- [x] Thesis fixed: methods paper, claim above. Transfer (§12) is
      supplementary.
- [x] Two-site study, stated as such (§8.1).
- [x] One configuration on both sites (§14), Pielach scored once.
- [x] Inn test set drawn blind and scored once under a pre-registered
      protocol (§15).
- [x] Ablation (§13) and block-bootstrap intervals throughout.
- [x] One-command regeneration with assertions: `python scripts/make_paper.py`
      (§16). Figures 1–6 and tables T1–T4 built (§4).
- [x] Ledger magnitudes re-measured; wrong ones corrected (§16).
- [x] Inn E diagnosed (§16).

Done (continued):
- [x] External label-free baselines run and scored once (§17): the reference
      dataset's own published water surface model on Pielach, a GMM on
      elevation and reflectance, and k-means on the waveform, each with a
      second variant. One protocol criterion fired; the claim is restated
      above.

Open:
- [ ] Verify every citation via `research` (§6). Updated 2026-12-02:
      C5, M3, L4 and Lee 2013 now read in full, C4's precursor and
      companion read in full, C4's abstract complete. Every anchor the
      paper leans on is verified **except the body of C4**, which holds a
      land-depression modification bearing on Inn stratum C; it needs
      library access. Still records only, all background: W2–W2d, W8, R1,
      C2, C14, C15, Point-BERT, Audio-MAE, Höfle & Pfeifer 2007, Wagner
      2010; Guenther 2000 unread. §17's B2 and B3 are *not*
      reimplementations of C4 and C5 (related_work "Reimplementation
      fidelity"); the wording is fixed in §17.
- [ ] Choose venue — **[VERIFY]** scope and format: *ISPRS Journal*, *Remote
      Sensing of Environment*, *IEEE TGRS*, MDPI *Remote Sensing*, or ISPRS
      Archives.
- [ ] Write the limits into the text, not a footnote: 94% of Inn's test
      points lie in old development ground; B is not separable from
      elevation; the unlabelled shoreline strip is excluded; E fails, and a
      label-free baseline gets it (§17); Pielach does not beat elevation and
      only matches the published water surface model; C and D are not
      evidence for the bootstrap; reference is a processed product on 28
      blocks.
- [ ] Data and code availability statement. The paper's numbers need
      `runs/ablation/`, `runs/inn_testset/`, `pointclouds/` and `data/`,
      all gitignored: archive them (about 3 GB) with a DOI or the one-command
      claim holds only on this machine.
- [ ] Supplementary transfer figures (§4), if the transfer study stays in.
- [x] Figure for §17: `fig7_baseline_comparison`, one panel per site,
      showing that none of the baselines works on both.

Known issues, not fixed:
- The shipped Pielach `models/labeling/v6_deep.pt` does not load in the
  library: its layers are named `wf.N.b.*`, the library's `wf.N.block.*`
  (20 keys missing, 24 unexpected; `verify_ledger.shipped_v6_loads`). Arms
  3b and 8 are therefore absent for the shipped weights (T3). `classify()`
  is unaffected, it never loads v6.
- The Inn energy gate is derived on un-gated grids and applied to the
  noise-gated feature: 0.294 passes 57.0% of Inn, not 48.6% (§16).
- Pielach reference data is not on disk; the 0.911 of §11 is regenerated
  from `validation_results/tables/per_point_matches.csv`, not from the raw
  reference.
- `[NOT REPRODUCIBLE WITHOUT FIT]`: the 97.68% elevation-leakage figure
  (z-band Inn run not on disk) and the canopy cross-validation metrics
  beyond their saved file.

---

## 10. Raw material already written

Pile these into the fragments file rather than rewriting them:
`context/cross_site_transfer.md` (rewritten 2026-11-11 from `measure_transfer.py`),
`CLAUDE.md` failure-mode section, `context/canopy_plan.md` (design + iteration
log), `context/knowledge_base.md` (974 lines of domain notes),
`validation_results/README.md` and `reports/`, `docs/usage.md` + `docs/api.md`.

---

## 11. Audit findings (2026-11-11)

Scripts: `src/diagnostics/audit_inn_labels.py`,
`src/diagnostics/audit_pielach_validation.py`. Outputs:
`runs/Inn_audit_*/audit_labels.json`,
`runs/Pielach/audit/pielach_validation_audit.json`. All intervals are 95%
percentile bootstrap over 10 m plan-view blocks, 2,000 draws, unless marked
Wilson. Branch `paper-audit`.

**Q1 — What are the Inn "208k hand labels"? Verdict: region labels, miscounted.**
Seven regions a human drew in CloudCompare from reflectance and geometry, cut
from the pipeline's output cloud. 208,960 and 192,301 are sums over
overlapping files; the unique count is **180,394** (136,502 water, 43,892
land; 78.2% of the cloud). They were the development set for all three
optional flags. *Withdrawn:* "99.9% vs 208k hand labels", "192k hand labels",
"83% of the cloud". *Relabelled:* every number on them is "agreement with
hand-drawn regions (development set)". Detail in the provenance note under §3.

**Q2 — The 65 "blind" points. Verdict: randomly picked, but not independent
of the regions, and their land sample is easy.**
Picked at random by the author (stated 2026-11-12; this section first said
"clicked by eye", which was wrong). Checked 2026-11-12 against
`runs/Inn_audit_refit`: their spread is consistent with a random draw, but 34
of 36 land points brighter than 0 dB cannot be a uniform draw from the cloud's
land — 41.5% of the cloud's non-water points are that bright (binomial
p ≈ 2e-11) — so either land was drawn from a brighter subset or the picks
were not uniform over points. Cause not established; the consequence below
stands either way. 46 of 65 lie inside the regions. No land point has
`wcn_proba` above 0.004; 34 of 36 land points are brighter than 0 dB against
41% of region land. Measured consequence: a bare reflectance cut at +0.25 dB
scores 97.2% [92.9, 100] on the 65 and **70.5% [64.3, 78.4] on the regions**
(land recall 41%), because the 65 contain almost no dark vegetated land.
*Downgraded:* every reflectance-based figure on the 65 — "+0.25 dB gets 97.2%",
"reflectance rank transfers at AUC 0.958", "0.958 → 0.745", "AUC 0.902".
*Confirmed:* surface bootstrap 97.2% on the 65; it also holds on the regions
(96.2% [94.8, 97.6]), which the reflectance cut does not — so the bootstrap's
"isolate the surface layer" step is doing real work. That contrast is new and
is stronger evidence for the bootstrap than the original 65-point figure.

**Q3 — Base-configuration Inn. Verdict: 97.1% is a floor from stale models;
current code gives 99.4%; fit-to-fit spread is the dominant uncertainty.**

| models | flags | regions (n = 180,394, 199 blocks) | picked 65 (54 blocks) |
|---|---|---|---|
| `runs/Inn_DeepLearning/models` (2026-09-06) | off | 97.1% [96.2, 97.9] — water 94.3%, land 99.8% | 93.1% [86.0, 98.6] — water 25/29, land 36/36 |
| same | all three on | 99.92% [99.87, 99.95] | 100% |
| fresh `--fit`, current code, seed 42 (`runs/Inn_audit_refit`) | off | **99.4% [99.1, 99.7]** — water 99.0%, land 99.9% | **96.6% [91.4, 100]** — water 27/29, land 36/36 |
| same | all three on | 99.89% [99.84, 99.94] | 100% |

The 2026-09-06 models are the ones every published Inn figure was computed
with, and current code does not reproduce them: their recorded
`phase2_best_val_f1` is 0.954, the fresh fit's is 0.991, and the two base
outputs agree on only 95.9% of points. The fit is seeded (`WcnConfig` seed 42),
so this is code drift between 6 and 21 September, not seed noise
(a second same-seed fit, `runs/Inn_audit_refit2`, gives 99.39% [99.1, 99.6] and 96.6% — within 0.02 points of the first, though only 99.1% of labels are identical. §13 traced that to the v6 autolabel CNN, which `fit()` does not seed: with torch seeded before the fit, two same-seed fits are bitwise identical). Consequences:
- The flag ladder (97.4 → 98.7 → 99.3 → 99.9) was measured on models that the
  committed code no longer produces. With current models the three flags are
  worth **0.5 points** on the regions (99.4 → 99.9), not 2.8. Most of what the
  flags "fixed" was a weaker model.
- Abstract number: **base configuration, current code: 99.4% [99.1, 99.7]
  agreement with hand-drawn regions; 96.6% [91.4, 100] on 65 randomly picked
  points.** Both are development-era label sets; say so.
- No reach of Inn exists that the flags were not tuned on, so no flags-on
  number is reportable as a test result.
- A single z rule (`z < 380.77`) scores 96.0% [92.6, 98.3] on the regions.
  The regions are channel and bank interiors and barely contain the
  land-below-water-level case, so they cannot show the pipeline beating
  elevation; the stale-model base run did not beat it significantly at all.

**Q4 — The "unused" survey CSVs. Verdict: used in June; §8.5 and the memory
note were wrong; result too small to headline.** 39/46 overall; water transects
35/42 (Wilson [0.69, 0.92]) on 5 transects in a 39 × 22 m patch, all 7 misses
at the shallow end of 3 of them (bed heights 259.58–259.97 m); land 4/4
(Wilson [0.51, 1.00]); 0/8 underwater targets inside the cloud. Effective n is
five transects. *Downgraded* from "hard, small n" to qualitative support.

**Also found — the Pielach headline F1.** 0.931 excludes our 1,203 uncertain
points (`validate_against_reference.py:179-204`). With abstention counted as
a miss: **F1 0.911, precision 0.923, recall 0.899, n = 26,645, block interval
[0.842, 0.953]**. The matches cover only 28 ten-metre blocks. *Downgraded*
0.931 → 0.911; it remains the only third-party-referenced number.

**Q5 — The margin under-call. Verdict: one threshold explains it; it is the
0.5 probability guard.** Done from `tables/per_point_matches.csv` joined to
`pointclouds/labeled_pointcloud_{final,v10}.csv`; no download was needed.
Of 1,803 reference-water points we did not call water: 1,016 land, 778
uncertain, 9 canopy.

| | n | median z | median refl. | median `deep_proba` | median `z_above_surface` | outside footprint | above surface + 0.3 m | `deep_proba` ≤ 0.5 |
|---|---|---|---|---|---|---|---|---|
| true positives | 16,034 | 259.90 | −25.0 dB | 0.998 | −0.36 | 6.6% | 0.0% | 5.1% |
| missed, called land | 1,016 | 260.16 | −14.5 dB | 0.306 | −0.11 | 14.6% | 0.8% | **100%** |
| missed, called uncertain | 778 | 260.02 | −20.8 dB | 0.511 | −0.25 | 9.6% | 0.0% | 46.0% |

Geometry is not the cause: 85% of the land-called misses are inside the
footprint and 99% are under the surface margin. They are shallow, bright
(land-like reflectance) returns that the waveform ensemble scores below 0.5,
and the merge rule lets the ensemble veto geometry
(`src/lidarwater/_stages/surface.py:50-54`, `222-250`). `deep_proba ≤ 0.65`
covers 95.4% of all misses and 10.4% of true positives.
It is not a free fix. Among matched points geometry already accepts, lowering
the guard to 0.4 / 0.3 / 0.2 recovers 854 / 1,140 / 1,243 reference-water
points and converts 224 / 489 / 681 reference-land points to water; F1 moves
0.911 → 0.931 / 0.932 / 0.931. Choosing the guard on these matches would be
fitting to the only independent reference. And the reference at the margin is
itself a processed product (OWP + SVB points, classes made by an undocumented
labelling step, related_work M2): bright returns at the waterline may be wet gravel that
the reference over-calls. Not adjudicable without field truth.

**Ledger summary.**
- *Withdrawn:* 99.9% vs 208k; 192k/208k/83% counts; the flag ladder as a
  result; "+0.25 dB reflectance gets 97.2%" as a site property.
- *Downgraded:* Pielach F1 0.931 → 0.911 [0.84, 0.95]; elevation leakage
  97.68% (run not on disk; z rule matches the pipeline on regions);
  reflectance-rank transfer 0.958 and 0.958 → 0.745 (the 65's bright land sample); AUC 0.902;
  survey points; every `cross_site_transfer.md` number (no committed script).
- *Confirmed:* surface bootstrap 97.2% on the 65 and 96.2% on regions;
  residual base-config error is mostly abstention; margin under-call is real
  and systematic; site-profile measurements (water level, energy gate 0.294).
- *Not checked then, checked 2026-11-16 (§16):* failure modes 1–3 magnitudes, canopy metrics. (Per-feature
  shift tables and every transfer number: re-measured in §12.)

---

## 12. Transfer re-measurement (2026-11-11)

Script: `src/diagnostics/measure_transfer.py` (one command, seed 0, XGBoost
with fixed hyperparameters; two consecutive runs identical). Output:
`runs/transfer/transfer_results.json`. Labels: Mandlburger matches on Pielach
(26,645 points, 28 blocks; join exact, max distance < 1e-9 m), hand-drawn
regions on Inn (180,394 points, 199 blocks). Intervals: 95% bootstrap over
10 m blocks, 2,000 draws; differences are paired. Full tables:
`context/cross_site_transfer.md`. Branch `transfer-remeasure`.

**Q1 — within-site, waveform only.** Pielach 0.890 [0.806, 0.946] (scalars),
0.888 (grid); Inn 0.993 [0.990, 0.995], 0.999. Works on both, but Pielach is
0.89 on the independent reference, not 0.989. Random-point folds inflate
Pielach to 0.944; 10 m and 20 m blocks agree (0.890 / 0.893).

**Q2 — waveform transfer.** Pielach→Inn: 0.567 raw, 0.430 site-rank, 0.647
grid — chance. Inn→Pielach: 0.702 [0.602, 0.773] raw, 0.725 site-rank, 0.638
grid — above chance, 0.17–0.26 below within-site (paired intervals exclude 0),
balanced accuracy 0.52–0.57. Site-rank encoding and dropping the four export
features help in neither direction.

**Q3 — reflectance rank.** Pielach→Inn 0.601 [0.486, 0.740] on the regions
against 0.970 on the 65. Not a transferable signal. Waveform features do not
hurt it on the regions when the 7 are added (−0.032 [−0.131, 0.084]); all 11
cost 0.107 [0.042, 0.187]; in the other direction they help.

**Q4 — format or physics.** Both surveys re-exported through one echo-window
function, then time axis matched (Inn echo 69 samples wide, Pielach 3), then
range gate matched. Scalar transfer never recovers (Pielach→Inn 0.567 → 0.534
→ 0.559 → 0.477). The gap/cluster shifts do not realign, they vanish. The raw
grid recovers partly and only when the time axis is matched (0.647 → 0.727,
0.638 → 0.797), which is a pulse/sampling difference, not an export one.
**The format explanation is not supported.**

**Q5 — shift table.** The four features die or reverse on honest labels too
(−0.80/−0.60/−0.30/−0.30 → +0.05/+0.17/+0.07/+0.07). Only `peak_amp_ratio`
agrees cleanly across sites.

**Verdict on thesis A: holds in a weaker form.** Strongest honest wording:

> Between these two surveys, a waveform-only water classifier fitted on one
> does not work on the other. Pielach→Inn is at chance (AUC 0.43–0.65 against
> 0.99 within Inn); Inn→Pielach keeps a weak ranking signal (0.63–0.73
> against 0.89 within Pielach) with no usable decision threshold. Neither
> site-rank normalisation, nor removing the features that differ most, nor
> re-exporting both surveys in a common echo-window format restores it.
> Reflectance rank does not transfer either. Per-site fitting is therefore
> required for these data. The cause is not identified: the recordings differ
> in waveform recording mode, in echo width and range gate, and in the rivers themselves, and
> two surveys cannot separate these.

What must go: "because the strongest features encode the export format",
"reflectance rank is the one signal that transfers", "adding waveform
features degrades it", "chance in both directions". What is left is a
two-survey negative result without a mechanism, which is thin for a lead
thesis; B or C would have to carry more of the paper, and both were also
downgraded in §11. That choice is the author's.

---

## 13. Model ablation (2026-11-12)

Source for every number: `python src/diagnostics/ablate_models.py`, which
writes `runs/ablation/ablation_results.json` and `ablation_tables.txt`
(code at commit 9780156 plus the script; no pipeline code changed,
`pytest -m golden` 6 passed). Labels and scoring as in §11–12: water
(classes 1, 3) against everything else, abstention is a miss, 95% intervals
from 2,000 resamples of 10 m blocks, differences paired on the same draws.
All three optional flags off.

**Fits.** Each is one from-scratch `WaterPipeline.fit()`; every arm of a fit
shares its bootstrap labels and trained models and differs only in what
reaches the geometry stage.
- Inn: `derive_site_config` (surface bootstrap, 12 scalars), seed 42 twice,
  seed 43 once.
- Pielach "shipped": `PipelineConfig()` (z-band bootstrap, 11 scalars),
  seed 42 twice, seed 43 once.
- Pielach "pretrained": the weights in `models/` through `classify()` — not a
  fit, a yardstick for the published figure. Arms 3b and 8 are missing there
  because the shipped `v6_deep.pt` has pre-library layer names and does not
  load.
- Pielach "derived": `derive_site_config` on Pielach, seed 42 once (see the
  last finding below).

**Arms.** 1–6 as asked. Added, with the reason:
- 3b logistic regression on the same scalars and the WCN's training labels,
  into geometry — is any non-linear model needed?
- 7a/b/c the model probabilities thresholded at 0.5 with no geometry — what
  does geometry add to a model?
- 8 the WCN's own training labels (the v6-anchored geometry pass) — does the
  WCN improve on its teacher?

Arm 4 design: bootstrap labels go to geometry as hard probabilities, water
(1, 1), land (0, 0), unlabelled points as a disagreeing pair (XGBoost 1,
deep 0). The stage reads a disagreeing pair as "uncertain" and never uses it
as an anchor for footprint, surface or bed, so unlabelled points stay
undecided unless geometry claims them. Elevation rule: `z < level + m` with
`level` the site profile's densest 0.1 m z-bin and m = 0.05 m, the top edge
of that bin (nothing tuned); m = 0.00, 0.10, 0.30 are in the output to show
sensitivity. Reflectance: Otsu over all points. The canopy stage is not
rerun per arm; its merge only relabels land and uncertain points.

### Arms by site (seed 42; balanced accuracy / F1 [95%])

| Arm | Inn regions, n = 180,394, 199 blocks | Pielach from scratch, n = 26,645, 28 blocks | Pielach pretrained |
|---|---|---|---|
| 1 full pipeline | 0.9938 [0.9907, 0.9964] / 0.9943 [0.9915, 0.9967] | 0.850 [0.783, 0.902] / 0.862 [0.774, 0.909] | 0.868 [0.783, 0.930] / 0.906 [0.835, 0.950] |
| 2 WCN only → geometry | 0.9943 [0.9916, 0.9967] / 0.9944 | 0.830 [0.770, 0.878] / 0.832 [0.753, 0.877] | 0.869 / 0.902 [0.826, 0.946] |
| 3 XGBoost only → geometry | 0.9891 [0.9856, 0.9922] / 0.9897 | 0.864 [0.791, 0.921] / 0.889 [0.806, 0.931] | 0.872 / 0.912 [0.846, 0.953] |
| 3b logistic → geometry | 0.792 [0.775, 0.807] / 0.755 | 0.840 [0.778, 0.899] / 0.854 [0.783, 0.907] | — |
| 4 bootstrap → geometry | 0.9932 [0.9900, 0.9962] / 0.9935 | 0.764 [0.713, 0.806] / 0.731 [0.656, 0.776] | same bootstrap |
| 5 bootstrap labels | 0.962 [0.947, 0.976] / 0.987 [0.979, 0.993] | 0.721 [0.684, 0.751] / 0.634 [0.564, 0.676] | same bootstrap |
| 6a elevation, m = 0.05 | 0.950 [0.913, 0.976] / 0.984 [0.974, 0.993] | 0.853 [0.741, 0.942] / 0.928 [0.868, 0.968] | same rule |
| 6b reflectance Otsu | 0.459 [0.387, 0.548] / 0.518 | 0.731 [0.649, 0.798] / 0.741 [0.643, 0.809] | same rule |
| 7a WCN+XGB agree, no geometry | 0.9912 / 0.9931 | 0.828 / 0.829 | 0.860 / 0.888 |
| 7b WCN ≥ 0.5, no geometry | 0.9945 [0.9933, 0.9957] / 0.9973 | 0.832 / 0.835 | 0.871 / 0.902 |
| 7c XGBoost ≥ 0.5, no geometry | 0.983 / 0.9908 | 0.848 / 0.874 | 0.848 / 0.890 |
| 8 WCN training labels | 0.9922 / 0.9922 | 0.811 / 0.802 | — |

Seed 43, arm 1/2/3 F1: Inn 0.9947 / 0.9949 / 0.9911; Pielach 0.880 / 0.842 /
0.894. Elevation margins 0.00 / 0.10 / 0.30 m, F1: Inn 0.986 / 0.984 / 0.978;
Pielach 0.927 / 0.921 / 0.896.

On the 65 picked Inn points (n = 65, secondary; their land sample is
unusually bright, §3): arms 1, 2 and 4 all 0.966 [0.912, 1.0] balanced
accuracy, arm 3 0.931 [0.859, 0.985], arm 5 0.972, elevation 0.736
[0.641, 0.840], 7b 1.0. Nothing there contradicts the regions; n is too
small to separate arms 1–5.

### Paired differences against arm 1 (arm minus arm 1; seed 42, seed 43 in brackets where it matters)

| Arm | Inn Δ balanced accuracy | Inn Δ F1 | Pielach scratch Δ balanced accuracy | Pielach scratch Δ F1 |
|---|---|---|---|---|
| 2 WCN only | +0.0006 [−0.0002, 0.0019] | +0.0001 [−0.0002, 0.0006] | −0.020 [−0.027, −0.012] | −0.030 [−0.038, −0.018] |
| 3 XGBoost only | −0.0047 [−0.0060, −0.0034] (s43 −0.0037 [−0.0047, −0.0027]) | −0.0046 [−0.0060, −0.0033] | +0.014 [−0.005, 0.035] (s43 +0.006 [−0.007, 0.022]) | +0.026 [0.009, 0.048] (s43 +0.014 [0.004, 0.031]) |
| 3b logistic | −0.202 [−0.217, −0.187] | −0.239 | −0.010 [−0.054, 0.030] | −0.008 [−0.061, 0.048] |
| 4 bootstrap → geometry | −0.0005 [−0.0025, 0.0017] (s43 −0.0009 [−0.0030, 0.0013]) | −0.0008 [−0.0024, 0.0006] | −0.086 [−0.107, −0.059] | −0.131 [−0.161, −0.098] |
| 5 bootstrap | −0.032 [−0.047, −0.017] | −0.0074 [−0.0153, −0.0008] | −0.129 [−0.165, −0.086] | −0.228 [−0.265, −0.186] |
| 6a elevation 0.05 | −0.044 [−0.081, −0.018] | −0.010 [−0.021, −0.002] | +0.004 [−0.068, 0.077] | +0.065 [0.026, 0.123] (s43 +0.048 [0.012, 0.107]) |
| 6b reflectance | −0.534 [−0.607, −0.446] | −0.476 | −0.119 [−0.189, −0.054] | −0.122 [−0.176, −0.054] |
| 7a models, no geometry | −0.0025 [−0.0052, 0.0004] | −0.0012 [−0.0037, 0.0015] | −0.022 [−0.064, 0.017] | −0.034 [−0.083, 0.013] (s43 −0.050 [−0.093, −0.006]) |
| 7b WCN, no geometry | +0.0008 [−0.0018, 0.0035] | +0.0030 [0.0007, 0.0055] | −0.018 [−0.057, 0.020] | −0.027 [−0.074, 0.018] |
| 8 training labels | −0.0016 [−0.0029, 0.0002] | −0.0021 [−0.0030, −0.0012] | −0.039 [−0.053, −0.022] | −0.061 [−0.076, −0.040] |

The key contrast, WCN only minus XGBoost only: Inn +0.0053 [0.0037, 0.0071]
balanced accuracy, +0.0047 [0.0035, 0.0061] F1 (seed 43: +0.0042
[0.0030, 0.0055]); Pielach from scratch −0.035 [−0.054, −0.014] balanced
accuracy, −0.056 [−0.075, −0.040] F1 (seed 43: −0.052 [−0.067, −0.042] F1);
Pielach pretrained −0.003 [−0.021, 0.009] / −0.010 [−0.029, −0.0004].
Pretrained Pielach against arm 1: XGBoost only +0.006 F1 [−0.004, 0.023],
elevation +0.021 F1 [−0.004, 0.064], arm 4 −0.175, arm 5 −0.272.

### Noise floor

- **Same seed: zero.** Two seed-42 fits are bitwise identical in every saved
  array on both sites (labels and all probabilities; agreement 1.0, every
  delta 0.0). The script seeds torch and numpy before `fit()`; the pipeline
  itself seeds only the WCN stage, not the v6 autolabel CNN. That, not the
  GPU, is the likely source of the 99.1% same-seed agreement found on
  2026-11-11 (§11); not tested by removing the seeding.
- **Other seed (42 minus 43)** is therefore the noise floor:

| Arm | Inn Δ balanced accuracy | Inn Δ F1 | Inn cloud agreement | Pielach Δ balanced accuracy | Pielach Δ F1 | Pielach cloud agreement |
|---|---|---|---|---|---|---|
| 1 full | −0.0004 [−0.0007, −0.0002] | −0.0004 | 0.9941 | −0.012 [−0.024, 0.001] | −0.018 [−0.031, −0.003] | 0.9927 |
| 2 WCN only | −0.0004 [−0.0009, 0.0002] | −0.0005 | 0.9917 | −0.007 [−0.015, 0.003] | −0.010 [−0.020, 0.002] | 0.9897 |
| 3 XGBoost only | −0.0014 [−0.0023, −0.0008] | −0.0015 | 0.9928 | −0.004 [−0.008, 0.001] | −0.006 [−0.010, −0.001] | 0.9952 |

One pair of seeds per site, so this is an order of magnitude, not a
distribution: about 0.001 on Inn, about 0.01–0.02 on Pielach.

### Verdict

**The deep model helps on one site only, by half a point, and is not
necessary on either.**

- *Inn:* WCN only beats XGBoost only by +0.005 balanced accuracy, interval
  clear of zero under both seeds and 3–4 times the seed spread. So by the
  criterion set for this ablation the deep model wins on Inn. But arm 4, with
  **no learned model at all**, is indistinguishable from the full pipeline
  (−0.0005 [−0.0025, 0.0017]; seed spread 0.0004). The WCN also does not beat
  its own training labels on balanced accuracy (+0.0016 [−0.0002, 0.0029];
  F1 +0.0021 [0.0012, 0.0030]). What the WCN beats on Inn is XGBoost, not
  the absence of a model.
- *Pielach:* fitted from scratch, the WCN is the weaker head: WCN only is
  0.056 F1 below XGBoost only (interval excludes zero under both seeds, three
  times the seed spread), and XGBoost only is at or above the full pipeline
  (+0.026 F1 [0.009, 0.048]; +0.014 [0.004, 0.031]). With the pretrained
  weights the two heads are level (−0.010 F1). On no Pielach fit does the WCN
  beat XGBoost.
- Read as the task's three forms: this is "helps on one site only" by the
  letter and "isn't necessary" in substance. The supportable claim is
  label-free classification; the model choice is secondary, and on these two
  surveys XGBoost on the scalars is the safer default.

**Geometry or model?** It depends on the site, and neither answer flatters
the model.
- *Inn — the bootstrap does most of the work.* The elevation-free surface
  bootstrap alone is already 0.962 / 0.987 (arm 5). Geometry adds +0.031
  balanced accuracy [0.017, 0.046] and gets to the full pipeline's score
  (arm 4). A model without geometry gets there too (7b, 0.9945). Either
  suffices on top of the bootstrap; stacking both adds nothing measurable
  (arm 1 minus 7a: +0.0025 [−0.0004, 0.0052]).
- *Pielach — the model does the work.* The z-band bootstrap labels less than
  half the reference water (arm 5 water recall 0.47, F1 0.634). Geometry on
  top adds +0.097 F1 [0.062, 0.131] but stops at 0.731 (arm 4). The learned
  model takes it to 0.86–0.89; geometry after the model adds at most
  +0.034 F1 [−0.013, 0.083], not distinguishable from zero under seed 42.
  A model is needed here, a deep one is not: logistic regression into
  geometry is level with the full pipeline (−0.008 F1 [−0.062, 0.048]).
- Logistic regression fails on Inn (0.792), so a linear model is not a
  general substitute; XGBoost is.

**Three things the ablation turned up that a reviewer will find too.**
1. *On Pielach a plain elevation rule matches or beats the pipeline.*
   `z < 260.29 + 0.05` scores F1 0.928 [0.868, 0.968] against 0.862 from
   scratch (+0.065 [0.026, 0.123]) and 0.906 pretrained (+0.021
   [−0.004, 0.064]); balanced accuracy is level in both cases. The rule is
   untuned, and the 0.00 and 0.10 m margins give 0.927 and 0.921. Its recall
   is 0.98 at land recall 0.72; the pipeline trades the other way (0.79 /
   0.91). This is consistent with CLAUDE.md's "the WCN learns to reproduce an
   elevation rule" — on Pielach the rule it is taught is no worse than the
   model. On Inn the rule loses clearly (−0.044 balanced accuracy
   [−0.081, −0.018]), though it still reaches 0.950.
2. *A from-scratch library fit of Pielach does not reproduce the published
   figure.* 0.862 (seed 42) and 0.880 (seed 43) against 0.906 [0.835, 0.950]
   for the shipped weights run through the library (the documented 0.911 came
   from the shipped point cloud; the 0.005 gap was not chased). The shipped
   weights were trained by the legacy scripts, not by `fit()`. Two seeds
   cannot say whether 0.906 is inside the seed distribution.
3. *The label-free configuration fails on Pielach.* `derive_site_config`
   switches Pielach to the surface bootstrap and adds reflectance; fitted
   that way the full pipeline scores 0.603 [0.548, 0.681] / F1 0.415
   [0.278, 0.586], the bootstrap alone 0.552 / 0.290. The cause was not
   investigated (46% of the cloud stands more than 3 m above ground, so the
   top surface of most cells is canopy — a hypothesis, not a measurement).
   Consequence: Pielach is classified without *reference* labels, but with
   z-bands verified by eye in CloudCompare, so "no human labels" holds on Inn
   and only in the weaker sense "no per-point labels" on Pielach.

**For §2:** no thesis there rests on the deep model, and none should. For
B, what the two sites support is: a bootstrap rule plus a small learned model
(Pielach) or plus geometry (Inn) classifies water within a survey without
per-point labels, and which bootstrap works is site-specific. B's "F1 0.911"
needs the elevation rule's 0.928 next to it. For C, finding 1 is direct
support on Pielach: the model does not beat the elevation rule it was taught.

---

## 14. Unified bootstrap (2026-11-14)

Source for every number: `python src/diagnostics/diagnose_bootstrap.py`
(diagnosis, development signals, sweeps, `cell_maps.png`), `--fit` (four
fits, placement signals, Inn regions) and `--score` (Mandlburger, paired
contrasts). Outputs: `runs/unified_bootstrap/{diagnosis,fit_signals,evaluation}.{txt,json}`.
Scoring as in §11–13: abstention is a miss, 95% intervals from 2,000
resamples of 10 m blocks, differences paired on the same draws, all three
optional flags off. Branch `unified-bootstrap`.

### Diagnosis: why `method="surface"` collapses on Pielach

The canopy hypothesis holds, and there is a second cause on top of it.

- *The top of a cell is not the surface.* Of Pielach's 319 populated 3 m
  cells, 158 (49.5%) have their top surface ≥ 3 m above the water level
  (260.29 m), 76 (23.8%) in between, and only 85 (26.6%) at the level. Only
  82 cells are coherent, 29 of them at the level. On Inn 79% of tops are at
  the water level and 1,531 cells are coherent.
- *Canopy is as dark as water.* Point reflectance p10/50/90 by eye-checked
  band: canopy −27.1/−23.1/−17.4 dB, transition −26.5/−18.2/−11.8, water
  band −29.4/−24.6/−17.2. Otsu lands at −16.93 dB and the dark coherent
  cells are 8 canopy, 2 intermediate, 17 at the level. Reflectance cannot
  tell a crown from the river; only the vertical structure can.
- *The whole column gets the cell's label.* A crown over water makes its
  riverbed "water" only if the crown is dark and coherent; water under a
  bright or rough crown becomes land.
- Result: water share 7.0%; 15.2% of the eye-checked water band labelled
  water; 3.6% of the canopy band labelled water; 47.9% of water labels more
  than 0.3 m above the water level (p99 +12.5 m).

Cues tried and rejected: fraction of returns below the sheet (absent on much
of Inn's water, present on vegetated land); Kittler minimum-error threshold
in place of Otsu (−15.4 … −19.4 dB across cell sizes); the cloud-wide z-mode
as the layer (falls to the riverbed on Inn, recall 0.67).

### Design: `BootstrapConfig(method="sheet")`

Same idea as `"surface"` — coherent sheet, split by the reflectance of the
surface layer — with two changes, both forced by the diagnosis:

1. *Highest dense layer instead of top.* Per cell, histogram z in 0.10 m
   bins (`sheet_bin_m`, the bin the site profile already uses for the water
   level); the ceiling is the top edge of the highest bin holding at least
   `dense_layer_ratio` = 0.5 of the cell's fullest bin. The sheet is the 97th
   percentile of points at or below the ceiling. Crowns spread their returns
   over metres; water and ground stack theirs into one bin.
2. *Labels relative to the sheet, not per column.* In a dark coherent cell:
   z ≤ sheet + `coherence_max_m` is water, above is land (a crown over the
   river). In any other populated cell: the sheet layer and everything above
   it is land; returns beneath it stay unlabelled, because under a bright or
   broken sheet they may be bed, or water under trees.

No elevation band and no hand-checked threshold enters. Every other
parameter keeps its `"surface"` value (cell 3 m, top percentile 0.97,
surface layer 0.15 m, coherence 0.15 m over a 7-cell median filter, ≥ 5
points per cell). **Frozen in commit `8c06eb3` before any Mandlburger
scoring**; the later refactor of `autolabel.py` gives bit-identical labels
on both clouds. `derive_site_config` now selects it; `PipelineConfig()` and
`pytest -m golden` are unchanged.

### Development signals (no Mandlburger)

Both sites were development sites: Pielach's eye-checked z-bands and Inn's
hand-drawn regions steered the design, so nothing in this subsection is a
test result. One secondary proxy also used during development and disclosed
here: agreement of a cheap teacher run (v6 fit + first geometry pass) with
the shipped z-band pipeline's water mask (0.980, IoU 0.898).

| signal | surface | sheet |
|---|---|---|
| Pielach bootstrap: water band labelled water | 0.152 | 0.598 |
| Pielach bootstrap: canopy band labelled water | 0.036 | 0.0004 |
| Pielach bootstrap: water labels > level + 0.3 m | 47.9% | 3.0% |
| Pielach full pipeline: water band called water | — | 0.909 / 0.913 (z-band config 0.848 / 0.867) |
| Inn bootstrap, regions: balanced accuracy / F1 | 0.962 / 0.987 | 0.976 / 0.991 |

Sensitivity on Inn regions (bootstrap balanced accuracy, one parameter at a
time): `dense_layer_ratio` 0.3/0.4/**0.5**/0.6/0.7/1.0 → 0.970/0.975/0.976/
0.967/0.936/0.819; cell 2/4 m → 0.959/0.970; coherence 0.10/0.25 m →
0.980/0.961; filter 5/9 → 0.964/0.977; bin 0.05/0.20 m → 0.976/0.979. The
ratio is the fragile one: ≤ 0.4 lets canopy into Pielach's water labels and
≥ 0.7 loses Inn, so 0.5 sits in a window roughly 0.45–0.6 wide established
on two sites only.

### One-shot result on the Mandlburger matches (n = 26,645, 28 blocks)

Scored once, after the freeze; nothing was changed afterwards. "Unified" is
`derive_site_config` with the sheet bootstrap; "z-band" is `PipelineConfig()`
(§13 "shipped"); both from scratch, same seeds.

| Pielach | seed 42 | seed 43 |
|---|---|---|
| unified, full pipeline F1 | **0.903 [0.821, 0.946]** | **0.906 [0.825, 0.949]** |
| z-band config, full pipeline F1 | 0.862 [0.774, 0.909] | 0.880 [0.791, 0.927] |
| unified − z-band, paired | +0.041 [0.024, 0.059] | +0.026 [0.019, 0.040] |
| elevation rule `z < level + 0.05 m` F1 | 0.928 [0.868, 0.968] | same |
| unified − elevation rule, paired | −0.025 [−0.074, 0.008] | −0.021 [−0.071, 0.012] |
| same, balanced accuracy | +0.025 [−0.046, 0.091] | +0.029 [−0.043, 0.094] |
| unified, balanced accuracy | 0.879 [0.808, 0.934] | 0.882 |
| unified water / land recall, abstained | 0.868 / 0.890, 4.3% | 0.874 / 0.890, 4.5% |

Bootstrap labels alone (seed-independent): sheet F1 0.755 [0.604, 0.846],
z-bands 0.634 [0.564, 0.676], surface 0.290 (§13); sheet − z-bands +0.121
[0.016, 0.196]. Bootstrap → geometry: 0.808 against 0.731, +0.077 [−0.013,
0.139]. Seed spread of the unified full pipeline: 0.0035 F1 (z-band config:
0.018).

### Inn before / after (regions, n = 180,394, 199 blocks)

| Inn | surface (before) | sheet (after) | paired difference |
|---|---|---|---|
| bootstrap alone, balanced accuracy | 0.9619 | 0.9755 | +0.014 [−0.000, 0.029] |
| bootstrap alone, F1 | 0.9869 | 0.9912 | +0.004 [−0.001, 0.010] |
| bootstrap → geometry, F1 | 0.9935 | 0.9932 | −0.0004 [−0.002, 0.001] |
| full pipeline F1, seed 42 | 0.9943 | 0.9943 | −0.0000 [−0.001, 0.001] |
| full pipeline F1, seed 43 | 0.9947 | 0.9948 | +0.0001 [−0.0004, 0.0005] |

Seed spread 0.0005. On the 65 picked points the full pipeline is identical
(F1 0.964 both); the bootstrap alone goes 0.967 → 1.000. Bootstrap →
geometry abstains more with the sheet labels (12.5% against 1.9%) because
sub-sheet returns are unlabelled; the trained models remove that (1.1%).

### Verdict: works on both sites, with limits

One configuration, per-site values only from `derive_site_config`, now fits
both sites: Pielach above the z-band configuration under both seeds with
intervals clear of zero and of the seed spread, Inn unchanged to within its
noise floor. What this does **not** show:

- *It does not beat elevation on Pielach.* The point estimate is 0.02 F1
  below `z < level + 0.05 m`; the interval includes zero, and on balanced
  accuracy the sign reverses. With 28 blocks the two are not separable.
  The claim is "matches an elevation rule without being given one", no more.
- *The gain over the z-band config is not the bootstrap alone.* The derived
  config also adds `reflectance_dB` to the WCN scalars and widens
  `fallback_tol_m` to 1.0. The bootstrap-only contrast (+0.121) isolates the
  labels; the full-pipeline +0.03–0.04 is the configuration as a whole.
- *Two sites, both used for design.* The Mandlburger number is the only
  figure here not seen during development, and it was taken once.
- *Residual label noise.* About 3% of Pielach's bootstrap water labels sit
  more than 0.3 m above the level (p99 +2.8 m, some six dark coherent
  terrace cells); geometry reduces it to 0.7%.
- *Not elevation-free end to end.* The canopy stage still bootstraps from
  z-bands (shifted by the derivation), and `CleanupConfig.surface_prior`
  still reads top-surface labels; neither was touched or re-measured with
  flags on.

---

## 15. Inn no-look test (2026-11-16)

Protocol: `context/inn_testset_protocol.md`, commit **`fe03abc`**, written
before any fit. Script: `src/diagnostics/evaluate_inn_testset.py`, commit
`0f23f9f`, frozen before the fits and exercised only on random labels.
Two workers (`--worker inn_unified_seed{42,43}_rep0`), then one scoring run;
nothing was changed or re-scored afterwards. Every number below:
`runs/inn_testset/testset_tables.txt` / `testset_results.json`.
`pytest -m golden` 6 passed. Branch `inn-testset`.

**Labels.** `data/Inn_DeepLearning_Labels_nolook/`, drawn by the author
without looking at pipeline output: 175,650 unique points (129,980 water,
45,670 land), all matching cloud points exactly, no point with two labels.
The region files carry pipeline-output columns (they were cut from an output
cloud), so "no-look" rests on the author's statement.

**Configuration.** `derive_site_config` (sheet bootstrap, 12 scalars), fresh
feature cache, from-scratch fit, seeds 42 and 43; water level 380.76 m.
Primary = all three flags off. Secondary = all three on, by `classify()` with
the same models. `classify()` with flags off reproduces the fit's labels
exactly (agreement 1.000000, both seeds); the seeds agree on 99.75% of the
cloud's water mask.

**Scoring.** Strict: a point is correct only if given its true class;
uncertain (and bootstrap-unlabelled) is wrong whatever the truth. This is
stricter than §11–14, where abstention on a land point counted as correct;
that older "water-vs-rest" scoring is given for comparison only. 95%
intervals: 2,000 resamples of 10 m blocks; differences paired.

### Stratum tables (strict scoring; seed 42 / seed 43 where they differ)

**A — all no-look points** (n = 175,650, 191 blocks), balanced accuracy

| method | seed 42 | seed 43 |
|---|---|---|
| pipeline, flags off | **0.9856 [0.9817, 0.9891]** (water 0.991, land 0.980, 1.0% abstained) | 0.9848 [0.9808, 0.9883] |
| pipeline, flags on | 0.9971 [0.9957, 0.9984] | 0.9964 [0.9947, 0.9979] |
| bootstrap alone | 0.6952 [0.6635, 0.7411] (25,695 unlabelled) | same |
| elevation `z < level + 0.05` | 0.9517 [0.9139, 0.9785] | same |
| reflectance `< +0.25 dB` | 0.6931 [0.6372, 0.7742] | same |
| pipeline off − elevation | +0.034 [0.007, 0.070] | +0.033 [0.006, 0.070] |
| pipeline on − elevation | +0.045 [0.018, 0.083] | +0.045 [0.017, 0.083] |

Water-vs-rest scoring: pipeline off 0.9947 [0.9917, 0.9971] / 0.9952,
bootstrap 0.9763 [0.9587, 0.9911], pipeline off − elevation +0.043
[0.016, 0.079].

**B — new only** (n = 10,826: 7,563 water, 3,263 land; 59 blocks)

| method | seed 42 | seed 43 |
|---|---|---|
| pipeline, flags off | 0.971 [0.953, 0.986] (water 0.975, land 0.967, 2.2% abstained) | 0.971 [0.955, 0.986] |
| pipeline, flags on | 0.989 [0.982, 0.996] | 0.989 [0.983, 0.995] |
| bootstrap alone | 0.722 [0.651, 0.810] | same |
| elevation | 0.947 [0.876, 0.999] | same |
| reflectance | 0.654 [0.577, 0.754] | same |
| pipeline off − elevation | **+0.024 [−0.032, 0.102]** | +0.024 [−0.032, 0.102] |
| pipeline on − elevation | +0.042 [−0.011, 0.115] | +0.042 [−0.011, 0.115] |

Water-vs-rest: pipeline off 0.988 [0.973, 0.996], − elevation +0.040
[−0.013, 0.112].

**C — Land_below_waterline** (n = 2,249 land, 10 blocks), land recall

| method | seed 42 | seed 43 |
|---|---|---|
| pipeline, flags off | 0.920 [0.879, 0.946] (2,070 right, 94 uncertain, 85 water) | 0.922 [0.873, 0.951] (2,073; 134; 42) |
| pipeline, flags on | 0.997 [0.996, 1.0] | 0.999 [0.997, 1.0] |
| bootstrap alone | 0.374 [0.224, 0.486] (841 land, 1,408 unlabelled, 0 water) | same |
| elevation | 0.000 (0 of 2,249) | same |
| reflectance | 0.410 [0.237, 0.522] | same |
| pipeline off − elevation | +0.920 [0.879, 0.946] | +0.922 [0.873, 0.951] |

**D — Landzunge** (n = 2,121 land, 8 blocks), land recall

| method | both seeds |
|---|---|
| pipeline, flags off / on | 1.000 (2,121 of 2,121) |
| bootstrap alone | 1.000 |
| elevation | 0.040 [0.000, 0.092] (84 of 2,121) |
| reflectance | 0.9995 (2,120) |
| pipeline off − elevation | +0.960 [0.908, 1.000] |

**E — geometry-water** (36 water points, 3 blocks; counts, no interval)

| method | seed 42 | seed 43 |
|---|---|---|
| pipeline, flags off | **3 of 36** (1 uncertain, 32 land) | **2 of 36** (1 uncertain, 33 land) |
| pipeline, flags on | 5 of 36 | 6 of 36 |
| bootstrap alone | 21 of 36 (14 unlabelled) | same |
| elevation | 36 of 36 | same |
| reflectance | 13 of 36 | same |

**Supplementary, not in the task and deciding nothing.** `Wasser4.asc`
(2,120 water points, 13 blocks) was saved four minutes after the task
description and is absent from its file table, so it is outside A–E. Alone
(F): pipeline off 0.982 [0.958, 0.997] / 0.985, on 0.999, elevation and
reflectance 1.000; pipeline off − elevation −0.018 [−0.042, −0.003] /
−0.015 [−0.037, 0.000]. Added to A (A+, n = 177,770): pipeline off 0.9855
[0.9816, 0.9890], unchanged to the fourth decimal.

### The refutation criterion and whether it was met

Stated in advance (protocol §6): the claim "where elevation is wrong by
construction, the pipeline beats the elevation rule" is **refuted** if, under
either seed, pipeline land recall on C does not exceed the elevation rule's
with a paired interval clear of 0. It **holds** only if C and D are both
beaten under both seeds and, as a guard, pipeline − elevation on A has no
interval entirely below 0.

**Not refuted; the criterion for "holds" is met**, primary configuration,
strict scoring, both seeds: C +0.920 [0.879, 0.946] / +0.922; D +0.960
[0.908, 1.000]; guard on A +0.034 [0.007, 0.070] / +0.033.

### What this does and does not show

- **Headline:** Inn, base configuration, seed 42, strict scoring: **98.6%
  balanced accuracy [98.2, 98.9]** on 175,650 no-look points (seed 43:
  98.5%). Under the scoring of §11–14 the same output is 99.5% [99.2, 99.7],
  in line with the 99.4% measured on the old regions; the 0.9-point difference is land the
  pipeline abstains on, which the older scoring counted as right.
- **Where elevation is wrong, the pipeline is right.** Land 1.6 m below the
  water level: 92% recognised with flags off, 99.7–99.9% with flags on, 0% by
  elevation. The gravel spit at water level: 100% against 4%.
- **The win on C is the learned stages, not the bootstrap or reflectance.**
  The bootstrap labels 37% of C as land and leaves the rest unlabelled; a
  reflectance cut gets 41%. D is different: every method except elevation
  gets it (reflectance alone 99.95%), so D shows elevation failing more than
  it shows the pipeline succeeding.
- **E goes the other way, and badly.** Of the 36 bright shallow-margin points
  the author believes are under a few cm of water, the pipeline calls 2–3
  water and 32–33 land; elevation gets all 36, the bootstrap 21. It has the
  same shape as the Pielach margin under-call of §11 Q5 (bright shallow
  returns called land). Diagnosed afterwards (§16): mostly not the same
  `deep_proba` guard. 36 points in 3 blocks: a direction, not a rate. "Beats elevation where elevation fails" must be
  stated together with "loses to it on bright shallow water at the bank".
- **On the only untouched points the pipeline is not separable from
  elevation.** B: +0.024 [−0.032, 0.102]. The significant difference on A
  (+0.034) comes from points in the area of the old development regions.
- **C is new labels on old ground.** All 2,249 points of C lie inside the old
  development regions (no new label contradicts an old one, so they were
  already land there), and those regions steered the sheet bootstrap and the flags. C is not an
  independent area; only its labels were drawn blind. Elevation scores 0
  there by construction, so "beats elevation" on C is equivalent to "land
  recall well above 0"; the informative number is the 92%, not the
  difference.
- **Few blocks.** C has 10 blocks and D has 8; the percentile intervals there
  are rough.
- **Coverage.** 94% of A (164,824 points) is also in the old labels. The
  39,320 points the author could not label (62% within 0.5 m of the water
  level, per the task description) are in no stratum, so every figure here
  leaves out the hardest margin points and is optimistic there. E is the only
  glimpse of that margin, and the pipeline fails it.
- **Flags-on figures remain development-era.** The three flags were tuned on
  the old regions covering the same area; 99.7% on A is not a test result.
  It is reported because the protocol asked for it. Note the flags repair C
  (92% → 99.7%) and do almost nothing for E (3 → 5 of 36).
- **Wasser4** shows the pipeline about 1.5–1.8 points below elevation on
  ordinary water (abstention plus misses); consistent with A's water recall
  of 0.991 against elevation's 0.9998.

---

## 16. Paper freeze (2026-11-16)

Branch `paper-freeze`. No fit, no pipeline or config change, no new score
against either test set.

**One command.** `python scripts/make_paper.py` re-scores the saved outputs
with the original scoring functions, re-measures both site profiles, checks
67 headline numbers of §11, §13–15 and CLAUDE.md against the recorded values
at their printed precision (`paper/tables/headline_checks.md`), and writes
the tables and figures of §4. It exits before writing anything if a saved
output is missing or a number differs. All 67 match; none needed a fit.

**Numbers corrected** (all third-decimal slips unless noted):
- §15 B elevation interval: 0.876–1.000 → 0.876–0.999.
- §14 unified − z-band, seed 43: +0.027 → +0.026.
- §14 and CLAUDE.md, Pielach cells with top at the level: 26.7% → 26.6%.
- §13 logistic − arm 1, F1 interval low: −0.062 → −0.061.
- §13 Pielach arm 1 F1 interval low: 0.775 → 0.774.
- CLAUDE.md energy capture 7.8% → 8.0%; Otsu thresholds −7.10 / −0.46 dB →
  −7.05 / −0.22 dB; site-statistics water share 68.6% → 68.3%; head
  agreement "~39% either way" → 39.8% / 42.5%; Inn noise floor "~35 ADC" →
  27 (10th percentile); first return "~550" → 535.

**Ledger magnitudes** (`python src/diagnostics/verify_ledger.py`): see the
updated rows of §3. Confirmed: 87% energy capture, 48.6% / 0.8% gate pass,
noise shifts, 97.6% saturation, both site profiles, flatness and planarity.
Traced: 79 / 13,481 candidates and the 17.9% invented bed were measured
with the shipped Pielach model run on Inn (site standardisation); the same
setup gives 62 / 13,819 and 17.8% today. With the per-site fit the numbers
are 2,174 / 19,253 and 0.8%.

**Inn E diagnosis** (`python src/diagnostics/diagnose_inn_margin.py`,
`paper/tables/inn_stratum_E_diagnosis.*`; geometry replayed on each fit's
saved probabilities, labels reproduced exactly). Seed 42 / 43:

| branch that decided the point | seed 42 | seed 43 |
|---|---|---|
| outside footprint, both heads say land → land | 27 | 27 |
| inside footprint, under the surface, both heads say land (0.5 guard) → land | 5 | 6 |
| inside footprint, accepted as water | 3 | 2 |
| outside footprint, one head says water → uncertain | 1 | 1 |

All 36 lie under surface + tolerance; 8 are inside the footprint. Medians:
0.19 m below the level, +1.4 dB, 6 peaks, `wcn_proba` 0.008, XGBoost
0.0003. The bootstrap had 21 of them as water and 14 unlabelled.
**Verdict: same symptom as Pielach, mostly not the same guard.** On Pielach
85% of the land-called misses were inside the footprint and vetoed by the
guard (§11 Q5). On Inn 27 of 32 are outside the footprint, so geometry is
never asked and the models alone decide, confidently. Lowering the guard
could recover at most 5–6 of 36. The common cause is upstream: the learned
models call bright, many-peaked shallow returns land although the bootstrap
did not.

**What this adds against the claim.**
- The limit is wider than one threshold: at the bank the footprint does not
  reach, and the models overrule a bootstrap that was mostly right.
- The energy-gate mismatch (57.0% against 48.6%) is a defect in the
  derivation the paper describes; harmless here, not shown elsewhere.
- T1 has no Pielach flags-on entry and no strict Pielach score.


---

## 17. External baselines (2026-12-02)

Protocol: `context/baseline_protocol.md`, commit **`83a2b2f`**, written
before any baseline ran. Script: `src/diagnostics/evaluate_baselines.py`,
commit `c96b166`, frozen before the scoring run and exercised only on random
labels. One scoring run (`runs/baselines/score_run.log`, 24 s, no fit);
nothing changed or re-scored afterwards. Every number below:
`runs/baselines/baseline_results.json` / `baseline_tables.txt`, and
`paper/tables/T5_baselines.md`. `scripts/make_paper.py` now asserts 88
headline numbers, 21 of them from this section, and draws
`paper/figures/fig7_baseline_comparison`.

The script reproduces our own recorded values exactly as a check on the
plumbing (Pielach F1 0.911; Inn A 0.9856 / 0.9848, C 0.920 / 0.922,
D 1.000, E 3 / 2 of 36), so the baseline numbers come from the same
scoring code as §11 and §15.

**What was run.** B1 = the reference dataset's own published water surface
model (`Pielach_20241024_WSM.tif`, record `taz19-r6618`, CC-BY 4.0), water
where `z <= WSM + tol`, no cell means land; tolerances 0.00 m (B1a) and
0.30 m (B1b, primary) fixed in the protocol. B2 = two-component GMM on
standardised elevation and reflectance, water = lower median z (B2a), and
the same labels through our own XGBoost head (B2b). B3 = k-means on the
normalised waveform grid (B3a), plus the DBSCAN noise step (B3b). B2 and B3
are label-free baselines **in the spirit of** C4 and C5, not
reimplementations of them (`context/related_work.md`, "Reimplementation
fidelity", 2026-12-02): B2 is a joint 2-D GMM on elevation and
reflectance, where C4's design splits one 1-D histogram, re-applies an
elevation threshold and trains a maximum-likelihood classifier; B3 clusters
the max-normalised green waveform, where C5 clusters the raw infrared
maximum amplitude, a feature the normalisation removes. Only B3b's DBSCAN
correction step follows C5. C5's authors state their method does not apply
to green-only systems. B1 has no Inn equivalent, as
Inn has no published water surface.

### Results

Pielach, F1 on the 26,645 reference matches, 28 blocks:

| method | F1 | minus our pipeline |
|---|---|---|
| our pipeline (recorded) | 0.911 [0.842, 0.953] | — |
| **B1b** published WSM, tol 0.30 m | **0.909 [0.854, 0.947]** | **-0.002 [-0.023, 0.031]** |
| B1a published WSM, tol 0.00 m | 0.667 [0.596, 0.703] | -0.244 [-0.271, -0.223] |
| B3a / B3b k-means waveform | 0.484 [0.366, 0.568] | -0.427 [-0.542, -0.320] |
| B2a GMM labels | 0.454 [0.318, 0.539] | -0.457 [-0.597, -0.339] |
| B2b GMM labels + our head | 0.443 [0.306, 0.528] | -0.468 [-0.609, -0.350] |

Inn, strict, no-look labels, seed 42 (seed 43 differs only in our own rows):

| method | A all | B new only | C below waterline | D spit | E shallow |
|---|---|---|---|---|---|
| our pipeline | 0.986 [0.982, 0.989] | 0.971 | 0.920 | 1.000 | 3 of 36 |
| B2a GMM labels | 0.942 [0.930, 0.953] | 0.932 | **0.976** | 1.000 | 1 of 36 |
| B2b GMM + our head | 0.939 [0.927, 0.950] | 0.917 | 0.959 | 1.000 | 1 of 36 |
| B3a k-means | 0.450 [0.429, 0.474] | 0.486 | 0.514 | 0.200 | 26 of 36 |
| B3b k-means + DBSCAN | 0.451 [0.427, 0.475] | 0.504 | 0.504 | 0.037 | **30 of 36** |

Paired against our pipeline on A: B2a -0.043 [-0.055, -0.032], B2b -0.047
[-0.058, -0.036], B3a -0.535 [-0.558, -0.510]. On C: B2a **+0.056
[0.035, 0.072]**, B2b +0.038 [0.026, 0.049].

### The protocol's criteria

- **§6 first bullet fired.** B2a beats us on C (+0.056, interval clear of 0)
  and ties us on D (1.000). So **"the sheet bootstrap is what makes those
  cases work" is not supported.** A two-component GMM on elevation and
  reflectance also handles both strata, and does better on the land below
  the water level. What C and D show is that *elevation alone* fails there,
  not that our bootstrap is what fixes it. Restate the claim accordingly.
- **§6 second bullet did not fire.** B2b is far outside our interval on both
  sites (Pielach 0.443 against 0.911; Inn A -0.047 paired). Our head trained
  on GMM labels reproduces the GMM's errors rather than repairing them, so
  the labels, not the head, decide the outcome — consistent with §13.
- **§6 third bullet did not fire.** B1b does not beat us on Pielach; the
  two are indistinguishable (-0.002 [-0.023, 0.031]). We may say the
  pipeline **matches the reference group's own published water surface
  model** there, which is a stronger and fairer statement than matching our
  own elevation rule. Note B1b is given the same 0.30 m headroom our
  geometry stage gets; at 0.00 m the same raster scores 0.667.

### What this adds to the paper

- **The generality claim now has external support, and it is the main
  result.** None of the baselines run here works on both sites (B2 and B3
  are in the spirit of C4 and C5, not their methods; see Limits). B1 exists only on Pielach.
  B2 reaches 0.942 on Inn and collapses to 0.454 on Pielach. B3 fails on
  both. Our one configuration is 0.911 and 0.986.
- **Why B2 collapses on Pielach** (measured 2026-12-02, same script's
  functions): its two components separate bright from dark, not water from
  land, and the sign of the contrast differs between sites. On Pielach the
  component it calls water has median reflectance -15.0 dB against -24.0 dB
  for the other, and 43.1% of its water calls sit above 260.75 m, i.e. on
  the banks and in the canopy; on Inn the water component is the brighter
  one (-4.6 against -9.2 dB) and the split works. This is §12's
  "reflectance rank does not transfer", now visible in a competing method,
  and it is the case the sheet bootstrap was designed for: it splits
  reflectance *within an isolated surface layer*, where the histogram is
  bimodal (§14).
- **A label-free method beats us on the limit we already knew about.** B3b
  recovers 30 of the 36 bright shallow-margin points (B3a 26) where we get
  3 and the elevation rule gets 36. Waveform clustering sees that case; our
  learned heads do not. Concrete direction for future work. **Do not tune
  on it** — both test sets are now used.
- **Honest summary of the comparison:** across both sites our configuration
  is the only one of the methods run here that works everywhere, but on any
  single site a simpler label-free method either matches it (B1b, the
  provider's published surface, on Pielach) or beats it on a specific
  stratum (B2a on Inn C, B3b on Inn E). B2a and B3b are our own baselines
  in the spirit of C4 and C5, not those papers' methods. The paper must say
  this.

### Limits of this comparison

- **B2 and B3 are not C4 and C5** (rewritten 2026-12-02 after reading C5
  and C4's precursor in full; related_work "Reimplementation fidelity").
  The protocol froze them from abstracts, and the full texts show they
  differ in ways that change performance. B2 uses a joint 2-D GMM on
  elevation *and* reflectance with no elevation re-threshold and no
  maximum-likelihood classifier; C4's design splits one histogram
  (elevation or intensity, chosen per site), re-thresholds on elevation,
  and classifies with elevation among the features — so it would lean on
  elevation, and **B2's Pielach collapse must not be attributed to C4.**
  B3 clusters the max-normalised waveform, which removes amplitude, the one
  feature C5 selects, and names clusters by elevation; only its DBSCAN step
  follows C5. **B3's failure must not be attributed to C5**, nor its 30 of
  36 on Inn E credited to it. Describe them as "a GMM on elevation and
  reflectance, in the spirit of C4" and "k-means on the normalised green
  waveform with C5's DBSCAN correction". Not re-run: protocol frozen, both
  test sets used.
- C5's method rests on water absorbing 1064 nm at the surface; its authors
  state it is "not applicable to green-only ALB systems". Even an exact
  reimplementation on green waveforms would be outside its stated scope.
- The objection "you did not run C4" stays open. C4's journal text, which
  includes a land-depression modification, has not been read.
- B1 is only possible where the provider publishes a water surface, which is
  precisely the labelled-input case our method avoids.
- Both evaluation sets had been used once before this comparison; the
  baselines were scored on them once, with no tuning, but they are no longer
  untouched ground for anything that follows.

---

## 18. Citation pass (2026-12-02)

Branch `citations`. No fit, no pipeline or config change, no number
changed, nothing re-scored. Sources and access URLs: `context/related_work.md`
(entries marked "re-checked 2026-12-02", and "Reimplementation fidelity").

**Read in full for the first time:** C5 (Liang et al. 2021), M3
(Mandlburger et al. 2020, the sensor paper), L4 (Ghost-FWL, CVPR 2026
proceedings), Lee 2013 (pseudo-label), and two open papers by C4's authors
— C4a, the 2018 ISPRS Archives precursor, and C4b, the 2019 SLIER paper.
C4's own abstract is now complete. **C4's journal body could not be
opened** (closed access, no repository copy).

**What changed, and why:**
- **§17 wording.** B2 and B3 were described as reimplementations of C4 and
  C5 read as abstracts. Full texts show they are not: C4's design splits a
  single elevation-or-intensity histogram, re-thresholds on elevation and
  trains a maximum-likelihood classifier with elevation among its features;
  B2 is a joint GMM on elevation and reflectance and nothing else. C5
  clusters raw infrared maximum amplitude; B3 clusters the max-normalised
  green waveform, which removes amplitude. §17's "What was run", "What this
  adds", "Honest summary" and "Limits" now say "in the spirit of" and
  forbid attributing B2's or B3's results to C4 or C5. No number moved.
- **Positioning (related_work).** The claim that label-free green-channel
  water/land classification is new does not survive C4a, which did it on
  a 532 nm channel at a river site. Rewritten: what is left is green
  *full waveforms*, labels without a site-wide elevation threshold (a
  design difference, not a shown advantage), one configuration derived per
  survey that works on both surveys where the baselines run here do not,
  and the evaluation.
- **C4 and land below the water level.** C4b states that C4 reports a
  modification "if a land depression is found in the near shore region".
  This is the case of Inn stratum C. Its content is unknown; it is the one
  open citation item that bears on the claims (§9).
- **Shallow-water limit.** The draft's "the surface and bottom echoes
  merge" now has citations read in full: M6 (no SVB surface echo below
  about 25 cm), C5 ("merge effect in very shallow waters"), W4, M3 (pulse
  about 1.5 ns). That this is *why* our heads call Inn E land remains our
  diagnosis (§16), not a cited fact.
- **"SVB export format"** removed from CLAUDE.md, §5's failure table, §8
  and §12, and from `paper/draft.md` §3, replaced by the two documented
  recording modes (M3, M6) and the statement that which mode each survey
  used is inferred from the records.
- **"Reference is OWP+SVB algorithm output"** (§3 ledger row, §8, §9, §11)
  softened: the dataset documents its points as OWP + SVB but its
  classification only as "Pix4Dsurvey (point cloud labelling)" (M2), so
  the reference is a processed product of undocumented method, neither
  pure algorithm output nor field truth.
- **Class 43** described as the dataset uses it, "water column (outlier)",
  in §6, `validation_results/README.md`, the class-name label of
  `validation_results/tables/reference_class_histogram.csv` and the two
  evaluation scripts that write or describe it. Counts unchanged; 43 is
  still scored as water.
- **T5 caption** in `scripts/make_paper.py` no longer says "reimplementations
  of designs read as abstracts only".

**§9 citation box: still unticked**, for C4's body alone.

---

## 19. Elevation-free canopy bootstrap (2026-12-03)

Branch `canopy-elevation-free`. Source for every number:
`python src/diagnostics/diagnose_canopy_bootstrap.py` (Pielach, with the
height sweep) and `--inn` (adds Inn, replayed from the two test-set fits) →
`runs/canopy_elevation_free/diagnosis{,_with_inn}.json` and
`canopy_bootstrap_cross_section.{pdf,png}`. **No test set was opened**: Pielach
is compared with the shipped canopy model's own calls
(`pointclouds/labeled_pointcloud_canopy.csv`), Inn with the z-band refit on
each test-set fit's replayed geometry. No default changed; `pytest -m golden`
6/6, `python scripts/make_paper.py` 88/88.

### Diagnosis: what the z-bands buy (Pielach)

- *Every positive label.* All 125,990 canopy labels come from
  `z > 263.283` (the band holds 126,482 points; 492 are dropped as
  open-sky-low). Without the bands there are **0 positives** and `fit()`
  short-circuits to "no canopy": 142,513 points go back to land (138,316) or
  uncertain (4,197).
- *Under half the negatives.* `z ≤ 260.1` gives 32,769 of 71,376 negatives
  (45.9%); the water-surface (13,950) and open-sky-low (24,657)
  pseudo-negatives are already elevation-free.
- *Purity is circular.* The shipped model calls 99.61% of the canopy band
  canopy and 0% of the clear band, but it was trained on exactly those
  labels; the refit reproduces it bit-for-bit (agreement 1.000, identical
  final labels). Its calls are a consistency reference, not truth. There
  is no canopy ground truth for either site.
- *What the canopy band contains.* 12.4% of it stands ≤ 3 m above the
  water-aware reference (p1 / p5 / p10 = 0.55 / 1.94 / 2.71 m). Those
  points are canopy only because they are high in the valley. The clear
  band is genuinely below the reference (p50 / p90 / p99 = −0.73 / −0.24 /
  −0.10 m).

Candidate seed rules, purity against the shipped calls / share of the
canopy band covered: height > 1.2 m 0.997 / 0.978; > 1.5 m 1.000 / 0.969;
> 2 m 1.000 / 0.947; **> 3 m 1.000 / 0.876**; > 4 m 1.000 / 0.777. Adding
"multi-echo pulse" (the prompt's suggestion) keeps purity at 1.000 but
halves coverage (> 3 m: 0.427), so it was dropped: most crown returns on
Pielach are single echoes (median `n_echoes` 1 among canopy calls).
Negative "height < −0.15 m": purity 0.9976, covers 97.2% of the clear band.

### Design: `CanopyConfig(bootstrap="structure")`

Replaces only the two bands; everything else in `_make_labels` is unchanged.

- canopy: `height_above_ref > probe_height_m` (3.0 m);
- not canopy: `height_above_ref < -surface_tol_m` (−0.15 m), i.e. beneath
  the water-aware reference: riverbed and water column;
- then the existing water-surface and open-sky-low pseudo-negatives.

`height_above_ref` is z minus max(DTM, local water surface): relative, so a
site shift of +120.5 m leaves the labels unchanged (unit test). **No new
threshold:** both cut-offs are existing fields, and 3 m is the height that
already decides whether a site has canopy at all. The cut-off was fixed on
that argument *before* the sweep below; choosing it to match the shipped
calls would have tuned the replacement to copy what it replaces. Default
stays `"zones"`; `derive_site_config` is **not** changed to select it.

### Agreement without the test sets

Pielach (n = 234,024):

| | z-band (shipped) | structure |
|---|---|---|
| seed: canopy / not / unlabelled | 125,990 / 71,376 / 36,658 | 111,174 / 76,187 / 46,663 |
| spatial CV within own labels, macro-F1 / AUC | 0.9984 / 0.99996 | 0.9994 / 0.999999 |
| canopy fraction of the cloud | 61.2% | 56.0% |
| agreement with shipped calls | 1.000 (refit) | **0.947** |
| recall of shipped canopy / shipped clear kept | — | 0.914 / 0.9993 |
| canopy share: band > 263.283 / transition / gap / ≤ 260.1 | 0.996 / 0.348 / 0.003 / 0 | 0.972 / 0.163 / 0 / 0 |

Where both seeds label a point they agree on canopy-vs-not for 99.99% of
182,100 points. CV is high for both and says little: each model reproduces
its own seed rule.

**Disagreements.** 12,298 shipped-canopy points become not-canopy; 66 go
the other way. The 12,298: median 0.75 m above the reference (p5–p95 0.02–
1.96 m), 116 neighbours ≥ 2 m overhead, 4.4 m below the local DSM
(per-cell maximum), planarity 0.34, z 260.9–264.3 m. They are low returns *under a
crown*: understorey, or ground and bank faces whose reference sits slightly
low. They are spread thinly (96 of the 5 m cells, a majority in only 2).
In the cross-section figure the clearest case is a near-vertical bank face
(z 260.3–263 m) that the z-band model calls canopy and the structure model
does not. Which call is right cannot be settled without canopy truth. The
two bootstraps encode different definitions: "high in this valley" against
"standing clear of the ground".

Sensitivity of the agreement to the positive cut-off (not used to choose):
1.2 / 1.5 / 2 / 3 / 4 m → 0.961 / 0.959 / 0.953 / 0.947 / 0.920.

### Inn — the stage is not switched off

The premise that Inn's canopy stage stays off is wrong. Its own probe gives
`frac_above_probe` 1.241% against `min_canopy_frac` 0.2%, so the stage runs
on every recorded Inn fit (`runs/*/metrics.json`, `runs/ablation/inn_*`).
On the two test-set fits it trains on 7,591 rebased-band canopy labels
(`z > 383.756 m`) and calls 5.93% / 5.92% of the cloud canopy; median height
of those calls 2.40 m above the reference (p5 / p95 1.51 / 3.58 m), i.e.
shrubs. The 1.3% in the site profile and the stage's own probe are
different numbers on purpose (cruder ground in the profile).

Under the structure bootstrap, seeds 42 / 43: 2,862 canopy seeds (vs 7,591);
3.92% / 3.93% called canopy; agreement 0.980 / 0.980 with the z-band refit;
z-band canopy recall 0.658 / 0.661. The refit z-band models reproduce each
fit's saved final labels exactly. Nothing in the change touches the presence
gate, which runs before any label is made (unit-tested for both bootstraps).

### What it can do to the reported numbers

The merge relabels only land and uncertain points, and every scorer counts
canopy as not-water, so **water F1 cannot move**. Measured: the water mask is
identical under zones, structure and no canopy at all, on Pielach and on
both Inn fits. §11's F1 0.911 and every pipeline F1 in §13–§17 are invariant by
construction.

What can move is the strict balanced accuracy, where abstention on a land
point is a miss. Structure turns canopy into uncertain at 758 Pielach points
(and uncertain into canopy at 11), and at 55 / 59 Inn points (1 back on
seed 43). On Inn the bound without opening the labels: even if all 59
were no-look land points, land recall drops by ≤ 59 / 45,670 = 0.13 points
and balanced accuracy by ≤ 0.065, so 98.6% stays ≥ 98.5%. Under the older
scoring (abstention on land counts right) nothing changes. On Pielach at
most 758 of the 26,645 matches could become abstentions; whether any do is
not looked up.

### Verdict

- The bands buy all the positives and under half the negatives. Their purity
  against the shipped model is self-agreement.
- A relative-height bootstrap with no new threshold reproduces 94.7% of the
  shipped calls on Pielach and 98.0% on Inn. It calls less canopy (56.0%
  against 61.2%; 3.9% against 5.9%), almost entirely low returns under
  crowns that the z-bands call canopy by elevation alone. Neither definition
  can be checked: there is no canopy truth.
- It is "elevation-free" in the sense the paper uses for water: no absolute
  elevation, no site-wide threshold. It still says "canopy is what stands
  high", relative to a ground reference that itself depends on the
  water model and on last echoes reaching the ground.
- **A protocol-governed re-score is not worth asking for.** Water F1 is
  invariant by construction, and the only moving metric is bounded at
  ≤ 0.065 points on Inn. With the option in place, the paper can say:
  "the canopy stage has an elevation-free bootstrap option (§19) that agrees
  with the shipped one on 94.7% / 98.0% of points; the reported results use
  the z-band default, and no reported water metric depends on the choice".
  Making it the derived default is the author's call. It needs no re-score
  for F1; strict balanced accuracy would need a one-line re-score under a
  new protocol, and the bound says the answer in advance.
