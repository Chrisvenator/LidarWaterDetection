# Task 2 — write the paper's prose

Repository: `/home/chrisvenator/PycharmProjects/LidarWaterDetection`
(`source .venv/bin/activate`). Read `CLAUDE.md` first.

## Precondition

Task 1 (`context/prompt_1_citations.md`) must be finished and merged: it can
change the novelty claim and the wording of §17. **It is done** (PR #16).

**The venue is not yet decided and you should not wait for it.** Write at
full length, in Markdown, as if there were no page limit. Trimming to a 6-8
page conference format later is a smaller job than writing from scratch, and
every section below is needed either way. Do not start a LaTeX or template
conversion.

Two things are waiting on the supervisor, and only these:

- **The data-availability statement** (§9 of the draft). Whether the two
  surveys may be published is unresolved; see `context/archive_deposit.md`
  §3. Write the section with an explicit `[PENDING: data licence]` marker
  and both candidate sentences (deposited with a DOI / available from the
  data owner on request). Do not guess an owner or a licence.
- **The final length and template.** Leave them alone.

## Why

`paper/draft.md` has the skeleton. Its Evaluation design, Results and
Limitations sections are written from checked numbers. The Abstract,
Introduction, Related work, Method (partly) and Discussion are outlines.
Your job is to write those as prose, at submission quality.

The evidence is frozen and complete. **Nothing you write may introduce a
number that `python scripts/make_paper.py` does not assert.** That script
checks 88 numbers against `context/paper_context.md` and fails loudly on a
mismatch. If you need a number it does not cover, either leave it out or add
an assertion for it in `scripts/make_paper.py` — regenerating from saved
outputs only, never from a fit.

## Read first, in this order

1. `paper/draft.md` — the skeleton and the three written sections.
2. `context/paper_context.md` §1 (what the repository did), §5 (method as it
   would appear in a paper), §7 (honest framing of Inn), §11–17.
3. `context/related_work.md` — cite only from here, only at the level each
   status mark allows, and only entries marked verified after task 1.
4. `CLAUDE.md` — the domain facts and the five failure modes.
5. `paper/tables/*.md` and `paper/figures/*.png` — what the reader will see.

## The claim, as currently supported

One label-free configuration classifies water and land on two very different
surveys, and it is the only method tried that works on both:

- Pielach, F1 **0.911 [0.842, 0.953]** against an independent reference; the
  reference group's own published water surface model, given the same 0.30 m
  headroom, scores **0.909 [0.854, 0.947]** (paired −0.002 [−0.023, 0.031]).
- Inn, **98.6% [98.2, 98.9]** balanced accuracy against labels drawn without
  looking at any output; the best label-free baseline scores 0.942
  (paired −0.043 [−0.055, −0.032]).
- Where elevation is wrong by construction we are right: land 1.6 m below
  the water level, recall 0.920 against 0.000; a gravel spit at the level,
  1.000 against 0.040.
- **But** a GMM on elevation and reflectance also handles both of those
  strata and beats us on the first (0.976, paired +0.056 [0.035, 0.072]), so
  those strata are **not** evidence for our bootstrap specifically. The
  paper must say this.
- On Pielach the elevation rule is not beaten (0.928 against 0.911).
- Known limit: bright shallow water at the bank, 3 of 36 points, where a
  waveform clustering gets 30.

## What to write

### Abstract
150–250 words, or the venue's limit. Lead with the problem (no labels, two
surveys, one sensor), the method in one sentence, the two headline numbers
with intervals, the external baseline comparison, and one clause naming the
limit. No claim the Results section does not carry.

### 1. Introduction
Four moves: (a) the water/land decision is the first step of every
downstream product; (b) published solutions need something a new survey
does not have — an operator-drawn water surface, an infrared channel, or
annotated training data; (c) an elevation rule is the obvious label-free
fallback and is often sufficient, until a bank lies below the water level;
(d) our contribution, stated as in `paper/draft.md` §1, including what it
does not buy. End with a short list of contributions that match the Results
one-for-one.

### 2. Related work
Four groups, from `related_work.md`: the reference group's Pielach and
sensor work; rule-based water-surface detection; supervised waveform
classification; label-free and self-supervised point-cloud work. **Say
plainly that every ingredient exists separately** (automatic labels then a
classifier, unsupervised labels then XGBoost, 1-D CNNs on green waveforms, a
masked autoencoder on full-waveform LiDAR) and that the per-survey
derivation plus the combination is what is new. Use the "Positioning"
section as the spine, and address its "most likely reviewer objection" in
the text rather than hoping nobody asks.

### 3. Data
Short. Both surveys, the sensor, T4 for the measured site profiles. State
the different waveform recording modes here, because §6.3 and the
supplementary transfer study both depend on it. Use the wording task 1
settled — there is no public documentation of an "SVB export format".

### 4. Method
`paper/draft.md` §4 is a draft; expand it to a reader who must reimplement
it. Each of the four stages gets: what it does, why, and which constant is
measured per site rather than fixed. Figure 6 is the schematic; figure 2 is
the evidence for the dense-layer choice. Be explicit that no elevation
threshold enters the training labels, and equally explicit that the canopy
stage still bootstraps from elevation bands.

### 7. Discussion
From `paper/draft.md` §7, expanded: when a per-survey label-free fit is the
right default; why cross-site transfer fails (§12, supplementary); why the
shallow-margin failure is physical rather than a tuning error, and why we
deliberately did not fix it (both test sets are used). Add a paragraph on
what the ablation means for practitioners — the deep model is not necessary
(§13, T3) — because that is the most useful finding in the paper.

### 9. Conclusion
Short. No new claims.

## House style

- Plain declarative sentences. No "novel", no "state-of-the-art", no
  "significantly" unless a test is attached.
- Every number carries its interval and its n.
- Say "balanced accuracy" or "F1" every time; never "accuracy" alone.
- The word "beats" needs a paired interval clear of zero. Everything else is
  "matches" or "is not separable from".
- British spelling, matching the repository's own documents.
- Limitations go in the body, where the relevant claim is made, and are
  repeated in §8. Do not relegate them to a footnote.

## Rules

- Don't change pipeline code, configs, or any recorded number.
- Don't run fits. If you need to regenerate the artefacts, `python
  scripts/make_paper.py` (about 2 minutes, no fit) is the only command.
- `pytest -m golden` must stay green.
- Write into `paper/draft.md`, keeping the `[outline]`/`[draft]`/`[frozen]`
  status marks current. Don't start a LaTeX conversion unless the author
  asks — the venue template is a separate step.
- New branch `paper-prose` off `master`. Commit section by section;
  **don't push**.

## Report back

- Which sections are now written, and which are still outlines.
- Any place where the prose wanted a number that is not asserted, and what
  you did about it.
- Anything in the evidence that, written out in full, reads weaker than the
  skeleton implied. That is worth knowing before a reviewer finds it.
