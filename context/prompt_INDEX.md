# Task prompts — run each in its own session

The planning session stays separate; these files are the hand-offs. Open a
new window, select Opus (Fable access ended 2026-11-16), and say:

    Read context/prompt_<name>.md and carry it out.

Nothing in this folder needs the planning session's history: every prompt is
self-contained.

## Status (2026-12-02)

- **Task 1, citations: done and merged** (PR #16). Headline: B2 and B3 are
  *not* reimplementations of C4 and C5; the wording is fixed throughout, and
  label-free green-channel classification turns out not to be new (C4a).
  See `related_work.md`, "Reimplementation fidelity".
- **Task 3, archive: done and merged** (PR #17). 60 files, 1.5 GB, verified
  from a fresh clone. Blocked on the author: the Inn data has no known owner
  or licence. See `context/archive_deposit.md` §3.
- **Task 2, prose: blocked** on the venue decision, which is with the
  supervisor.
- **Tasks 4 and 5: ready**, and independent of the venue.

## Precondition

Every prompt branches off `master`, which now holds §17 of
`context/paper_context.md` and the merged results of tasks 1 and 3.

## The tasks

| # | File | What it delivers | Needs | Can run in parallel with |
|---|---|---|---|---|
| 1 | `prompt_1_citations.md` | Every citation the paper leans on, read and verified; `related_work.md` updated | web access | 3, 4, 5 |
| 2 | `prompt_2_prose.md` | Abstract, Introduction, Related work, Discussion written into `paper/draft.md` | task 1 finished; venue chosen | 3, 4, 5 |
| 3 | `prompt_3_archive.md` | A reproducibility archive with a manifest and checksums, ready to upload for a DOI | nothing | all |
| 4 | `prompt_4_canopy.md` | An elevation-free canopy bootstrap, or a measured decision not to | long fits (~2 h each) | all |
| 5 | `prompt_5_transfer_figures.md` | The four supplementary transfer figures | nothing | all |

Suggested order: **1 and 3 first** (1 can change how §17 is framed, 3 is
independent and you need it for submission). Then **2**, once the venue is
fixed and the citations hold. **4 and 5 are optional** — the paper is
submittable without either, with the canopy dependency stated as a
limitation.

## Two decisions only you can make

- **Venue.** `context/related_work.md` recommends MDPI *Remote Sensing*
  (CHF 2,700, no length limit, the Pielach group publishes there). Check
  whether your institution has an agreement that changes the cost. Task 2
  is blocked on this because length and template follow from it.
- **Whether task 4 is worth it.** The canopy stage is the last place an
  elevation band survives. Fixing it strengthens "no elevation anywhere";
  stating it as a limitation costs one sentence.

## Rules every prompt repeats, in one place

- **Both test sets are used up.** The Mandlburger matches (Pielach) and the
  no-look regions (Inn) have each been scored once under a frozen protocol.
  Nothing may be tuned against them, and no result may be re-scored to look
  better. A change that forces a re-score needs a new protocol, committed
  before the run.
- **`python scripts/make_paper.py` must keep passing all 88 checks**, and
  `pytest -m golden` must stay green (6 tests, ~4 min).
- Measure, don't recall: every number needs a command, or a file and line.
- Outputs go to `runs/`, `paper/` or `context/`; never into the repo-level
  `models/`, `pointclouds/` or `data_processed/` trees, which belong to the
  shipped Pielach run.
- New branch off `master`, commit in logical steps, **don't push**.
