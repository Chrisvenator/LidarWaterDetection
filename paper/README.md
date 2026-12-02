# Paper artefacts

Everything in `figures/` and `tables/` is generated. Do not edit by hand.

    python scripts/make_paper.py                    # tables T1-T4, figures 1-6, 67 checks (~1 min)
    python src/diagnostics/verify_ledger.py         # tables/ledger_checks.json (~2 min, GPU optional)
    python src/diagnostics/diagnose_inn_margin.py   # tables/inn_stratum_E_diagnosis.*

None of these fits a model. `make_paper.py` stops before writing anything if
a saved output is missing or a regenerated headline number differs from the
one recorded in `context/paper_context.md`.

Inputs, all gitignored (2.8 GB together): `data/`, `runs/ablation/`,
`runs/inn_testset/`, `pointclouds/`; `verify_ledger.py` also reads `models/`.
`validation_results/` is in the repository.

What each file is: `context/paper_context.md` section 4. What was checked
and corrected: section 16.
