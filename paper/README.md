# Paper artefacts

Everything in `figures/` and `tables/` is generated. Do not edit by hand.

    python scripts/make_paper.py                    # tables T1-T5, figures 1-7 + S1-S4, 111 checks (~2 min)
    python src/diagnostics/verify_ledger.py         # tables/ledger_checks.json (~2 min, GPU optional)
    python src/diagnostics/diagnose_inn_margin.py   # tables/inn_stratum_E_diagnosis.*

None of these fits a model. `make_paper.py` stops before writing anything if
a saved output is missing or a regenerated headline number differs from the
one recorded in `context/paper_context.md`.

Inputs, all gitignored (2.8 GB together): `data/`, `runs/ablation/`,
`runs/inn_testset/`, `pointclouds/`, and `runs/transfer/` — the section 12
report plus the `cache/<site>_native.*` features figures S3 and S4 read;
`verify_ledger.py` also reads `models/`.
The baselines of section 17 also need the published water surface model,
55 KB from the dataset record: `scripts/download_pielach_data.sh` file
`05_water_surface_model.7z`, extracted into
`data/Pielach/mandlburger_pielach_2024/`.
`validation_results/` is in the repository.

What each file is: `context/paper_context.md` section 4. What was checked
and corrected: section 16.
