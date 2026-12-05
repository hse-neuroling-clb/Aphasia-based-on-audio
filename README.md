# Acoustic aphasia detection

**[Supplementary Material (PDF)](supplementary_material.pdf)** contains Appendices A–J cited in the manuscript.

**[Participants and data collection](metadata/README.md)** contains demographics and stimulus labels for the main and external cohorts. The [main-cohort recording metadata](metadata/main_recordings.csv) and [fold inputs](metadata/main_fold_inputs.csv) are used to [reproduce the published folds](scripts/reproduce_public_folds.py).

**[Result tables](tables/README.md)** include the manuscript and supplement tables, full-precision metrics, and paired comparisons.

The source recordings are restricted and unavailable online. The tables are included here for direct inspection.

## Code

- [`run_paper.py`](run_paper.py) connects data preparation, training, and evaluation. [`scripts/`](scripts/) contains the implementations.
- [`make_old_binary_folds.py`](scripts/make_old_binary_folds.py) builds the participant-disjoint folds and demographic matches. [`prepare_duration_bias.py`](scripts/prepare_duration_bias.py) creates the fixed-duration subsets.
- [`rr_binary_features.py`](scripts/rr_binary_features.py) and [`rr_binary_flaml.py`](scripts/rr_binary_flaml.py) implement acoustic features and classical model selection. [`rr_binary_dl_revision.py`](scripts/rr_binary_dl_revision.py) trains the neural models.
- [`rr_binary_flaml_refit.py`](scripts/rr_binary_flaml_refit.py), [`rr_binary_classical_train_only.py`](scripts/rr_binary_classical_train_only.py), and [`rr_binary_flaml_chunks.py`](scripts/rr_binary_flaml_chunks.py) implement train-plus-validation refitting, train-only fitting, and chunk-based FLAML. [`rr_binary_demographics.py`](scripts/rr_binary_demographics.py) implements the demographic baseline.
- [`paper_analysis.py`](scripts/paper_analysis.py) and [`paper_seed_bootstrap.py`](scripts/paper_seed_bootstrap.py) compute internal metrics, sensitivity analyses, and paired intervals. [`rr_binary_external_healthy_october.py`](scripts/rr_binary_external_healthy_october.py) computes external results. [`rr_binary_report.py`](scripts/rr_binary_report.py) computes TreeSHAP.
- [`protocol/`](protocol/) contains model configurations, fold checksums, and the DisVoice feature dictionary.
