# Result tables

[Manuscript Tables I–V](manuscript/) and [Supplementary Tables B.1–J.1](supplement/) reproduce the table cells as shown in the paper and supplement, including rounding and interval notation. See the [standalone supplement](../supplementary_material.pdf) for captions and definitions.

## Detailed CSVs

| Results | Location |
|---|---|
| Cohort and fold statistics, demographic balance, full and matched evaluations, and fixed-duration comparisons | [Internal](detailed/internal/) |
| Healthy controls, independent stroke interviews, their pooled cohort, and dysarthria-only recordings | [External](detailed/external/) |
| Fixed recording counts and fixed chunk counts, with metrics by sampling repetition | [Recording count](detailed/recording_count/) and [chunk count](detailed/chunk_count/) |
| Chunk-based FLAML | [Chunk FLAML](detailed/chunk_flaml/) |
| Train-only versus train-plus-validation FLAML, including unadjusted and Bonferroni-adjusted paired intervals | [Train only](detailed/train_only/) |
| TreeSHAP ranks, comparisons, and coverage | [SHAP](detailed/shap/) |
| Neural learning-rate and checkpoint selection, training curves and validation diagnostics | [Fitting](detailed/fitting/) |

Internal headline estimates are means of the three seed-specific out-of-fold metrics. External estimates are means of the metrics from 15 independent fitted models. Files labeled `metrics_by_run` or `metrics_by_fold_seed` contain the individual fit metrics. The classical `metric_summary.csv` reports arithmetic summaries of individual fits. Detailed files retain exact interval bounds where calculated. Class 1 denotes aphasia and class 0 denotes no aphasia.
