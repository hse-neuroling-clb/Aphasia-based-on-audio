# Participant metadata

| Cohort | Participants | File |
|---|---:|---|
| Main cohort | 328 | [main_cohort.csv](main_cohort.csv) |
| October healthy controls | 20 | [october_healthy_controls.csv](october_healthy_controls.csv) |
| Independent post-stroke interviews | 10 | [stroke_interviews.csv](stroke_interviews.csv) |
| Dysarthria-only cohort | 26 | [dysarthria_only.csv](dysarthria_only.csv) |

Each row represents one participant. IDs are assigned for this release. Ages are in completed years. Blank ages indicate unavailable source values. The `aphasia` column records the binary study label.

The `stimulus` column lists prompts for the included recordings. A vertical bar separates multiple prompts. October prompt labels come from the evaluated recording identifiers. The pooled external evaluation combines the October controls and stroke interviews listed above.

## Reproduce the main-cohort folds

[main_recordings.csv](main_recordings.csv) contains the 774 recordings, each linked to its participant ID. It records the stimulus, duration in seconds, noise-floor proxy in dBFS, and whether revised diagnostic coding was available.

[main_fold_inputs.csv](main_fold_inputs.csv) provides the participant order and exact demographic inputs used by the matching and fold solver. The `matching_sex` field uses `m` and `f`. A blank denotes an unavailable matching input.

Run the command below with the dependencies in [requirements-folds.txt](../requirements-folds.txt).

```sh
python scripts/reproduce_public_folds.py --output reproduced_folds
```

The script recomputes demographic matches and all five rotations from these CSVs. It checks the resulting files against the paper’s checksums. The recording IDs are specific to this release.
