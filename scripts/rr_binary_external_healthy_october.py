"""Re-evaluate saved external predictions using verified October controls."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / 'outputs'
import paper_reference_metrics as reference
import paper_seed_bootstrap as bootstrap
import paper_tables as paper

SOURCES = ('october', 'stroke_interview', 'dysarthria_only')
HEALTHY, STROKE, COMBINED, DYSARTHRIA = ('october_healthy_controls', 'stroke_interview',
                                       'october_healthy_plus_stroke', 'dysarthria_only')
EXPECTED = {HEALTHY: (20, 0, 20, 0), STROKE: (0, 10, 0, 10),
            COMBINED: (20, 10, 20, 10), DYSARTHRIA: (26, 0, 29, 0)}
SINGLE = {HEALTHY: 'recall_0', STROKE: 'recall_1', DYSARTHRIA: 'recall_0'}
METRIC_NAMES = {'recall_0': 'specificity', 'recall_1': 'sensitivity', 'f1_1': 'f1_aphasia'}
WHOLE = {('whole_recording', name): f'{label}, whole recording (log-mel)'
         for name, label in (('cnn_recording_logmel', 'CNN'), ('swishnet_recording_logmel', 'SwishNet'),
                             ('mobilenet_large_recording_logmel', 'MobileNetV3-Large'))}
CLASSICAL = {key: label for key, label in reference.CLASSICAL.items() if key != ('classical', 'metadata')}
LABELS = CLASSICAL | reference.NEURAL | WHOLE
WHOLE_ROOT = OUTPUTS / 'whole_recordings'


def prediction_rows(source, classical_root, neural_root, whole_root):
    if source == 'dysarthria_only':
        classical = (r for path in sorted((classical_root / 'classical/full/full').glob('*/fold_*/predictions.csv'))
                     for r in paper.rows(path) if r['comparison'] == 'external_dysarthria_only'
                     and r['validation_winner'] == 'True')
    else:
        classical = paper.rows(classical_root / 'external' / source / 'predictions.csv')
    for row in classical:
        yield dict(row, regime='classical', configuration=row['feature_set'],
                   learner=row.get('family', row.get('model')))
    yield from paper.rows(neural_root / f'{source}_fold_seed.csv')
    if source != 'stroke_interview':
        yield from paper.rows(whole_root / f'{source}_fold_seed.csv')


def read_predictions(source, classical_root, neural_root, whole_root):
    models = defaultdict(lambda: {level: defaultdict(dict) for level in reference.LEVELS})
    learners = defaultdict(dict)
    for row in prediction_rows(source, classical_root, neural_root, whole_root):
        model = reference.model_key(row)
        run = row['fold'], row['seed']
        key = row['subject'], row['file_name'], int(row['label'])
        probability = float(row['probability_aphasia'])
        if not (0 <= probability <= 1) or int(row['prediction']) != int(probability > .5):
            raise ValueError(f'Invalid external prediction or threshold in {source}, {model}, {run}')
        reference.accumulate(models[model][row['level']], key, run, probability)
        if learners[model].setdefault(run, row['learner']) != row['learner']:
            raise ValueError(f'Learner varies within a fit in {source}, {model}, {run}')
    expected_models = set(CLASSICAL) | set(reference.NEURAL) | (set(WHOLE) if source != 'stroke_interview' else set())
    if set(models) != expected_models:
        raise ValueError(f'Unexpected model coverage in {source}: {set(models) ^ expected_models}')
    return models, learners


def make_cohorts(classical_root, neural_root, whole_root):
    raw_october, october_learners = read_predictions('october', classical_root, neural_root, whole_root)
    stroke, stroke_learners = read_predictions('stroke_interview', classical_root, neural_root, whole_root)
    dysarthria, dys_learners = read_predictions('dysarthria_only', classical_root, neural_root, whole_root)
    manifest = list(paper.rows(OUTPUTS / 'binary_rr/external_october/recordings.csv'))
    october_manifest = {(r['subject'], r['file_name'], int(r['label'])) for r in manifest}
    control_keys = {key for key in october_manifest if key[2] == 0}
    control_ids = {key[0] for key in control_keys}
    if any(r['numeric_id_collision'] == 'True' and r['subject'] in control_ids for r in manifest):
        raise ValueError('A healthy October participant has an unresolved internal ID match')
    healthy = {}
    for model, levels in raw_october.items():
        if set(levels['recording']) != october_manifest:
            raise ValueError(f'October recordings disagree with the source manifest for {model}')
        healthy[model] = {level: {k: v for k, v in data.items() if k[0] in control_ids and k[2] == 0}
                          for level, data in levels.items()}
    combined = {}
    for model, levels in stroke.items():
        if stroke_learners[model] != october_learners[model] or dys_learners[model] != october_learners[model]:
            raise ValueError(f'The external cohorts were scored by different fits for {model}')
        if control_ids & {key[0] for key in levels['recording']}:
            raise ValueError(f'October and stroke cohort participant IDs overlap for {model}')
        if {key[1] for key in control_keys} & {key[1] for key in levels['recording']}:
            raise ValueError(f'October and stroke cohort recording IDs overlap for {model}')
        combined[model] = {level: healthy[model][level] | levels[level] for level in reference.LEVELS}
    for model in WHOLE:
        if dys_learners[model] != october_learners[model]:
            raise ValueError(f'The external cohorts were scored by different fits for {model}')
    return {HEALTHY: (healthy, october_learners), STROKE: (stroke, stroke_learners),
            COMBINED: (combined, october_learners), DYSARTHRIA: (dysarthria, dys_learners)}


def evaluate(cohorts):
    metrics, per_fit, counts = [], [], []
    for cohort, (models, learners) in cohorts.items():
        keys, subjects, owner, labels = reference.cohort_keys(next(iter(models.values()))['recording'])
        sizes = reference.cohort_counts(labels, labels[owner])
        if tuple(sizes[k] for k in reference.EXT_LABELS) != EXPECTED[cohort]:
            raise ValueError(f'Unexpected cohort counts for {cohort}: {sizes}')
        counts.append(dict(cohort=cohort, **sizes, configurations=len(models)))
        participant_keys = list(zip(subjects, [''] * len(subjects), labels))
        rng = np.random.default_rng(bootstrap.BOOTSTRAP_SEED)
        weights = np.ones((bootstrap.DRAWS + 1, len(subjects)), dtype=np.int16)
        for label in np.unique(labels):
            cell = np.flatnonzero(labels == label)
            weights[1:, cell] = rng.multinomial(len(cell), np.full(len(cell), 1 / len(cell)), size=bootstrap.DRAWS)
        for model in LABELS:
            if model not in models:
                continue
            data = models[model]
            recording = reference.matrix(data['recording'], keys, reference.RUNS)
            participant = reference.matrix(data['participant'], participant_keys, reference.RUNS)
            for i, saved in enumerate(participant):
                np.testing.assert_allclose(saved, recording[owner == i].mean(axis=0), rtol=0, atol=1e-14)
            levels = (('recording', recording, labels[owner], owner),
                      ('participant', participant, labels, np.arange(len(subjects))))
            for level, probability, truth, cluster in levels:
                tags = dict(cohort=cohort, regime=model[0], configuration=model[1],
                            model=LABELS[model], level=level, **sizes)
                estimates = [reference.metric_distribution(truth, p, weights, cluster) for p in probability.T]
                selected = (SINGLE[cohort],) if cohort in SINGLE else bootstrap.METRICS
                for metric in selected:
                    metric_tags = dict(tags, metric=METRIC_NAMES.get(metric, metric))
                    draws = np.stack([e[metric] for e in estimates])
                    point, low, high, width = bootstrap.interval(draws.mean(axis=0))
                    metrics.append(dict(metric_tags, mean_of_15_runs=point, sample_sd_of_15_runs=draws[:, 0].std(ddof=1),
                                        ci_lower=low, ci_upper=high, degenerate_ci=width <= 1e-12,
                                        n_runs=len(reference.RUNS), bootstrap_draws=bootstrap.DRAWS,
                                        bootstrap_seed=bootstrap.BOOTSTRAP_SEED))
                    for (fold, seed), value in zip(reference.RUNS, draws[:, 0], strict=True):
                        per_fit.append(dict(metric_tags, fold=fold, seed=seed, learner=learners[model][fold, seed], value=value))
        print(f'{cohort}: {len(subjects)} participants, {len(keys)} recordings, {len(models)} configurations', flush=True)
    return metrics, per_fit, counts


def render_summary(metrics, counts):
    lookup = {(r['cohort'], r['regime'], r['configuration'], r['level'], r['metric']): r for r in metrics}

    def cell(r):
        values = (float(r[k]) for k in ('mean_of_15_runs', 'ci_lower', 'ci_upper'))
        point, lower, upper = values
        return f'{point:.3f} [{lower:.3f}, {upper:.3f}]'

    def statistic(cohort, model, metric):
        r = lookup.get((cohort, *model, 'participant', metric))
        return cell(r) if r else 'Unavailable'

    lines = ['# External evaluation with healthy October controls', '',
             'The combined cohort comprises 20 healthy October controls and 10 participants with aphasia from independent stroke interviews. '
             'It contains one recording per participant, so recording- and participant-level scores agree. '
             'The dysarthria-only cohort contains 29 recordings from 26 participants.', '',
             '| Cohort | No-aphasia participants / recordings | Aphasia participants / recordings | Configurations |',
             '| --- | ---: | ---: | ---: |']
    for r in counts:
        lines.append(f"| {r['cohort'].replace('_', ' ')} | {r['participants_0']} / {r['recordings_0']} | "
                     f"{r['participants_1']} / {r['recordings_1']} | {r['configurations']} |")
    lines += ['', '## Participant-level results', '',
              'Cells show the mean of 15 fit-specific metrics and the 95% confidence interval. The CSVs provide exact bounds at both levels, with the full set of combined-cohort metrics.', '',
              '| Model | October healthy specificity | Stroke sensitivity | Combined BA | Dysarthria-only specificity |',
              '| --- | ---: | ---: | ---: | ---: |']
    for model, label in LABELS.items():
        columns = [(HEALTHY, 'specificity'), (STROKE, 'sensitivity'), (COMBINED, 'balanced_accuracy'),
                   (DYSARTHRIA, 'specificity')]
        lines.append('| ' + ' | '.join([label, *(statistic(c, model, m) for c, m in columns)]) + ' |')
    lines += ['', '## Main findings', '']
    for family, options in (('classical', CLASSICAL), ('neural', reference.NEURAL)):
        values = [lookup[COMBINED, *model, 'participant', 'balanced_accuracy'] for model in options]
        best = max(values, key=lambda r: r['mean_of_15_runs'])
        lines.append(f"- The highest {family} combined BA point estimate was **{best['model']}**, {cell(best)}.")
    lines += ['', '## Evaluation', '',
              'The same 15 fold-and-seed fits were scored independently at each level, with aphasia predicted for a probability strictly above 0.5. '
              'The point estimate is the arithmetic mean of the 15 scores. For each of 20,000 bootstrap replicates, '
              'participants were sampled with replacement using seed 42, stratified by class in the combined cohort. All recordings '
              'from a sampled participant moved together. The same draw was applied to all 15 fits and all configurations in each cohort. '
              'The 2.5th and 97.5th percentiles of the mean fit-specific scores define the interval. `degenerate_ci` flags zero-width intervals.', '',
              'In the combined cohort, class and source cohort coincide. The combined estimates describe this evaluation set and may also reflect differences in recording task or conditions between the two sources.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural-external', type=Path, default=OUTPUTS / 'neural/external')
    parser.add_argument('--classical', type=Path, default=OUTPUTS / 'classical')
    parser.add_argument('--whole-external', type=Path, default=WHOLE_ROOT / 'external')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cohorts = make_cohorts(args.classical, args.neural_external, args.whole_external)
    metrics, per_fit, counts = evaluate(cohorts)
    coverage = [dict(regime=model[0], configuration=model[1], model=label, cohort=cohort,
                     status='evaluated' if model in groups else 'unavailable',
                     reason='' if model in groups else 'No saved stroke-interview predictions')
                for model, label in LABELS.items() for cohort, (groups, _) in cohorts.items()]
    with TemporaryDirectory(prefix='healthy-october-', dir=output.parent) as temp:
        stage = Path(temp) / 'results'
        stage.mkdir()
        for name, rows in (('class_specific_metrics', [r for r in metrics if r['cohort'] != COMBINED]),
                           ('combined_metrics', [r for r in metrics if r['cohort'] == COMBINED]),
                           ('metrics_by_fold_seed', per_fit), ('cohort_counts', counts),
                           ('configuration_coverage', coverage)):
            reference.write_csv(stage / f'{name}.csv', rows)
        (stage / 'SUMMARY.md').write_text(render_summary(metrics, counts), encoding='utf-8')
        stage.rename(output)
    print(f'Saved {len(metrics)} summary rows and {len(per_fit)} fit-level rows.', flush=True)


if __name__ == '__main__':
    main()
