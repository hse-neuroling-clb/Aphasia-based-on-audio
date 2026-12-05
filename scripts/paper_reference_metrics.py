"""Evaluate participant bootstrap metrics and the recording and chunk-count experiments."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, product

import numpy as np

import paper_seed_bootstrap as bootstrap
import paper_tables as paper


METRICS = bootstrap.METRICS
LEVELS = bootstrap.LEVELS
SEEDS = bootstrap.SEEDS
FOLDS = tuple(str(fold) for fold in range(1, 6))
RUNS = tuple(product(FOLDS, SEEDS))
RECORDING_SEEDS = tuple(range(2701, 2711))
CHUNK_SEEDS = tuple(str(seed) for seed in range(1701, 1711))
CLASSICAL = {('classical', name): label for label, _, _, name in paper.CLASSICAL}
NEURAL = {('full_encoder' if root == paper.FINE else 'final_block_and_scratch', name): label
          for label, root, _, name in paper.NEURAL}
MODEL_LABELS = CLASSICAL | NEURAL
CHUNK_COLUMNS = ('Model', '2 chunks', '3 chunks', '4 chunks', 'All complete chunks')
EXT_LABELS = ('participants_0', 'participants_1', 'recordings_0', 'recordings_1')


def model_key(row):
    return row['regime'], row['configuration']


def write_csv(path, records, columns=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    bootstrap.write_csv(path, records, columns)


def cohort_counts(participant_labels, recording_labels):
    counts = tuple(np.bincount(participant_labels, minlength=2)) + tuple(np.bincount(recording_labels, minlength=2))
    return dict(zip(EXT_LABELS, map(int, counts)), participants=sum(counts[:2]), recordings=sum(counts[2:]))


def cohort_keys(data):
    keys = sorted(data)
    subjects = sorted({key[0] for key in keys})
    index = {s: i for i, s in enumerate(subjects)}
    owner = np.array([index[key[0]] for key in keys])
    labels = {key[0]: key[-1] for key in keys}
    if any(labels[key[0]] != key[-1] for key in keys):
        raise ValueError('Inconsistent participant labels')
    return keys, subjects, owner, np.array([labels[s] for s in subjects])


def matrix(data, keys, runs):
    if set(data) != set(keys) or any(set(data[key]) != set(runs) for key in keys):
        raise ValueError('Incomplete or inconsistent predictions across models, folds or seeds')
    probabilities = np.array([[data[key][run] for run in runs] for key in keys])
    if not np.all((0 <= probabilities) & (probabilities <= 1)):
        raise ValueError('Invalid probability')
    return probabilities


def metric_distribution(y, probability, weights, owner):
    if len(set(y)) == 2:
        values = bootstrap.weighted_metrics(y, probability, weights, owner)
        return dict(zip(METRICS, values.T))
    label = int(y[0])
    correct = (probability > .5) == label
    counts = np.bincount(owner, minlength=weights.shape[1])
    hits = np.bincount(owner[correct], minlength=weights.shape[1])
    n = weights @ counts
    k = weights @ hits
    recall = k / n
    return {'accuracy': recall, f'precision_{label}': (k > 0).astype(float),
            f'recall_{label}': recall, f'f1_{label}': 2 * k / (n + k)}


def point_metrics(y, probability):
    weights = np.ones((1, len(y)), dtype=np.int16)
    return {k: float(v[0]) for k, v in metric_distribution(y, probability, weights, np.arange(len(y))).items()}


def mean_of_metrics(records):
    keys = tuple(records[0])
    if any(tuple(r) != keys for r in records):
        raise ValueError('Incomparable metric sets')
    return {key: float(np.mean([r[key] for r in records])) for key in keys}


def accumulate(groups, key, run, value):
    values = groups[key]
    if run in values:
        raise ValueError(f'Duplicate prediction at {key}, {run}')
    values[run] = value


@dataclass
class Pooled:
    keys: list
    subjects: list
    owner: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    probability: np.ndarray

    @classmethod
    def from_rows(cls, predictions):
        keys, subjects, owner, labels = cohort_keys(predictions)
        folds = {key[0]: key[2] for key in keys}
        if any(folds[k[0]] != k[2] for k in keys) or set(folds.values()) != set(FOLDS):
            raise ValueError('Invalid OOF fold membership')
        return cls(keys, subjects, owner, labels, np.array([folds[s] for s in subjects]),
                   matrix(predictions, keys, SEEDS))

    def participant_probabilities(self, selected):
        sums = np.zeros((len(self.subjects), len(SEEDS)))
        np.add.at(sums, self.owner[selected], self.probability[selected])
        n = np.bincount(self.owner[selected], minlength=len(self.subjects))
        return np.divide(sums, n[:, None], out=np.zeros_like(sums), where=n[:, None] != 0)


def oof_metrics(y, p, folds, tags, seed_rows, fold_rows=None):
    seed_values = [point_metrics(y, probabilities) for probabilities in p.T]
    for seed, probabilities, scores in zip(SEEDS, p.T, seed_values):
        seed_rows.append({**tags, 'seed': seed, 'n_0': int(sum(y == 0)), 'n_1': int(sum(y == 1)), **scores})
        if fold_rows is not None:
            for fold in FOLDS:
                selected = folds == fold
                fold_y = y[selected]
                details = point_metrics(fold_y, probabilities[selected]) if np.any(selected) else {}
                fold_rows.append({**tags, 'fold': fold, 'seed': seed, 'n_0': int(sum(fold_y == 0)),
                                  'n_1': int(sum(fold_y == 1)), **{k: details.get(k, '') for k in METRICS}})
    return mean_of_metrics(seed_values)


def recording_conditions(pool):
    indices = [np.flatnonzero(pool.owner == i) for i in range(len(pool.subjects))]
    complete = np.arange(len(pool.keys))
    eligible = np.flatnonzero([len(x) >= 2 for x in indices])
    draws = []
    for seed in RECORDING_SEEDS:
        rng = np.random.default_rng(seed)
        draws.append([rng.choice(rows, min(2, len(rows)), replace=False) for rows in indices])
    all_participants = np.arange(len(pool.subjects))
    common_recordings = complete[np.isin(pool.owner, eligible)]
    conditions = {
        'at_least_one': (all_participants, complete, {'one': [np.array([x[0] for x in d]) for d in draws]}),
        'at_least_two': (eligible, common_recordings,
                         {'one': [np.array([d[i][0] for i in eligible]) for d in draws],
                          'two': [np.concatenate([d[i] for i in eligible]) for d in draws]}),
    }
    selections = [{'sampling_seed': seed, 'participant_id': pool.subjects[i], 'rank': j,
                   'recording_id': pool.keys[choice][1]}
                  for seed, draw in zip(RECORDING_SEEDS, draws) for i, choices in enumerate(draw)
                  for j, choice in enumerate(choices, 1)]
    return conditions, selections


def recording_metrics(reference, destination):
    full = (r for r in paper.rows(reference / 'predictions/internal_oof.csv')
            if (r['training_subset'], r['version'], r['comparison']) == ('full', 'full', 'full_to_full'))
    seed_rows, fold_rows, repetitions, results = [], [], [], []
    seen, initial_keys = set(), None
    for model, items in groupby(full, key=model_key):
        data = defaultdict(dict)
        for r in items:
            key = r['participant_id'], r['recording_id'], r['fold'], int(r['label'])
            accumulate(data, key, r['seed'], float(r['probability_aphasia']))
        pool = Pooled.from_rows(data)
        if initial_keys is None:
            initial_keys = pool.keys
            conditions, selections = recording_conditions(pool)
        if pool.keys != initial_keys or model in seen:
            raise ValueError('Recording-count models must have identical test recordings and folds')
        seen.add(model)
        for cohort, (participants, ref, modes) in conditions.items():
            y = pool.labels[participants]
            tags = {'regime': model[0], 'configuration': model[1], 'model': MODEL_LABELS[model],
                    'cohort': cohort, **cohort_counts(y, pool.labels[pool.owner[ref]])}

            def score(mode, sampling_seed, indices):
                p = pool.participant_probabilities(indices)[participants]
                sample = {**tags, 'condition': mode, 'sampling_seed': sampling_seed, 'recordings_used': len(indices)}
                metrics = oof_metrics(y, p, pool.folds[participants], sample, seed_rows, fold_rows)
                repetitions.append({**sample, **metrics})
                return metrics

            baseline = score('all', '', ref)
            for condition, samples in modes.items():
                metrics = mean_of_metrics([score(condition, seed, draw)
                                           for seed, draw in zip(RECORDING_SEEDS, samples)])
                for k, value in metrics.items():
                    results.append({**tags, 'condition': condition, 'n_model_seeds': len(SEEDS),
                                    'n_repetitions': len(samples), 'recordings_used': len(samples[0]),
                                    'metric': k, 'seed_mean_oof': value, 'all_recordings_seed_mean_oof': baseline[k],
                                    'difference_from_all': value - baseline[k]})
    if seen != set(MODEL_LABELS):
        raise ValueError('Recording-count analysis is missing paper models')
    out = destination / 'run_details/recording_count'
    write_csv(out / 'recording_selections.csv', selections)
    write_csv(out / 'metrics_by_fold_seed_repetition.csv', fold_rows)
    write_csv(out / 'oof_metrics_by_seed_repetition.csv', seed_rows)
    write_csv(out / 'oof_seed_mean_by_repetition.csv', repetitions)
    write_csv(out / 'metric_summary.csv', results)
    columns = ('Model', 'Eligible participants 0 / 1', 'All recordings BA', 'One recording BA', 'Δ one vs all (pp)')
    table = {}
    for cohort, name in (('at_least_one', 'S04_recording_count_all'), ('at_least_two', 'S05_recording_count_common')):
        by_model = {m: {r['condition']: r for r in results if
                       r['cohort'] == cohort and r['metric'] == 'balanced_accuracy' and model_key(r) == m}
                    for m in MODEL_LABELS}
        data = []
        for model, conditions in by_model.items():
            row = conditions['one']
            cell = (MODEL_LABELS[model], f"{row['participants_0']} / {row['participants_1']}",
                    f"{row['all_recordings_seed_mean_oof']:.3f}", f"{row['seed_mean_oof']:.3f}",
                    f"{100 * row['difference_from_all']:+.2f}")
            if 'two' in conditions:
                two = conditions['two']
                cell += f"{two['seed_mean_oof']:.3f}", f"{100 * two['difference_from_all']:+.2f}"
            data.append(cell)
        table[name] = columns + (('Two recordings BA', 'Δ two vs all (pp)') if cohort == 'at_least_two' else ()), data
    print(f'Recording count: {len(initial_keys)} OOF recordings, {len(seen)} configurations', flush=True)
    return table


def chunk_metrics(reference, destination):
    by_seed, by_repetition, summary = [], [], []
    source = paper.rows(reference / 'predictions/chunk_count_oof.csv')
    seen, expected = set(), {}
    for group, items in groupby(source, key=lambda r: (*model_key(r), r['training_subset'])):
        regime, config, subset = group
        if group in seen:
            raise ValueError('Chunk predictions must be grouped by model and training cohort')
        seen.add(group)
        by_condition = defaultdict(lambda: {level: defaultdict(dict) for level in LEVELS})
        for r in items:
            cond = r['window_comparison'], r['windows'], r['aggregation'], r['sampling_seed']
            identity = r['participant_id'], r['recording_id'], r['fold'], int(r['label'])
            accumulate(by_condition[cond][r['level']], identity, r['seed'], float(r['probability_aphasia']))
        if set(by_condition) != {(mode, count, agg, rep) for mode, count in
                                 product(('common_4', 'per_count'), ('2', '3', '4'))
                                 for agg, rep in [('all_complete', ''), *(('sampled', s) for s in CHUNK_SEEDS)]}:
            raise ValueError(f'Incomplete saved chunk conditions and sampling repetitions: {group}')
        pooled = defaultdict(list)
        for (mode, count, agg, rep), levels in sorted(by_condition.items()):
            rec = Pooled.from_rows(levels['recording'])
            part = Pooled.from_rows(levels['participant'])
            if rec.subjects != part.subjects or not np.array_equal(rec.labels, part.labels):
                raise ValueError(f'Chunk recording and participant IDs disagree: {group}')
            np.testing.assert_allclose(rec.participant_probabilities(np.arange(len(rec.keys))), part.probability,
                                       atol=1e-14, rtol=0)
            cohort = subset, mode, count if mode == 'per_count' else '4'
            if expected.setdefault(cohort, rec.keys) != rec.keys:
                raise ValueError(f'Chunk test population changed between models, conditions or repetitions: {group}')
            tags = {'regime': regime, 'configuration': config, 'model': NEURAL[regime, config],
                    'training_subset': subset, 'window_comparison': mode, 'windows': count, 'aggregation': agg,
                    **cohort_counts(rec.labels, rec.labels[rec.owner])}
            for level, pool in zip(LEVELS, (rec, part)):
                sample = {**tags, 'level': level, 'sampling_seed': rep}
                values = oof_metrics(pool.labels[pool.owner], pool.probability, pool.folds[pool.owner],
                                     sample, by_seed)
                by_repetition.append({**sample, **values})
                pooled[mode, count, agg, level].append((tags, values))
        for (_, _, _, level), batch in pooled.items():
            tags = batch[0][0]
            metrics = mean_of_metrics([m for _, m in batch])
            summary.extend({**tags, 'level': level, 'n_model_seeds': len(SEEDS), 'n_repetitions': len(batch),
                            'metric': k, 'seed_mean_oof': value} for k, value in metrics.items())
        print(f'Chunk count {subset}: {NEURAL[regime, config]}', flush=True)
    if seen != {(*model, subset) for model, subset in product(NEURAL, ('full', 'matched'))}:
        raise ValueError('Chunk-count analysis is missing paper configurations or subsets')
    out = destination / 'run_details/chunk_count'
    write_csv(out / 'oof_metrics_by_seed_repetition.csv', by_seed)
    write_csv(out / 'oof_seed_mean_by_repetition.csv', by_repetition)
    write_csv(out / 'metric_summary.csv', summary)
    lookup = {(r['training_subset'], model_key(r), r['windows'], r['aggregation'], r['level']): r['seed_mean_oof']
              for r in summary if r['window_comparison'] == 'common_4' and r['metric'] == 'balanced_accuracy'}
    return {name: (CHUNK_COLUMNS, [(label, *(
        ' / '.join(f'{lookup[subset, model, n, mode, level]:.3f}' for level in LEVELS)
        for n, mode in (('2', 'sampled'), ('3', 'sampled'), ('4', 'sampled'), ('4', 'all_complete'))))
        for model, label in NEURAL.items()]) for subset, name in (('full', '07_chunk_count_full'),
                                                               ('matched', 'S01_chunk_count_matched'))}


TITLES = {
    '07_chunk_count_full': ('Table 7. Sensitivity to neural input chunk count',
                           'Recording / participant balanced accuracy. All columns use the same 564 recordings '
                           'from 263 participants with at least four complete chunks per recording. Sampled '
                           'columns average the ten saved repetitions.'),
    '08_external_classical': ('Table 8. Classical external evaluation',
                              'October has 40 recordings from 39 participants. Dysarthria-only has 29 recordings '
                              'from 26 participants. Cells show mean ± run SD [95% CI].'),
    '09_external_neural': ('Table 9. Neural external evaluation',
                           'Cohorts and reporting match Table 8. A dagger marks a degenerate interval.'),
    '11_stroke_interview': ('Table 11. Sensitivity on independent stroke interviews',
                            'Ten participants with aphasia each contributed one interview. Mean detected is an '
                            'average count across the 15 fitted models. A dagger marks a degenerate interval.'),
    'S01_chunk_count_matched': ('Table S1. Sensitivity to neural input chunk count in the matched cohort',
                                'Recording / participant balanced accuracy on the common four-complete-chunk set '
                                'of 205 recordings from 104 participants.'),
    'S02_october_excluding_unresolved_classical': ('Table S2. Classical October evaluation excluding unresolved IDs',
                                                  '36 recordings from 35 participants. Cells show mean ± run SD [95% CI].'),
    'S03_october_excluding_unresolved_neural': ('Table S3. Neural October evaluation excluding unresolved IDs',
                                               '36 recordings from 35 participants. Cells show mean ± run SD [95% CI].'),
    'S04_recording_count_all': ('Table S4. One recording per participant',
                                'Participant-level balanced accuracy on the complete full test cohort.'),
    'S05_recording_count_common': ('Table S5. One, two, and all recordings on a common cohort',
                                   'Participant-level balanced accuracy on participants with at least two recordings.'),
}
