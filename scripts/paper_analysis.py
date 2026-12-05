"""Compute the paper's internal tables and sensitivity analyses from scored fits."""

import argparse
from itertools import combinations, product

import numpy as np
from scipy.stats import chi2_contingency

import paper_reference_metrics as reference
import paper_seed_bootstrap as bootstrap
import paper_tables as paper

WRITE = reference.write_csv
SCOPES = (('full_to_full', 'full', (774, 328)), ('full_to_matched', 'full', (310, 136)),
          ('matched_to_matched', 'matched', (310, 136)))
ACOUSTIC = tuple(m for m in paper.CLASSICAL if m[3] != 'metadata')
CHUNK_FLAML = ('Chunk-based FLAML', paper.ROOT / 'outputs/chunk_flaml', 'chunk_flaml', 'flaml_chunk')
WHOLE_CHUNK_PAIRS = (('CNN, whole recording (log-mel)', 'CNN, log-mel'),
                     ('SwishNet, whole recording (log-mel)', 'SwishNet, log-mel'),
                     ('MobileNetV3-Large, whole recording (log-mel)', 'MobileNetV3-Large, log-mel'))


def cohort_statistics(output):
    participants = list(paper.rows(paper.FOLDS / 'participants.csv'))
    recordings_by_subject = {}
    for recording in paper.rows(paper.FOLDS / 'recordings.csv'):
        recordings_by_subject.setdefault(recording['subject'], []).append(float(recording['duration_seconds']))
    sex = {r['subject']: r['sex'] for r in paper.rows(paper.FOLDS.parent / 'participant_sex.csv')}
    for participant in participants:
        participant['sex'] = sex[participant['subject']]
    comparisons, folds = [], []
    for subset, label in product(('full', 'matched'), ('0', '1')):
        cohort = [p for p in participants if p['label'] == label and
                  (subset == 'full' or p['matched_subset'] == 'True')]
        by_fold = [[p for p in cohort if int(p['base_fold']) == fold] for fold in range(1, 6)]
        for fold, selected in [('all', cohort), *enumerate(by_fold, 1)]:
            ages = [float(p['age_years']) for p in selected if p['age_years']]
            duration_total = sum(float(p['total_duration_seconds']) for p in selected)
            recordings = sum(int(p['n_recordings']) for p in selected)
            durations = [seconds for p in selected for seconds in recordings_by_subject[p['subject']]]
            folds.append(dict(subset=subset, label=label, base_fold=fold, participants=len(selected),
                              recordings=recordings, women=sum(p['sex'] == 'f' for p in selected),
                              missing_age=len(selected) - len(ages), age_mean=np.mean(ages),
                              age_sd=np.std(ages, ddof=1), mean_recording_duration=duration_total / recordings,
                              sd_recording_duration=np.std(durations, ddof=1),
                              mean_participant_duration=np.mean([float(p['mean_duration_seconds']) for p in selected]),
                              mean_recordings=np.mean([int(p['n_recordings']) for p in selected]),
                              sd_recordings=np.std([int(p['n_recordings']) for p in selected], ddof=1),
                              mean_noise_dbfs=np.mean([float(p['mean_noise_floor_proxy_dbfs']) for p in selected])))
        if subset == 'full':
            age_groups = [[float(p['age_years']) for p in group if p['age_years']] for group in by_fold]
            sex_counts = [[sum(p['sex'] == category for p in group) for category in ('m', 'f')] for group in by_fold]
            comparisons.extend([dict(label=label, variable='age', test='Welch ANOVA',
                                     p=welch_anova(age_groups)),
                                dict(label=label, variable='sex', test='Pearson chi-square',
                                     p=chi2_contingency(sex_counts, correction=False).pvalue)])
    WRITE(output / 'cohort_statistics.csv', folds)
    WRITE(output / 'fold_balance_tests.csv', comparisons)


def welch_anova(groups):
    from scipy.stats import f

    n = np.asarray([len(group) for group in groups])
    means = np.asarray([np.mean(group) for group in groups])
    weight = n / np.asarray([np.var(group, ddof=1) for group in groups])
    k = len(groups)
    term = np.sum((1 - weight / weight.sum()) ** 2 / (n - 1))
    statistic = (weight * (means - np.average(means, weights=weight)) ** 2).sum() / (k - 1)
    statistic /= 1 + 2 * (k - 2) * term / (k * k - 1)
    return f.sf(statistic, k - 1, (k * k - 1) / (3 * term))


def internal_metrics(output):
    metrics, draws, contrasts = [], {}, []
    whole_contrasts = []
    pairs = paper.FOLDS / 'matched_pairs.csv'
    for comparison, subset, counts in SCOPES:
        classical = [bootstrap.Arm(m, comparison, subset) for m in paper.CLASSICAL]
        neural = [bootstrap.Arm(m, comparison, subset) for m in paper.NEURAL]
        whole = [bootstrap.Arm(m, comparison, subset) for m in paper.WHOLE]
        chunk_flaml = [bootstrap.Arm(CHUNK_FLAML, comparison)] if comparison == 'full_to_full' else []
        bootstrap.score_cohort(comparison, [*classical, *neural, *whole, *chunk_flaml],
                              None if comparison == 'full_to_full' else pairs, metrics, draws, counts)
        by_name = {arm.model[0]: arm for arm in [*whole, *neural]}
        whole_tests = [(by_name[recording], by_name[chunk]) for recording, chunk in WHOLE_CHUNK_PAIRS]
        whole_contrasts.append((f'{comparison}_whole_minus_chunks', whole_tests, len(whole_tests)))
        if comparison == 'full_to_full':
            for name, arms in (('classical', classical), ('neural', neural)):
                tests = list(combinations(arms, 2))
                contrasts.append((f'{name}_full_to_full', tests, len(tests)))
            leading = [arm for arm in neural if arm.model[0] in ('CNN, log-mel', 'Wav2vec Base, full')]
            tests = [(arm, chunk_flaml[0]) for arm in leading]
            contrasts.append(('neural_minus_chunk_flaml', tests, len(tests)))
        cross = [(c, n) for c, n in product(classical, neural) if c.model in ACOUSTIC]
        contrasts.append((f'classical_minus_neural_{comparison}', cross, len(cross)))
    duration_tests = []
    for version in bootstrap.DURATIONS:
        cropped = [bootstrap.Arm(m, 'full_to_full', version=version) for m in ACOUSTIC]
        baseline = [bootstrap.Arm(m, f'uncropped_on_{version}_ids') for m in ACOUSTIC]
        eligible = {'15s': (769, 328), '20s': (749, 324), '30s': (668, 295)}[version]
        bootstrap.score_cohort(f'duration_{version}', [*cropped, *baseline], None, metrics, draws, eligible)
        duration_tests.extend(zip(cropped, baseline, strict=True))
    contrasts.append(('duration_crop_minus_uncropped', duration_tests, len(duration_tests)))
    WRITE(output / 'internal_metrics.csv', metrics)
    WRITE(output / 'paired_balanced_accuracy.csv', bootstrap.paired_results(contrasts, draws))
    WRITE(output / 'whole_recording_paired_balanced_accuracy.csv', bootstrap.paired_results(whole_contrasts, draws))


def recording_count(output):
    def predictions():
        for model in (*paper.CLASSICAL, *paper.NEURAL, *paper.WHOLE):
            _, root, family, config = model
            regime = ('classical' if family == 'classical' else 'full_encoder' if root == paper.FINE else
                      'whole_recording' if root == paper.WHOLE_ROOT else 'final_block_and_scratch')
            data = paper.seed_predictions(model)['full_to_full']
            for (subject, recording, fold, diagnosis), seeds in sorted(data.items()):
                for seed, probability in seeds.items():
                    yield ('full', 'full', 'full_to_full', regime, config, fold, seed,
                           recording, subject, diagnosis, probability)

    columns = ('version', 'training_subset', 'comparison', 'regime', 'configuration', 'fold', 'seed',
               'recording_id', 'participant_id', 'label', 'probability_aphasia')
    WRITE(output / 'predictions/internal_oof.csv', predictions(), columns)
    reference.MODEL_LABELS.update({('whole_recording', m[3]): m[0] for m in paper.WHOLE})
    for name, (columns, rows) in reference.recording_metrics(output, output).items():
        WRITE(output / f'{name}.csv', rows, columns)


def chunk_count(output):
    def predictions():
        for _, root, family, config in paper.NEURAL:
            regime = 'full_encoder' if root == paper.FINE else 'final_block_and_scratch'
            for subset in ('full', 'matched'):
                directory = root / family / subset / config
                paths = sorted(directory.glob('fold_*/*/chunk_bias_predictions.csv'))
                if len(paths) != len(reference.RUNS):
                    raise ValueError(f'Incomplete chunk-count predictions in {directory}')
                for path in paths:
                    for r in paper.rows(path):
                        yield (regime, config, subset, r['window_comparison'], r['windows'], r['aggregation'],
                               r['sampling_seed'], r['fold'], r['seed'], r['level'], r['file_name'], r['subject'],
                               r['label'], r['probability_aphasia'])

    columns = ('regime', 'configuration', 'training_subset', 'window_comparison', 'windows', 'aggregation',
               'sampling_seed', 'fold', 'seed', 'level', 'recording_id', 'participant_id', 'label', 'probability_aphasia')
    WRITE(output / 'predictions/chunk_count_oof.csv', predictions(), columns)
    for name, (columns, rows) in reference.chunk_metrics(output, output).items():
        WRITE(output / f'{name}.csv', rows, columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cohorts', 'internal', 'recording-count', 'chunk-count', 'shap', 'all'))
    args = parser.parse_args()
    output = paper.ROOT / 'outputs/paper'
    for stage, function in (('cohorts', cohort_statistics), ('internal', internal_metrics),
                            ('recording-count', recording_count), ('chunk-count', chunk_count)):
        if args.stage in (stage, 'all'):
            function(output)
    if args.stage in ('shap', 'all'):
        from rr_binary_report import shap_stage

        shap_stage(('full', *bootstrap.DURATIONS), paper.BASE)


if __name__ == '__main__':
    main()
