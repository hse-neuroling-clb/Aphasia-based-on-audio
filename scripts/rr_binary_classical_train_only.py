"""Re-evaluate the frozen full-recording classical configurations with training-only fits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
from filelock import FileLock

from rr_binary_classical import SEEDS, evaluation, fit_transform, labels, lookup, split_rows, transform
from rr_binary_features import FEATURE_SETS, RESULTS, ROOT, cohort, load_blocks, matrix_for, rows, write_rows


FOLDS = tuple(range(1, 6))
SUBSETS = ('full', 'matched')
COMPARISONS = {'full': ('full_to_full', 'full_to_matched'),
               'matched': ('matched_to_matched',)}
LEVELS = ('recording', 'participant')


def fit_estimator(model, family, x_train, y_train, x_val, y_val, patience):
    eval_set = [(x_val, y_val)]
    if family == 'lightgbm':
        from lightgbm import early_stopping
        model.fit(x_train, y_train, eval_set=eval_set, eval_metric='binary_logloss',
                  callbacks=[early_stopping(patience, verbose=False)])
        return model, model.best_iteration_
    if family in ('xgboost', 'xgb_limitdepth'):
        model.set_params(eval_metric='logloss', early_stopping_rounds=patience)
        model.fit(x_train, y_train, eval_set=eval_set, verbose=False)
        return model, model.best_iteration + 1
    if family == 'catboost':
        model.fit(x_train, y_train, eval_set=eval_set, early_stopping_rounds=patience, use_best_model=True)
        return model, model.tree_count_
    model.fit(x_train, y_train)
    return model, model.n_estimators


def run_fold(output, subset, group, fold, x, names, column_names, patience, flaml_source, threads=2):
    from rr_binary_flaml import cell_path, tuned_estimator

    reference = flaml_source / 'classical' / 'full' / subset / group / f'fold_{fold}'
    directory = output / 'classical' / 'full' / subset / group / f'fold_{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    prior = json.loads((reference / 'complete.json').read_text(encoding='utf-8'))
    selection_path = cell_path(flaml_source, ('full', subset, group, fold)) / 'selection.json'
    selection_bytes = selection_path.read_bytes()
    if sha256(selection_bytes).hexdigest() != prior['selection_sha256']:
        raise ValueError(f'Train + validation refit uses a different selection: {reference}')
    selected = json.loads(selection_bytes)
    family = selected['winner']
    winner = next(r for r in selected['family_winners'] if r['learner'] == family)
    trial, tuned = winner['record_id'], winner['effective_config']
    settings = dict(family=family, trial=trial, max_features=prior['max_features'],
                    early_stopping_rounds=patience, fit_split='train',
                    selection_sha256=prior['selection_sha256'], trial_log=winner['log_file'],
                    parameters=tuned, threads=threads, validation_objective='binary_logloss')
    done = directory / 'complete.json'
    if done.exists():
        if json.loads(done.read_text(encoding='utf-8')) != settings:
            raise ValueError(f'Run settings changed for {directory}')
        return

    split = split_rows('full', fold, subset)
    train, val, test = (split[role] for role in ('train', 'val', 'test'))
    train_x, val_x = (x[lookup(records, names)] for records in (train, val))
    y_train, y_val = labels(train), labels(val)
    medians, columns = fit_transform(train_x, y_train, settings['max_features'])
    x_train, x_val = (transform(block, medians, columns) for block in (train_x, val_x))
    x_test = transform(x[lookup(test, names)], medians, columns)
    masks = {COMPARISONS[subset][0]: np.ones(len(test), dtype=bool)}
    if subset == 'full':
        masks['full_to_matched'] = np.array([r['matched_subset'] == 'True' for r in test])

    predictions, metrics, fits = [], [], []
    for seed in SEEDS:
        checkpoint = directory / f'{family}_{seed}.joblib'
        if checkpoint.exists():
            saved = joblib.load(checkpoint)
            if saved['fit_settings'] != settings:
                raise ValueError(f'Train-only checkpoint uses different settings: {checkpoint}')
            model, trees = saved['estimator'], saved['effective_trees']
        else:
            estimator = tuned_estimator(tuned, family, seed, threads)
            model, trees = fit_estimator(estimator, family, x_train, y_train, x_val, y_val, patience)
            bundle = {'estimator': model, 'medians': medians, 'columns': columns,
                      'column_names': column_names[columns]}
            bundle.update(fit_settings=settings, effective_trees=trees, selected=True)
            temporary = checkpoint.with_suffix('.partial')
            joblib.dump(bundle, temporary, compress=3)
            temporary.replace(checkpoint)
        p = model.predict_proba(x_test)[:, 1]
        tags = dict(version='full', subset=subset, feature_set=group, family=family,
                    validation_winner=True, fold=fold, seed=seed)
        fits.append({**tags, 'trial': trial, 'fit_recordings': len(train), 'validation_recordings': len(val),
                     'test_recordings': len(test), 'early_stopped_learner': family not in ('random_forest', 'extra_trees'),
                     'effective_trees': trees, 'configured_tree_limit': model.get_params().get('n_estimators') or
                     model.get_params().get('iterations')})
        for comparison, mask in masks.items():
            test_records = [r for r, keep in zip(test, mask, strict=True) if keep]
            prob_rows, metric_rows = evaluation(test_records, p[mask], **tags, comparison=comparison)
            predictions.extend(prob_rows)
            metrics.extend(metric_rows)
    write_rows(directory / 'predictions.csv', predictions)
    write_rows(directory / 'metrics.csv', metrics)
    write_rows(directory / 'fits.csv', fits)
    temporary = done.with_suffix('.partial')
    temporary.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    temporary.replace(done)
    print(f'{subset}/{group}/fold_{fold}: {family}, effective trees {[r["effective_trees"] for r in fits]}', flush=True)


def pooled_metrics(labels, probability, owner, weights, bootstrap):
    counts = np.bincount(owner)
    participant = np.zeros((len(counts), probability.shape[1]))
    np.add.at(participant, owner, probability)
    participant /= counts[:, None]
    inputs = ((labels[owner], probability, owner), (labels, participant, np.arange(len(labels))))
    return {level: np.mean([bootstrap.weighted_metrics(y, p, weights, index) for p in by_seed.T], axis=0)
            for level, (y, by_seed, index) in zip(LEVELS, inputs, strict=True)}


def make_report(output, feature_sets, baseline):
    import paper_seed_bootstrap as bootstrap
    import paper_tables as paper

    labels_by_feature = {m[3]: m[0] for m in paper.CLASSICAL if m[3] in feature_sets}
    pairs = cohort('full') / 'matched_pairs.csv'
    stats, fit_rows, run_rows, render = [], [], [], []
    for subset in SUBSETS:
        for group in feature_sets:
            tag = labels_by_feature[group]
            for fold in FOLDS:
                path = output / 'classical' / 'full' / subset / group / f'fold_{fold}'
                fit_rows.extend(rows(path / 'fits.csv'))
                run_rows.extend(rows(path / 'metrics.csv'))
            new = paper.seed_predictions((tag, output, 'classical', group), subset)
            old = paper.seed_predictions((tag, baseline, 'classical', group), subset)
            for comparison in COMPARISONS[subset]:
                if new[comparison].keys() != old[comparison].keys():
                    raise ValueError(f'Original and training-only test sets differ for {group}/{comparison}')
                data = (new[comparison], old[comparison])
                by_seed = [{key: scores[str(seed)] for key, scores in items.items()} for items in data for seed in SEEDS]
                subjects, owner, folds, y, probability = paper.arrange(by_seed)
                weights = paper.bootstrap_weights(subjects, folds, y, draws=bootstrap.DRAWS,
                                                 seed=bootstrap.BOOTSTRAP_SEED,
                                                 pairs_path=pairs if comparison.endswith('_matched') else None)
                train_scores, original_scores = (
                    pooled_metrics(y, probability[:, section], owner, weights, bootstrap)
                    for section in (slice(0, len(SEEDS)), slice(len(SEEDS), None))
                )
                for level in LEVELS:
                    draws = (train_scores[level], original_scores[level],
                             train_scores[level] - original_scores[level])
                    summaries = [bootstrap.interval(value)[:3] for value in draws]
                    if baseline != RESULTS:
                        _, adjusted_low, adjusted_high, _ = bootstrap.interval(draws[-1], .025 / len(feature_sets))
                    for i, metric in enumerate(bootstrap.METRICS):
                        row = dict(comparison=comparison, feature_set=tag, level=level, metric=metric,
                                   recordings=len(owner), participants=len(subjects))
                        for method, interval in zip(('train_only', 'train_val', 'paired_difference'), summaries, strict=True):
                            row.update({f'{method}_{name}': a[i] for name, a in
                                        zip(('estimate', 'ci_lower', 'ci_upper'), interval, strict=True)})
                        if baseline != RESULTS:
                            row.update(paired_difference_adjusted_ci_lower=adjusted_low[i],
                                       paired_difference_adjusted_ci_upper=adjusted_high[i])
                        stats.append(row)
                        if metric == 'balanced_accuracy':
                            render.append(row)
            print(f'Pooled metrics and paired intervals: {subset}/{group}', flush=True)
    write_rows(output / 'fits_by_fold_seed.csv', fit_rows)
    write_rows(output / 'metrics_by_fold_seed.csv', run_rows)
    write_rows(output / 'oof_metric_comparison.csv', stats)
    lines = ['# Classical models fitted on training data only', '',
             'Scores pool held-out folds separately by model seed and then average the seed metrics. '
             'Intervals use the same 20,000 participant or matched-pair bootstrap draws in both conditions. '
             'Paired differences are train only minus train plus validation.', '']
    if baseline != RESULTS:
        lines.extend(('Both conditions use the same locked recording-level FLAML search selections. '
                      'The CSV reports ordinary and Bonferroni-adjusted intervals for the paired differences. '
                      'Adjustment covers the six feature-set contrasts within each comparison, level, and metric.', ''))
    for comparisons in COMPARISONS.values():
        for comparison in comparisons:
            lines.extend((f'## {comparison.replace("_", " ").title()}', '',
                          '| Feature set | Level | Train only BA | Train + validation BA | Paired difference, pp (95% CI) |',
                          '| --- | --- | ---: | ---: | ---: |'))
            for r in render:
                if r['comparison'] == comparison:
                    point, lo, hi = (100 * r[f'paired_difference_{k}'] for k in ('estimate', 'ci_lower', 'ci_upper'))
                    lines.append(f"| {r['feature_set']} | {r['level']} | {r['train_only_estimate']:.3f} | "
                                 f"{r['train_val_estimate']:.3f} | {point:+.2f} ({lo:+.2f}, {hi:+.2f}) |")
            lines.append('')
    (output / 'TABLES.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/train_only')
    parser.add_argument('--groups', nargs='+', choices=FEATURE_SETS, default=FEATURE_SETS)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2, help='CPU threads per FLAML-selected estimator')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--flaml-source', type=Path, required=True, help='Completed FLAML search and refit directory')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if min(args.jobs, args.patience, args.threads) < 1:
        parser.error('Jobs, threads and patience must be positive')
    if args.flaml_source is not None and args.flaml_source.resolve() == args.output.resolve():
        parser.error('Use a separate output directory for train-only fits')
    warnings.filterwarnings('ignore', message='X does not have valid feature names')
    args.output.mkdir(parents=True, exist_ok=True)
    groups = tuple(dict.fromkeys(args.groups))
    with FileLock(args.output / '.run.lock', timeout=0):
        if not args.report_only:
            filenames, blocks = load_blocks('full')
            names = {file_name: i for i, file_name in enumerate(filenames)}
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for group in groups:
                    x, columns = matrix_for(blocks, group)
                    futures = [pool.submit(run_fold, args.output, subset, group, fold, x, names, columns, args.patience,
                                           args.flaml_source, args.threads)
                               for subset in SUBSETS for fold in FOLDS]
                    for job in futures:
                        job.result()
        make_report(args.output, groups, args.flaml_source)


if __name__ == '__main__':
    main()
