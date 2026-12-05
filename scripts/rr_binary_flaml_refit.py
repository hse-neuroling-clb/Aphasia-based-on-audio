"""Refit the FLAML choices and score the frozen test and external cohorts."""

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
from rr_binary_features import FEATURE_SETS, RESULTS, load_blocks, matrix_for, rows, write_rows
from rr_binary_flaml import DEFAULT_OUTPUT, FOLDS, LEARNERS, MAX_FEATURES, SUBSETS, VERSIONS
from rr_binary_flaml import cell_key, cell_path, dump_json, fit_winner, search_cell


def refit_cell(output, cell, matrix, names, columns, threads):
    version, subset, group, fold = cell
    selection = cell_path(output, cell) / 'selection.json'
    selected = json.loads(selection.read_bytes())
    if {r['learner'] for r in selected['family_winners']} != set(LEARNERS):
        raise ValueError(f'Incomplete search {cell_key(cell)}')
    directory = output / 'classical' / version / subset / group / f'fold_{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'complete.json'
    digest = sha256(selection.read_bytes()).hexdigest()
    with FileLock(directory / '.fit.lock', timeout=0):
        if done.exists():
            if json.loads(done.read_bytes())['selection_sha256'] != digest:
                raise ValueError(f'Existing refit uses different search results: {cell_key(cell)}')
            return
        split = split_rows(version, fold, subset)
        fit_records = split['train'] + split['val']
        x_fit = matrix[lookup(fit_records, names)]
        y_fit = labels(fit_records)
        medians, indices = fit_transform(x_fit, y_fit, MAX_FEATURES)
        x_fit = transform(x_fit, medians, indices)
        test = split['test']
        views = {'full_to_full' if subset == 'full' else 'matched_to_matched': test}
        if subset == 'full':
            views['full_to_matched'] = [r for r in test if r['matched_subset'] == 'True']
            if version == 'full':
                for duration in VERSIONS[1:]:
                    views[f'uncropped_on_{duration}_ids'] = split_rows(duration, fold, 'original_full')['test']
                views['external_dysarthria_only'] = [
                    dict(file_name=r['file_name'], subject=r['subject'], label='0')
                    for r in rows(ROOT / 'report/old_binary_split_audit/confirmed_label_errors.csv')]
        test_matrices = {view: transform(matrix[lookup(records, names)], medians, indices)
                         for view, records in views.items() if records}
        outputs, scores = [], []
        for winner in selected['family_winners']:
            family = winner['learner']
            is_winner = family == selected['winner']
            for seed in SEEDS:
                checkpoint = directory / f'{family}_{seed}.joblib'
                if checkpoint.exists():
                    bundle = joblib.load(checkpoint)
                    if bundle['selection_sha256'] != digest:
                        raise ValueError(f'Existing checkpoint uses different search results: {checkpoint}')
                    model = bundle['estimator']
                else:
                    model = fit_winner(winner['effective_config'], family, seed, x_fit, y_fit, threads)
                    temporary = checkpoint.with_suffix('.partial')
                    joblib.dump(dict(estimator=model, medians=medians, columns=indices, column_names=columns[indices],
                                     selected=is_winner, selection_sha256=digest, version=version, feature_set=group),
                                temporary, compress=3)
                    temporary.replace(checkpoint)
                for view, matrix_view in test_matrices.items():
                    predictions, results = evaluation(views[view], model.predict_proba(matrix_view)[:, 1],
                        version=version, subset=subset, feature_set=group, comparison=view, family=family,
                        validation_winner=is_winner, fold=fold, seed=seed)
                    outputs.extend(predictions)
                    scores.extend(results)
        write_rows(directory / 'predictions.csv', outputs)
        write_rows(directory / 'metrics.csv', scores)
        write_rows(directory / 'validation_search.csv', [
            {'family': r['learner'], 'trial': r['record_id'], **r['logged_metric'], 'log_file': r['log_file'],
             'parameters': json.dumps(r['effective_config'], sort_keys=True)} for r in selected['family_winners']])
        dump_json(done, {'selection_sha256': digest, 'max_features': MAX_FEATURES, 'winning_family': selected['winner']})
    print(f'Refit and scored {cell_key(cell)}: {selected["winner"]}', flush=True)


def refit(args):
    from rr_binary_report import aggregate, result_rows

    protocol = json.loads((args.output / 'optimization_protocol.json').read_bytes())
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for version in args.versions:
            files, blocks = load_blocks(version)
            names = {name: i for i, name in enumerate(files)}
            for group in args.groups:
                x, columns = matrix_for(blocks, group)
                cases = [(version, subset, group, fold) for subset in args.subsets for fold in args.folds]
                for case in cases:
                    search_cell(args.output, case, protocol)
                jobs = [pool.submit(refit_cell, args.output, case, x, names, columns, args.threads) for case in cases]
                for job in jobs:
                    job.result()
    detail = result_rows(args.output)
    write_rows(args.output / 'metrics_by_run.csv', detail)
    write_rows(args.output / 'metric_summary.csv', aggregate(detail))


def external_predictions(output):
    from rr_binary_external import classical
    import rr_binary_external as external

    external.RESULTS = output
    for name, folder in (('october', RESULTS / 'external_october'),
                         ('stroke_interview', RESULTS / 'external_stroke_interview')):
        records = rows(folder / 'recordings.csv')
        cache = folder
        eligible = None if name == 'october' else {
            r['subject']: int(r['test_fold']) for r in records if r['test_fold']}
        predictions, metrics = [], []
        independent = {r['file_name'] for r in records if name == 'october' or r['evaluation'] == 'independent'}
        for heldout, p, tags in classical(records, cache_dir=cache, validation_only=True, eligible_folds=eligible):
            keep = np.array([r['file_name'] in independent for r in heldout])
            if keep.any():
                p_rows, m_rows = evaluation([r for r, use in zip(heldout, keep, strict=True) if use], p[keep],
                                            **tags, comparison=name)
                predictions.extend(p_rows)
                metrics.extend(m_rows)
        destination = output / 'external' / name
        write_rows(destination / 'predictions.csv', predictions)
        write_rows(destination / 'metrics_by_run.csv', metrics)
        print(f'Scored {name} with the tuned classical models', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('refit', 'external'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--versions', nargs='+', choices=VERSIONS, default=VERSIONS)
    parser.add_argument('--subsets', nargs='+', choices=SUBSETS, default=SUBSETS)
    parser.add_argument('--groups', nargs='+', choices=FEATURE_SETS, default=FEATURE_SETS)
    parser.add_argument('--folds', nargs='+', type=int, choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='X does not have valid feature names')
    with FileLock(args.output / '.refit.lock', timeout=0):
        if args.stage == 'refit':
            refit(args)
        else:
            external_predictions(args.output)


if __name__ == '__main__':
    main()
