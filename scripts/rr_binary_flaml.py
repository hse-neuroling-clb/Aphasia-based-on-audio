"""Tune the frozen classical acoustic experiments with resumable FLAML searches."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
from filelock import FileLock
from flaml import AutoML, tune
from flaml.automl.model import (CatBoostEstimator, ExtraTreesEstimator, LGBMEstimator,
                                RandomForestEstimator, XGBoostLimitDepthEstimator,
                                XGBoostSklearnEstimator)
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from rr_binary_classical import SEEDS, fit_transform, labels, lookup, transform
from rr_binary_features import FEATURE_SETS, ROOT, cohort, load_blocks, matrix_for, rows, write_rows


VERSIONS = ('full', '15s', '20s', '30s')
SUBSETS = ('full', 'matched')
FOLDS = tuple(range(1, 6))
MAX_FEATURES = 2048
DESIGN_VERSION = 1
DEFAULT_OUTPUT = ROOT / 'outputs/classical'


class ForestSpace:
    def config2params(self, config):
        params = super().config2params(config)
        if not params['bootstrap']:
            params.pop('max_samples', None)
        if params.get('max_depth') == 0:
            params['max_depth'] = None
        return params


class Forest(ForestSpace, RandomForestEstimator):
    pass


class ExtraForest(ForestSpace, ExtraTreesEstimator):
    pass


class CatBoostSpace(CatBoostEstimator):
    @classmethod
    def search_space(cls, data_size, **kwargs):
        space = super().search_space(data_size, **kwargs)
        space.pop('early_stopping_rounds', None)
        return space

    def config2params(self, config):
        params = super().config2params(config)
        if params['bootstrap_type'] == 'Bayesian':
            params.pop('subsample', None)
        else:
            params.pop('bagging_temperature', None)
        return params


LEARNERS = {
    'lightgbm': LGBMEstimator, 'xgboost': XGBoostSklearnEstimator,
    'xgb_limitdepth': XGBoostLimitDepthEstimator, 'catboost': CatBoostSpace,
    'random_forest': Forest, 'extra_trees': ExtraForest,
}


def option(domain, initial=None, low_cost=None):
    result = {'domain': domain}
    if initial is not None:
        result['init_value'] = initial
    if low_cost is not None:
        result['low_cost_init_value'] = low_cost
    return result


def search_spaces():
    def log_int(low, high, initial):
        return option(tune.lograndint(low, high + 1), initial, low)

    def continuous(low, high, initial, log=False):
        return option((tune.loguniform if log else tune.uniform)(low, high), initial)

    rounds = log_int(16, 1024, 32)
    rate = continuous(.003, .5, .1, True)
    sampling = continuous(.2, 1., 1.)
    cfg = {'n_estimators': rounds, 'learning_rate': rate,
           'reg_alpha': continuous(1e-4, 1024., .001, True),
           'reg_lambda': continuous(1e-4, 1024., 1., True), 'random_state': option(SEEDS[0])}
    xgb = {**cfg, 'min_child_weight': continuous(.001, 128., 1., True),
           'subsample': sampling, 'colsample_bytree': continuous(.05, 1., 1.),
           'colsample_bylevel': continuous(.05, 1., 1.), 'gamma': continuous(1e-4, 10., .001, True)}
    forest = {'n_estimators': log_int(64, 1024, 96), 'max_leaves': log_int(4, 256, 32),
              'max_depth': option(tune.choice([0, *range(3, 33)]), 0),
              'min_samples_leaf': log_int(1, 32, 1), 'min_samples_split': log_int(2, 64, 2),
              'max_features': continuous(.05, 1., .25, True),
              'bootstrap': option(tune.choice([True, False]), True),
              'max_samples': continuous(.5, 1., 1.), 'criterion': option(tune.choice(['gini', 'entropy']), 'gini'),
              'random_state': option(SEEDS[0])}
    return {
        'lightgbm': {**cfg, 'num_leaves': log_int(4, 256, 16), 'min_child_samples': log_int(3, 64, 16),
                     'max_depth': option(tune.choice([-1, *range(2, 13)]), -1),
                     'log_max_bin': option(tune.choice([5, 6, 7, 8]), 7),
                     'subsample': sampling, 'subsample_freq': option(1),
                     'colsample_bytree': continuous(.2, 1., .8)},
        'xgboost': {**xgb, 'max_depth': option(0), 'max_leaves': log_int(4, 256, 16),
                    'grow_policy': option('lossguide'), 'tree_method': option('hist')},
        'xgb_limitdepth': {**xgb, 'max_depth': option(tune.randint(1, 9), 3),
                           'grow_policy': option('depthwise'), 'tree_method': option('hist')},
        'catboost': {'n_estimators': rounds, 'learning_rate': rate, 'depth': option(tune.randint(3, 11), 4),
                     'l2_leaf_reg': continuous(.01, 100., 3., True),
                     'random_strength': continuous(.001, 10., 1., True),
                     'rsm': continuous(.1, 1., .5), 'border_count': option(tune.choice([16, 32, 64, 128]), 32),
                     'bootstrap_type': option(tune.choice(['Bayesian', 'Bernoulli']), 'Bayesian'),
                     'bagging_temperature': continuous(0., 5., 1.), 'subsample': continuous(.5, 1., .8),
                     'allow_writing_files': option(False), 'random_seed': option(SEEDS[0])},
        'random_forest': forest,
        'extra_trees': {**forest, 'bootstrap': option(tune.choice([False, True]), False)},
    }


def dump_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def cell_path(output, cell):
    version, subset, group, fold = cell
    return output / 'search' / version / subset / group / f'fold_{fold}'


def cell_key(cell):
    return '/'.join(map(str, cell))


def search_arrays(path, version, subset, fold, x, names):
    inputs = path / 'train_validation.npz'
    if inputs.is_file():
        return
    directory = cohort(version) / f'fold_{fold}' / subset
    train, val = (rows(directory / f'{role}.csv') for role in ('train', 'val'))
    train_people, val_people = ({r['subject'] for r in records} for records in (train, val))
    if train_people & val_people:
        raise ValueError(f'Participant overlap in {directory}')
    y_train, y_val = labels(train), labels(val)
    x_train, x_val = (x[lookup(records, names)] for records in (train, val))
    medians, columns = fit_transform(x_train, y_train, MAX_FEATURES)
    temporary = path / 'train_validation.partial.npz'
    np.savez(temporary, train=transform(x_train, medians, columns),
             validation=transform(x_val, medians, columns), y_train=y_train, y_validation=y_val)
    temporary.replace(inputs)
    dump_json(path / 'inputs.json', {'training_recordings': len(train), 'validation_recordings': len(val),
              **{role + '_manifest_sha256': hashlib.sha256((directory / f'{role}.csv').read_bytes()).hexdigest()
                 for role in ('train', 'val')}})


def validation_loss(x_val, y_val, estimator, *_):
    return validation_objective(y_val, estimator.predict_proba(x_val)[:, 1], estimator)


def validation_objective(y, probability, estimator):
    ba = float(balanced_accuracy_score(y, probability > .5))
    auc = float(roc_auc_score(y, probability))
    n0, n1 = np.bincount(y, minlength=2)
    loss = 1. - ba + (1. - auc) / (4 * n0 * n1)
    model = estimator.estimator
    if hasattr(model, 'get_booster'):
        effective = model.get_booster().num_boosted_rounds()
    else:
        effective = getattr(model, 'tree_count_', None) or getattr(model, 'n_estimators_', None)
        effective = effective or getattr(model, 'n_estimators', None)
    return loss, {'balanced_accuracy': ba, 'auroc': auc, 'effective_trees': int(effective)}


def logs(path):
    results = []
    for file in sorted(path.glob('*.jsonl')):
        text = file.read_bytes()
        for line in text.splitlines(keepends=True):
            if not line.endswith(b'\n'):
                continue
            row = json.loads(line)
            if 'learner' in row:
                results.append(dict(row, log_file=file.name))
    return results


def trial_rank(row):
    metric = row['logged_metric']
    phase = row['log_file'].split('-', 1)[0]
    phase_order = 0 if phase == 'warmup' else 1 if phase == 'main' else 2
    return (-metric['balanced_accuracy'], -metric['auroc'], row['learner'], phase_order,
            row['log_file'], row['record_id'])


def by_learner(records):
    groups = defaultdict(list)
    seen = set()
    for row in sorted(records, key=trial_rank):
        effective = {**row['config'], 'n_estimators': row['logged_metric']['effective_trees']}
        effective.pop('FLAML_sample_size', None)
        comparable = effective.copy()
        if row['learner'] in ('random_forest', 'extra_trees') and not comparable['bootstrap']:
            comparable.pop('max_samples', None)
        if row['learner'] == 'catboost':
            ignored = 'subsample' if comparable['bootstrap_type'] == 'Bayesian' else 'bagging_temperature'
            comparable.pop(ignored, None)
        key = row['learner'], json.dumps(comparable, sort_keys=True)
        if key not in seen:
            groups[row['learner']].append(dict(row, effective_config=effective))
            seen.add(key)
    return groups


def completed_seconds(records, prefix):
    elapsed = defaultdict(float)
    for row in records:
        if row['log_file'].startswith(prefix + '-'):
            elapsed[row['log_file']] = max(elapsed[row['log_file']], row['wall_clock_time'])
    return sum(elapsed.values())


def session(path, phase, data, settings, learners, budget, starts, round_robin=False, iterations=None,
            metric=validation_loss):
    attempt = len(list(path.glob(f'{phase}-*.jsonl'))) + 1
    log = path / f'{phase}-{attempt:03d}.jsonl'
    automl = AutoML()
    for name in learners:
        automl.add_learner(learner_name=name, learner_class=LEARNERS[name])
    automl.fit(X_train=data['train'], y_train=data['y_train'], X_val=data['validation'], y_val=data['y_validation'],
               task='classification', metric=metric, eval_method='holdout',
               estimator_list=list(learners), custom_hp=search_spaces(), starting_points=starts or 'static',
               learner_selector='roundrobin' if round_robin else 'sample', time_budget=budget, max_iter=iterations,
               n_jobs=settings['threads'], seed=SEEDS[0], sample=False, auto_augment=False, skip_transform=True,
               retrain_full=False, early_stop=False, log_type='all', log_file_name=str(log), verbose=1,
               fit_kwargs_by_estimator={'catboost': {'use_best_model': False}},
               **({'sample_weight': data['sample_weight']} if 'sample_weight' in data else {}))


def search_cell(output, cell, settings, metric=validation_loss):
    warnings.filterwarnings('ignore', message='X does not have valid feature names')
    path = cell_path(output, cell)
    done = path / 'selection.json'
    with FileLock(path / '.cell.lock', timeout=0):
        groups = by_learner(logs(path))
        if done.exists() and all(len(groups.get(name, [])) >= settings['min_trials'] for name in LEARNERS):
            return cell
        print(f'Search started {cell_key(cell)}', flush=True)
        with np.load(path / 'train_validation.npz', allow_pickle=False) as values:
            data = {key: values[key] for key in values.files}
        for phase in ('warmup', 'main'):
            marker = path / f'{phase}.json'
            if marker.exists():
                continue
            history = logs(path)
            starts = {name: group[0]['effective_config'] for name, group in by_learner(history).items()}
            trial_cap = settings[f'{phase}_trials']
            elapsed = 0.
            previous_trials = sum(r['log_file'].startswith(phase + '-') for r in history)
            if previous_trials > trial_cap:
                raise ValueError(f'{cell_key(cell)} has more than {trial_cap} recorded {phase} trials')
            while previous_trials < trial_cap:
                started = time.perf_counter()
                session(path, phase, data, settings, tuple(LEARNERS), -1, starts,
                        round_robin=phase == 'warmup', iterations=trial_cap - previous_trials, metric=metric)
                elapsed += time.perf_counter() - started
                resumed = logs(path)
                total = sum(r['log_file'].startswith(phase + '-') for r in resumed)
                if total <= previous_trials or total > trial_cap:
                    raise RuntimeError(f'{cell_key(cell)} cannot reach exactly {trial_cap} completed {phase} trials')
                previous_trials = total
                starts = {key: values[0]['effective_config'] for key, values in by_learner(resumed).items()}
            current = logs(path)
            count = sum(r['log_file'].startswith(phase + '-') for r in current)
            dump_json(marker, {'trial_budget': trial_cap, 'trials': count, 'last_session_wall_seconds': elapsed,
                               'completed_trial_seconds': completed_seconds(current, phase)})
        repeat_limit = 4
        for name in LEARNERS:
            phase = f'coverage_{name}'
            while True:
                prior = by_learner(logs(path)).get(name, [])
                if len(prior) >= settings['min_trials']:
                    break
                attempt = len(list(path.glob(f'{phase}-*.jsonl')))
                if attempt >= repeat_limit:
                    raise RuntimeError(f'{cell_key(cell)} exhausted coverage attempts for {name}: {len(prior)} configurations')
                starts = {name: [r['effective_config'] for r in prior[:min(len(prior), 3)]]} if prior else None
                session(path, phase, data, settings, (name,), settings['coverage_seconds'] * (1 + attempt), starts,
                        metric=metric)
        history = logs(path)
        groups = by_learner(history)
        best = sorted((group[0] for group in groups.values()), key=trial_rank)
        write_rows(path / 'history.csv', [
            {'family': r['learner'], 'log_file': r['log_file'], 'trial': r['record_id'],
             'elapsed_seconds': r['trial_time'], **r['logged_metric'],
             'parameters': json.dumps(r['config'], sort_keys=True)} for r in history])
        dump_json(done, {'cell': list(cell), 'winner': best[0]['learner'], 'family_winners': best,
                         'successful_trials': dict(Counter(r['learner'] for r in history)),
                         'distinct_configurations': {k: len(v) for k, v in groups.items()}})
        print(f'Search completed {cell_key(cell)}: {best[0]["learner"]}, {len(history)} trials', flush=True)
    return cell


def tuned_estimator(config, family, seed, threads):
    learner = LEARNERS[family]('binary', n_jobs=threads, **config)
    parameter = 'random_seed' if family == 'catboost' else 'random_state'
    learner.params[parameter] = seed
    return learner.estimator_class(**learner.params)


def fit_winner(config, family, seed, x, y, threads, sample_weight=None):
    model = tuned_estimator(config, family, seed, threads)
    if sample_weight is None:
        model.fit(x, y)
    else:
        model.fit(x, y, sample_weight=sample_weight)
    return model


def optimize(args, settings):
    pending = []
    for version in args.versions:
        jobs = [(version, subset, group, fold) for group in args.groups for subset in args.subsets for fold in args.folds
                if not (cell_path(args.output, (version, subset, group, fold)) / 'selection.json').exists()]
        if not jobs:
            continue
        filenames, blocks = load_blocks(version)
        index = {name: i for i, name in enumerate(filenames)}
        for group in args.groups:
            cases = [c for c in jobs if c[2] == group]
            if not cases:
                continue
            x, _ = matrix_for(blocks, group)
            for cell in cases:
                path = cell_path(args.output, cell)
                path.mkdir(parents=True, exist_ok=True)
                _, subset, _, fold = cell
                search_arrays(path, version, subset, fold, x, index)
                pending.append(cell)
    print(f'{len(pending)} searches queued using {args.jobs} workers', flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(search_cell, args.output, cell, settings): cell for cell in pending}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append(f'{cell_key(futures[future])}: {exc}')
                print(f'Search failed {failures[-1]}', flush=True)
    if failures:
        raise RuntimeError('\n'.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--versions', nargs='+', choices=VERSIONS, default=VERSIONS)
    parser.add_argument('--subsets', nargs='+', choices=SUBSETS, default=SUBSETS)
    parser.add_argument('--groups', nargs='+', choices=FEATURE_SETS, default=FEATURE_SETS)
    parser.add_argument('--folds', nargs='+', type=int, choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if min(args.jobs, args.threads) < 1:
        parser.error('Jobs and threads must be positive')
    settings = dict(threads=args.threads,
                    warmup_trials=150, main_trials=800, min_trials=24, coverage_seconds=90,
                    design_version=DESIGN_VERSION, max_features=MAX_FEATURES, seeds=list(SEEDS))
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / '.optimization.lock', timeout=0):
        protocol = args.output / 'optimization_protocol.json'
        if protocol.exists() and json.loads(protocol.read_text(encoding='utf-8')) != settings:
            raise ValueError(f'Existing search uses a different protocol: {protocol}')
        dump_json(protocol, settings)
        optimize(args, settings)


if __name__ == '__main__':
    main()
