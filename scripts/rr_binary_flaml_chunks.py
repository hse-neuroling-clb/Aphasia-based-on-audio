"""Train FLAML on the frozen full-cohort deep-learning chunks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

from filelock import FileLock
import joblib
import numpy as np
import torch

from rr_binary_classical import SEEDS, evaluation, labels, metrics, split_rows
from rr_binary_deep import CHUNK
from rr_binary_features import RESULTS, ROOT, cohort, rows, write_rows
import rr_binary_flaml as fixed_flaml


FRONTENDS = ('mfcc', 'mfcc_logmel')
FOLDS = tuple(range(1, 6))
DRAWS = 20_000
BOOTSTRAP_SEED = 42


def features():
    columns, shared = [], None
    for frontend in FRONTENDS:
        path = RESULTS / 'deep/inputs' / f'{frontend}-10s.pt'
        data = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        entries = data['entries']
        if shared is not None and entries != shared:
            raise ValueError('MFCC and log-mel chunk caches do not describe the same chunks')
        shared = entries
        blocks = []
        for block in data['chunks'].split(128):
            values = block.float()
            blocks.append(torch.cat((values.mean(dim=2), values.std(dim=2, unbiased=False)), dim=1).numpy())
        columns.append(np.concatenate(blocks))
    x = np.concatenate(columns, axis=1)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite acoustic summaries')
    by_file = defaultdict(list)
    for i, item in enumerate(shared):
        by_file[item['file_name']].append(i)
    return x, shared, by_file


def chunk_indices(records, by_file, entries):
    indices = []
    for record in records:
        for i in by_file[record['file_name']]:
            if (entries[i]['subject'], entries[i]['label']) != (record['subject'], int(record['label'])):
                raise ValueError('Chunk cache and frozen split metadata disagree')
            indices.append(i)
        if not by_file[record['file_name']]:
            raise ValueError('Recording missing from the deep-learning chunk cache')
    return np.asarray(indices)


def recording_probabilities(chunk_probabilities, sizes):
    return np.add.reduceat(chunk_probabilities, np.r_[0, np.cumsum(sizes[:-1])]) / sizes


def chunk_identity(row):
    return (row['file_name'], row['subject'], int(row['label']), int(row['start_sample']),
            int(row['end_sample']), str(row['full_chunk']))


def verify_test_chunks(fold, test_index, entries):
    path = ROOT / 'outputs/neural/full_encoder/deep/full/wav2vec2_base' / f'fold_{fold}/42/chunks.csv'
    dl = {chunk_identity(r) for r in rows(path) if r['comparison'] == 'test'}
    selected = {chunk_identity(entries[i]) for i in test_index}
    if dl != selected or len(selected) != len(test_index):
        raise ValueError(f'Fold {fold} chunk coverage differs from the saved DL test coverage')
    for _, _, _, start, end, full in selected:
        if start % CHUNK or end <= start or (full == 'True') != (end - start == CHUNK):
            raise ValueError(f'Invalid 10-second chunk definition in fold {fold}')


def save_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def select_fixed(directory, fold, x, y, ti, vi, weight, val, val_sizes, settings):
    cell = ('full', 'full', 'mfcc_logmel', fold)
    path = fixed_flaml.cell_path(directory, cell)
    path.mkdir(parents=True, exist_ok=True)
    inputs = path / 'train_validation.npz'
    if not inputs.exists():
        temporary = path / 'train_validation.partial.npz'
        np.savez(temporary, train=x[ti], y_train=y[ti], validation=x[vi], y_validation=y[vi],
                 sample_weight=weight)
        temporary.replace(inputs)
    val_labels = labels(val)
    expected_order = np.repeat(val_labels, val_sizes)

    def metric(x_val, y_val, estimator, *_):
        if not np.array_equal(y_val, expected_order):
            raise ValueError('FLAML changed the ordering of the validation chunks')
        probability = recording_probabilities(estimator.predict_proba(x_val)[:, 1], val_sizes)
        return fixed_flaml.validation_objective(val_labels, probability, estimator)

    fixed_flaml.search_cell(directory, cell, settings, metric)
    winner = json.loads((path / 'selection.json').read_bytes())['family_winners'][0]
    return {'learner': winner['learner'], 'flaml_config': winner['effective_config'],
            'validation_search_metrics': winner['logged_metric'], 'settings': settings}


def run_fold(fold, x, entries, by_file, directory, settings):
    out = directory / f'fold_{fold}'
    out.mkdir(exist_ok=True)
    done = out / 'complete.json'
    if done.exists():
        if json.loads(done.read_text(encoding='utf-8'))['settings'] != settings:
            raise ValueError(f'Existing fold uses different settings: {done}')
        return
    split_dir = cohort('full') / f'fold_{fold}' / 'full'
    train, val = (rows(split_dir / f'{role}.csv') for role in ('train', 'val'))
    if {r['subject'] for r in train} & {r['subject'] for r in val}:
        raise ValueError(f'Participant overlap in fold {fold}')
    ti, vi = (chunk_indices(group, by_file, entries) for group in (train, val))
    y = np.asarray([r['label'] for r in entries])
    n_by_class = Counter(labels(train))
    weight = np.array([1 / (n_by_class[y[i]] * len(by_file[entries[i]['file_name']])) for i in ti])
    weight /= weight.mean()
    val_sizes = np.array([len(by_file[r['file_name']]) for r in val])
    print(f'Fold {fold}: {len(ti)} train and {len(vi)} validation chunks', flush=True)
    config = select_fixed(directory, fold, x, y, ti, vi, weight, val, val_sizes, settings)
    save_json(out / 'selection.json', config)
    test = split_rows('full', fold, 'full')['test']
    ei = chunk_indices(test, by_file, entries)
    verify_test_chunks(fold, ei, entries)
    test_sizes = np.array([len(by_file[r['file_name']]) for r in test])
    predictions, fold_scores, chunk_predictions = [], [], []
    learner = config['learner']
    for seed in SEEDS:
        checkpoint = out / f'model_{seed}.joblib'
        if checkpoint.is_file():
            saved = joblib.load(checkpoint)
            if saved['selection'] != config:
                raise ValueError(f'Checkpoint uses a different selection: {checkpoint}')
            model = saved['model']
        else:
            model = fixed_flaml.fit_winner(config['flaml_config'], learner, seed,
                                           x[ti], y[ti], settings['threads'], sample_weight=weight)
            temporary = checkpoint.with_suffix('.partial')
            joblib.dump({'model': model, 'selection': config}, temporary, compress=3)
            temporary.replace(checkpoint)
        chunk_p = model.predict_proba(x[ei])[:, 1]
        if not np.isfinite(chunk_p).all():
            raise ValueError('Invalid chunk probabilities')
        recording_p = recording_probabilities(chunk_p, test_sizes)
        tags = {'fold': fold, 'seed': seed, 'model': 'flaml_chunk', 'learner': learner}
        pred, scores = evaluation(test, recording_p, **tags, comparison='full_to_full')
        predictions.extend(pred)
        fold_scores.extend(scores)
        chunk_predictions.extend({**tags, **entries[i], 'probability_aphasia': p}
                                 for i, p in zip(ei, chunk_p, strict=True))
        print(f'Fold {fold}, seed {seed}: {learner}, recording BA '
              f'{scores[0]["balanced_accuracy"]:.3f}, participant BA {scores[1]["balanced_accuracy"]:.3f}', flush=True)
    write_rows(out / 'predictions.csv', predictions)
    write_rows(out / 'metrics.csv', fold_scores)
    write_rows(out / 'chunks.csv', chunk_predictions)
    save_json(done, config)


def summarize(directory):
    predictions, by_run = [], []
    for fold in FOLDS:
        path = directory / f'fold_{fold}'
        predictions.extend(rows(path / 'predictions.csv'))
        by_run.extend(rows(path / 'metrics.csv'))
    participants = sorted({(r['subject'], int(r['fold']), int(r['label'])) for r in predictions})
    if len(participants) != 328 or set(r['seed'] for r in predictions) != set(map(str, SEEDS)):
        raise ValueError('Incomplete full-cohort participant or seed coverage')
    index = {subject: i for i, (subject, _, _) in enumerate(participants)}
    if len(index) != len(participants):
        raise ValueError('Participant appeared in multiple test fold or label groups')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((DRAWS, len(participants)), dtype=np.float64)
    for fold in FOLDS:
        for label in (0, 1):
            group = [i for i, (_, f, c) in enumerate(participants) if (f, c) == (fold, label)]
            weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=DRAWS)
    pooled, summary = [], []
    for level, n in (('recording', 774), ('participant', 328)):
        reference, points, draws = None, [], []
        for seed in SEEDS:
            data = sorted((r for r in predictions if (r['seed'], r['level']) == (str(seed), level)),
                          key=lambda r: (r['subject'], r['file_name']))
            keys = [(r['subject'], r['file_name'], r['fold'], r['label']) for r in data]
            if len(keys) != n or len(set(keys)) != len(keys) or (reference is not None and keys != reference):
                raise ValueError('Seeds have differing or incomplete test predictions')
            reference = keys
            y = labels(data)
            p = np.array([float(r['probability_aphasia']) for r in data])
            values = metrics(y, p)
            points.append(values)
            pooled.append({'level': level, 'seed': seed, **values})
            owner = np.array([index[r['subject']] for r in data])
            counts = np.zeros((len(participants), 4))
            np.add.at(counts, owner, np.column_stack((y == 0, y == 1, (y == 0) & (p <= .5), (y == 1) & (p > .5))))
            drawn = weights @ counts
            draws.append((drawn[:, 2:] / drawn[:, :2]).mean(axis=1))
        lo, hi = np.quantile(np.mean(draws, axis=0), (.025, .975))
        summary.append({'level': level, 'n': n, **{k: np.mean([values[k] for values in points])
                        for k in points[0] if not k.startswith('n_')}, 'ba_ci_lower': lo, 'ba_ci_upper': hi})
    write_rows(directory / 'metrics_by_fold_seed.csv', by_run)
    write_rows(directory / 'oof_metrics_by_seed.csv', pooled)
    write_rows(directory / 'oof_seed_mean_summary.csv', summary)
    for row in summary:
        print(f"{row['level']} OOF BA {row['balanced_accuracy']:.3f} "
              f"[{row['ba_ci_lower']:.3f}, {row['ba_ci_upper']:.3f}], "
              f"AUROC {row['auroc']:.3f}, aphasia F1 {row['f1_1']:.3f}", flush=True)


def run_folds(folds, directory, settings):
    torch.set_num_threads(settings['threads'])
    warnings.filterwarnings('ignore', message='X does not have valid feature names')
    x, entries, by_file = features()
    settings = {**settings, 'features_per_chunk': x.shape[1]}
    print(f'Folds {", ".join(map(str, folds))}: {len(x)} cached DL chunks, {x.shape[1]} features per chunk', flush=True)
    for fold in folds:
        run_fold(fold, x, entries, by_file, directory, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/chunk_flaml')
    parser.add_argument('--folds', nargs='+', type=int, choices=FOLDS, default=FOLDS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    if min(args.jobs, args.threads) < 1:
        parser.error('Jobs and threads must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {'design_version': fixed_flaml.DESIGN_VERSION, 'threads': args.threads,
                'coverage_seconds': 90,
                'warmup_trials': 150, 'main_trials': 800, 'min_trials': 24,
                'learners': list(fixed_flaml.LEARNERS), 'frontends': list(FRONTENDS),
                'selection': ['recording_balanced_accuracy', 'recording_auroc'],
                'seeds': list(SEEDS), 'refit_subset': 'train'}
    folds = sorted(set(args.folds))
    with FileLock(args.output / '.run.lock', timeout=0):
        protocol = args.output / 'optimization_protocol.json'
        if protocol.exists() and json.loads(protocol.read_bytes()) != settings:
            raise ValueError(f'Existing search uses a different protocol: {protocol}')
        save_json(protocol, settings)
        if min(args.jobs, len(folds)) == 1:
            run_folds(folds, args.output, settings)
        else:
            with ProcessPoolExecutor(max_workers=min(args.jobs, len(folds))) as pool:
                work = [pool.submit(run_folds, [fold], args.output, settings) for fold in folds]
                for future in work:
                    future.result()
        if all((args.output / f'fold_{fold}/complete.json').is_file() for fold in FOLDS):
            summarize(args.output)


if __name__ == '__main__':
    main()
