"""Summarize fold-and-seed metrics and rank held-out TreeSHAP attributions."""
from __future__ import annotations

from collections import Counter, defaultdict

import joblib
import numpy as np
from scipy.stats import rankdata


from rr_binary_classical import lookup, transform, split_rows
from rr_binary_features import RESULTS, load_blocks, matrix_for, rows, write_rows


def records_in_run(path, filename):
    if (path.parent / 'complete.json').exists():
        return rows(path.parent / filename)
    return []


def result_rows(root=RESULTS):
    frame = []
    for category in ('classical', 'deep'):
        for output in sorted((root / category).rglob('metrics.csv')):
            for row in records_in_run(output, 'metrics.csv'):
                frame.append(dict(category=category, version=row.get('version', 'full'), subset=row['subset'],
                    feature_set=row.get('feature_set', ''), model=row.get('model', row.get('family')), fold=row['fold'],
                    seed=row['seed'], validation_winner=row.get('validation_winner', ''), comparison=row['comparison'],
                    level=row['level'], **{k: row[k] for k in METRICS + ('n_0', 'n_1')}))
    return frame


METRICS = ('accuracy', 'balanced_accuracy', 'auroc', 'auprc', 'precision_0', 'precision_1', 'precision_macro',
           'recall_0', 'recall_1', 'recall_macro', 'f1_0', 'f1_1', 'f1_macro')
GROUP_KEYS = ('category', 'version', 'subset', 'feature_set', 'model', 'comparison', 'level')


def aggregate(data):
    groups = defaultdict(list)
    for row in data:
        groups[tuple(row[k] for k in GROUP_KEYS)].append(row)
        if row['category'] == 'classical' and row['validation_winner'] == 'True' and row['model'] != 'validation_winner':
            groups[tuple('validation_winner' if key == 'model' else row[key] for key in GROUP_KEYS)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        for metric in METRICS:
            values = [float(r[metric]) for r in group if r[metric] != '']
            output.append(dict(zip(GROUP_KEYS, key), metric=metric, n_runs=len(group), n_defined=len(values),
                mean=float(np.mean(values)) if values else '', sd=float(np.std(values, ddof=1)) if len(values) > 1 else ''))
    return output


def positive_shap(estimator, x, background):
    import shap
    from scipy.special import expit

    family = type(estimator).__module__.split('.')[0]
    probability = estimator.predict_proba(x)[:, 1]
    try:
        explainer = shap.TreeExplainer(estimator, background, feature_perturbation='interventional', model_output='probability')
        values = np.asarray(explainer.shap_values(x, check_additivity=False))
        base = np.asarray(explainer.expected_value)
        if values.ndim == 3:
            values, base = values[:, :, 1], base.ravel()[1]
        base = np.broadcast_to(base.ravel()[0], len(x)).copy() if isinstance(base, np.ndarray) else np.full(len(x), base)
        method = 'interventional_treeshap_probability'
        if np.max(np.abs(values.sum(axis=1) + base - probability)) > .002:
            raise ValueError('Interventional SHAP does not reconstruct the predicted probability')
    except (NotImplementedError, ValueError, shap.utils._exceptions.ExplainerError, TypeError) as error:
        if family == 'sklearn':
            explainer = shap.TreeExplainer(estimator, feature_perturbation='tree_path_dependent')
            values = np.asarray(explainer.shap_values(x, check_additivity=True))[:, :, 1]
            base = np.full(len(x), np.asarray(explainer.expected_value)[1])
            method = 'path_dependent_treeshap_probability'
        else:
            if family == 'catboost':
                from catboost import Pool
                raw = estimator.get_feature_importance(Pool(x), type='ShapValues')
            elif family == 'lightgbm':
                raw = estimator.booster_.predict(x, pred_contrib=True)
            elif family == 'xgboost':
                from xgboost import DMatrix
                raw = estimator.get_booster().predict(DMatrix(x), pred_contribs=True)
            else:
                raise error
            raw_base, delta = raw[:, -1], raw[:, :-1].sum(1)
            base = expit(raw_base)
            ratio = np.divide(expit(raw_base+delta)-base, delta, out=base*(1-base), where=np.abs(delta)>1e-12)
            values = raw[:, :-1] * ratio[:, None]
            method = f'{family}_margin_treeshap_sigmoid_chord'
    residual = float(np.max(np.abs(values.sum(axis=1) + base - probability)))
    if residual > .002:
        raise ValueError(f'TreeSHAP additivity residual {residual:.6f}')
    return values, base, residual, method


def shap_stage(versions, output):

    directory = output / 'shap'
    directory.mkdir(exist_ok=True)
    coverage, rankings = [], []
    for version in versions:
        dirs = list((output / 'classical' / version).rglob('complete.json'))
        dirs = [p for p in dirs if p.parent.parent.name in ('all', 'prosody')]
        if not dirs:
            continue
        files, blocks = load_blocks(version)
        names = {name: i for i, name in enumerate(files)}
        for feature in ('all', 'prosody'):
            matrix, columns = matrix_for(blocks, feature)
            analyses = defaultdict(list)
            for finished in dirs:
                folder = finished.parent
                if folder.parent.name != feature:
                    continue
                subset = folder.parent.parent.name
                fold = int(folder.name.rsplit('_', 1)[1])
                split = split_rows(version, fold, subset)
                train_rows = split['train'] + split['val']
                x_train = matrix[lookup(train_rows, names)]
                view = {'full_to_full' if subset == 'full' else 'matched_to_matched': split['test']}
                if subset == 'full':
                    view['full_to_matched'] = [r for r in split['test'] if r['matched_subset'] == 'True']
                for filename in sorted(folder.glob('*.joblib')):
                    bundle = joblib.load(filename)
                    estimator, inds = bundle['estimator'], bundle['columns']
                    family, seed = filename.stem.rsplit('_', 1)
                    base_dir = directory / version / subset / feature / folder.name
                    base_dir.mkdir(parents=True, exist_ok=True)
                    out = base_dir / f'{filename.stem}.npz'
                    background = transform(x_train, bundle['medians'], inds)
                    background = background[np.random.default_rng(42).choice(len(background), min(len(background), 32), replace=False)]
                    test_x = transform(matrix[lookup(split['test'], names)], bundle['medians'], inds)
                    try:
                        if out.exists():
                            saved = np.load(out, allow_pickle=False)
                            values, base, residual, method = saved['shap_values'], saved['base_values'], float(saved['max_residual']), saved['method'].item()
                            saved.close()
                        else:
                            values, base, residual, method = positive_shap(estimator, test_x, background)
                            np.savez_compressed(out, shap_values=values, base_values=base, feature_values=test_x,
                                feature_names=columns[inds], file_names=[r['file_name'] for r in split['test']],
                                subjects=[r['subject'] for r in split['test']], max_residual=residual, method=method)
                        status = 'ok'
                    except Exception as error:
                        method, residual, status = '', '', f'{type(error).__name__}: {error}'
                    coverage.append(dict(version=version, feature_set=feature, fold=fold, subset=subset,
                        family=family, seed=seed, status=status, method=method, max_error=residual))
                    if status != 'ok':
                        continue
                    for comparison, records in view.items():
                        ids = {r['file_name'] for r in records}
                        indexes = [i for i, row in enumerate(split['test']) if row['file_name'] in ids]
                        subjects = [split['test'][i]['subject'] for i in indexes]
                        group = (family, comparison)
                        analyses[group].append((subjects, inds, values[indexes]))
            for (family, comparison), pieces in analyses.items():
                joined = defaultdict(list)
                for subjects, cols, values in pieces:
                    for subject in sorted(set(subjects)):
                        ix = [i for i, current in enumerate(subjects) if current == subject]
                        absolute = np.zeros(len(columns), dtype=np.float32)
                        absolute[cols] = np.mean(np.abs(values[ix]), axis=0)
                        joined[subject].append(absolute)
                if not joined:
                    continue
                importance = np.mean([np.mean(samples, axis=0) for samples in joined.values()], axis=0)
                rankings.extend(dict(version=version, feature_set=feature, family=family, comparison=comparison,
                    feature=columns[i], rank=n+1, mean_absolute_shap=importance[i], participants=len(joined), fold_seed_runs=len(pieces))
                    for n, i in enumerate(np.argsort(-importance, kind='stable')) if importance[i] > 0)
        del blocks
    write_rows(directory / 'coverage.csv', coverage)
    if len(coverage) != 1440 or any(r['status'] != 'ok' for r in coverage):
        raise ValueError(f'Incomplete TreeSHAP coverage, see {directory / "coverage.csv"}')
    write_rows(directory / 'feature_ranks.csv', rankings)
    compare_ranks(rankings, directory)
    top_ranks(rankings, directory)


def compare_ranks(rankings, directory):
    groups = defaultdict(dict)
    for row in rankings:
        key = tuple(row[k] for k in ('feature_set', 'family', 'version', 'comparison'))
        groups[key][row['feature']] = row['mean_absolute_shap']
    result = []
    for (feature, family, version, comparison), values in sorted(groups.items()):
        ref = groups.get((feature, family, 'full', 'full_to_full'))
        if ref is None or (version, comparison) == ('full', 'full_to_full'):
            continue
        if version != 'full':
            def blocks(values):
                result = defaultdict(float)
                for name, value in values.items():
                    base = name.split('_')[0] if name.startswith(('mfcc_', 'chroma_', 'spectral_', 'zrc_')) else name
                    result[base] += value
                return result
            ref, values = blocks(ref), blocks(values)
        keys = sorted(set(ref) | set(values))
        order_a = sorted(ref, key=ref.get, reverse=True)[:20]
        order_b = sorted(values, key=values.get, reverse=True)[:20]
        a = rankdata([ref.get(k, 0) for k in keys]); b = rankdata([values.get(k, 0) for k in keys])
        corr = np.corrcoef(a, b)[0, 1] if len(a)>1 and np.std(a)>0 and np.std(b)>0 else ''
        result.append(dict(feature_set=feature, family=family, version=version, comparison=comparison,
                           top20_overlap=len(set(order_a) & set(order_b)), spearman=corr))
    if result:
        write_rows(directory / 'rank_comparisons.csv', result)


def top_ranks(rankings, directory):
    groups = defaultdict(list)
    for row in rankings:
        if row['feature_set'] == 'all' and row['rank'] <= 10:
            groups[row['version'], row['comparison'], row['family']].append(row)
    result = []
    for version, comparison in [('full', 'full_to_full'), ('full', 'matched_to_matched'),
                                *((v, 'full_to_full') for v in ('15s', '20s', '30s'))]:
        families = [rows for key, rows in groups.items() if key[:2] == (version, comparison)]
        if len(families) != 6:
            raise ValueError(f'Incomplete SHAP families for {version}/{comparison}')
        top, n = Counter(r['feature'] for rows in families for r in rows if r['rank'] == 1).most_common(1)[0]
        stats = dict(version=version, comparison=comparison, rank_1_feature=top, rank_1_families=n)
        for limit in (5, 10):
            counts = [sum(r['feature'].startswith('disvoice_') and r['rank'] <= limit for r in rows)
                      for rows in families]
            stats.update({f'top_{limit}_prosody_min': min(counts), f'top_{limit}_prosody_max': max(counts)})
        result.append(stats)
    write_rows(directory / 'top_rank_summary.csv', result)
