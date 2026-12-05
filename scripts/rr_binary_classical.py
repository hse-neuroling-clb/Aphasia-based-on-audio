"""Run the frozen-fold binary classification protocol with the paper's tree families."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    precision_recall_fscore_support, roc_auc_score)

from rr_binary_features import cohort, rows

SEEDS = (42, 43, 44)


def metrics(y, probability):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability)
    predicted = (probability > .5).astype(int)
    p, r, f, n = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    both = len(np.unique(y)) == 2
    result = dict(accuracy=accuracy_score(y, predicted), balanced_accuracy=balanced_accuracy_score(y, predicted) if both else None,
                  auroc=roc_auc_score(y, probability) if both else None,
                  auprc=average_precision_score(y, probability) if both else None)
    for key, values in (('precision', p), ('recall', r), ('f1', f)):
        result.update({f'{key}_0': float(values[0]) if n[0] else None, f'{key}_1': float(values[1]) if n[1] else None,
                       f'{key}_macro': float(np.mean(values)) if both else None})
    return dict(result, n_0=int(n[0]), n_1=int(n[1]))


def predictions(records, probability, **tags):
    return [dict(**tags, file_name=r['file_name'], subject=r['subject'], label=int(r['label']),
                 probability_aphasia=float(p), prediction=int(p > .5)) for r, p in zip(records, probability, strict=True)]


def evaluation(records, probability, **tags):
    output = predictions(records, probability, **tags, level='recording')
    groups = defaultdict(list)
    for row in output:
        groups[row['subject']].append(row)
    participants = []
    for subject, group in sorted(groups.items()):
        labels = {row['label'] for row in group}
        if len(labels) != 1:
            raise ValueError(f'Inconsistent subject label: {subject}')
        p = float(np.mean([row['probability_aphasia'] for row in group]))
        participants.append(dict(**tags, level='participant', file_name='', subject=subject,
                                 label=labels.pop(), probability_aphasia=p, prediction=int(p > .5)))
    scores = [dict(**tags, level=level, **metrics([r['label'] for r in data], [r['probability_aphasia'] for r in data]))
              for level, data in (('recording', output), ('participant', participants))]
    return output + participants, scores


def split_rows(version, fold, subset):
    folder = cohort(version) / f'fold_{fold}' / subset
    splits = {role: rows(folder / f'{role}.csv') for role in ('train', 'val', 'test')}
    subjects = [{r['subject'] for r in data} for data in splits.values()]
    if any(subjects[i] & subjects[j] for i in range(3) for j in range(i)):
        raise ValueError('Subject membership overlaps across train/validation/test')
    return splits


def lookup(records, names):
    return np.array([names[r['file_name']] for r in records], dtype=int)


def labels(records):
    return np.array([int(r['label']) for r in records], dtype=int)


def fit_transform(x, y, max_features, use_screening=True):
    medians = np.ma.median(np.ma.masked_invalid(x), axis=0).filled(0).astype(np.float32)
    clean = np.where(np.isfinite(x), x, medians)
    columns = np.arange(x.shape[1])
    if use_screening and len(columns) > max_features:
        with np.errstate(divide='ignore', invalid='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                scores, _ = f_classif(clean, y)
        scores = np.nan_to_num(scores, nan=-1, posinf=np.finfo(np.float32).max)
        columns = np.sort(np.argsort(-scores, kind='stable')[:max_features])
    return medians, columns


def transform(x, medians, columns):
    data = x[:, columns]
    return np.where(np.isfinite(data), data, medians[columns])
